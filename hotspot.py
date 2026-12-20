#!/usr/bin/env python3
"""the settings hotspot: the pi's own wifi as an access point for 10 minutes, so a phone can open the settings page where
there is no lan. hold the button for 10 seconds, scan the qr code on the box, the settings page opens by itself.
  - no internet for the clients: nothing is forwarded from/to wlan0 (nft table), and the hotspot's dnsmasq answers every name
    with 192.0.2.1 = the pi (setup/install-hotspot.sh), so the phone's captive portal check lands on the settings page and the
    phone opens it as a captive portal (admin/backend.py: after a save the probes get the "online" answer, so the captive
    window closes with "connected")
  - clients only reach dhcp, dns, http and ping on the pi, nothing else (no ssh)
  - the wifi radio is on only while the hotspot is open
./hotspot.py open [minutes] | close | status | ensure | qr > sticker.svg"""
import io
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import click
from icecream import ic

ON_PI = sys.platform == "linux"
CONNECTION = socket.gethostname() + "-hotspot"  # the nmcli wifi (ap mode) connection, created once with a random password
IFACE = "wlan0"
ADDRESS = "10.42.0.1"
PROBE_ADDRESS = "192.0.2.1"  # what every dns name resolves to on the hotspot (install-hotspot.sh): newer android does not even
                             # send its http connectivity probe when the probe host resolves to a private address ("no
                             # internet" instead of "sign in"), so it is a documentation-range address (rfc 5737, never
                             # routed) that the pi adds to wlan0 while the hotspot is open
URL = f"http://{ADDRESS}"
MINUTES = 10
UNTIL_FILE = os.path.expanduser(f"~/.cache/{socket.gethostname() if ON_PI else 'syry'}/hotspot_until")  # the close time survives a restart
NFT_TABLE = CONNECTION
NFT_RULES = f"""
table inet {NFT_TABLE} {{
  chain forward {{
    type filter hook forward priority -10; policy accept;
    iifname "{IFACE}" meta l4proto tcp reject with tcp reset
    iifname "{IFACE}" reject
    oifname "{IFACE}" reject
  }}
  chain input {{
    type filter hook input priority -10; policy accept;
    iifname "{IFACE}" udp dport {{ 53, 67, 5353 }} accept
    iifname "{IFACE}" tcp dport {{ 53, 80 }} accept
    iifname "{IFACE}" icmp type echo-request accept
    iifname "{IFACE}" drop
  }}
}}
"""

_timer = None
_just = False
_lock = threading.RLock()  # open() calls close() on failure


def _run(*cmd, input=None, timeout=60):
    if not ON_PI:  # the mac has no access point to give: say what the pi would do
        ic(" ".join(cmd[:6]))
        return True, ""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, input=input, timeout=timeout)
        if r.returncode: ic(" ".join(cmd[:4]), (r.stderr or r.stdout).strip()[:200])
        return r.returncode == 0, r.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        ic(" ".join(cmd[:4]), e)
        return False, ""


def ssid():
    return socket.gethostname()


def device_ready(timeout=15):
    """after `radio wifi on` wlan0 needs a few seconds before nm can use it (unavailable -> disconnected)"""
    for _ in range(timeout * 2 if ON_PI else 0):
        if _run("nmcli", "-g", "GENERAL.STATE", "dev", "show", IFACE)[1].split()[:1] not in ([], ["20"]): return True  # 20 = unavailable
        time.sleep(0.5)
    return not ON_PI


def exists():
    return CONNECTION in _run("nmcli", "-t", "-f", "NAME", "con", "show")[1].splitlines()


def active():
    return "activated" in _run("nmcli", "-g", "GENERAL.STATE", "con", "show", CONNECTION)[1]


def password():
    return _run("sudo", "nmcli", "-s", "-g", "802-11-wireless-security.psk", "con", "show", CONNECTION)[1].strip()


def ensure():
    """create the ap connection once: wpa2 only, 2.4 GHz, shared ipv4 (nm runs dhcp + dns), no ipv6, never on its own"""
    if exists() or not ON_PI: return
    alphabet = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o 1/l/i: typed from the sticker if the qr code is not scanned
    psk = "".join(secrets.choice(alphabet) for _ in range(10))
    ok, _ = _run("sudo", "nmcli", "con", "add", "type", "wifi", "ifname", IFACE, "con-name", CONNECTION, "autoconnect", "no",
                 "ssid", ssid(), "802-11-wireless.mode", "ap", "802-11-wireless.band", "bg",
                 "ipv4.method", "shared", "ipv4.addresses", f"{ADDRESS}/24", "ipv6.method", "disabled",
                 "wifi-sec.key-mgmt", "wpa-psk", "wifi-sec.proto", "rsn", "wifi-sec.pairwise", "ccmp", "wifi-sec.group", "ccmp",
                 "wifi-sec.psk", psk)
    if not ok: raise RuntimeError("the wifi connection could not be created")
    ic("created", CONNECTION, ssid())


def wifi_qr(psk):
    """the standard wifi qr payload (android, ios 11+ connect with the camera app)"""
    esc = lambda s: re.sub(r'([\\;,":])', r"\\\1", s)
    return f"WIFI:T:WPA;S:{esc(ssid())};P:{esc(psk)};;"


def _until():
    try: return float(io.open(UNTIL_FILE).read().strip())  # io.open: open() is the hotspot below
    except (OSError, ValueError): return 0.0


def _schedule(seconds):
    global _timer
    if _timer: _timer.cancel()
    _timer = threading.Timer(max(1, seconds), close)
    _timer.daemon = True
    _timer.start()


def open(minutes=MINUTES):
    """firewall first, then radio + ap. raises on failure"""
    global _just
    _just = True
    with _lock:
        ensure()
        ok, _ = _run("sudo", "nft", "-f", "-", input=f"table inet {NFT_TABLE}\ndelete table inet {NFT_TABLE}\n{NFT_RULES}")
        if not ok: raise RuntimeError("the firewall rules failed")
        _run("sudo", "nmcli", "radio", "wifi", "on")
        ok = device_ready() and _run("sudo", "nmcli", "con", "up", CONNECTION, timeout=90)[0]
        if not ok:
            close(); raise RuntimeError("the wifi could not be started")
        _run("sudo", "ip", "addr", "add", f"{PROBE_ADDRESS}/32", "dev", IFACE)  # gone again with the connection
        until = time.time() + minutes * 60
        os.makedirs(os.path.dirname(UNTIL_FILE), exist_ok=True)
        io.open(UNTIL_FILE, "w").write(str(until))
        _schedule(minutes * 60)
        ic("open", minutes, ssid())


def close():
    """ap down, firewall table gone, radio off again unless another wifi connection is in use"""
    global _timer
    with _lock:
        if _timer: _timer.cancel(); _timer = None
        if exists() and active(): _run("sudo", "nmcli", "con", "down", CONNECTION)
        _run("sudo", "nft", "delete", "table", "inet", NFT_TABLE)
        others = [l for l in _run("nmcli", "-t", "-f", "NAME,TYPE", "con", "show", "--active")[1].splitlines()
                  if l.endswith(":802-11-wireless") and not l.startswith(CONNECTION + ":")]
        if not others: _run("sudo", "nmcli", "radio", "wifi", "off")
        try: os.remove(UNTIL_FILE)
        except OSError: pass
        ic("closed")


def resume():
    """at the start: a hotspot left open by the previous process keeps its remaining time, anything else still up is closed"""
    left = _until() - time.time()
    if not ON_PI or not exists():
        if _until(): os.remove(UNTIL_FILE)
    elif active() and left > 0: _schedule(left)
    elif active() or _until(): close()


def is_open():
    return _until() > time.time()


def just_opened():
    """true once after open(): the long hold that opened it is not also a press for something else"""
    global _just
    was, _just = _just, False
    return was


@click.command(help=__doc__)
@click.argument("what", type=click.Choice(["open", "close", "status", "ensure", "qr"]), default="status")
@click.argument("minutes", default=MINUTES)
def main(what, minutes):
    if what == "open":
        open(minutes)
        print(f"ssid {ssid()}  password {password()}  {URL}  (the timer lives in this process: ctrl-c closes)")
        try: _timer.join()
        except KeyboardInterrupt: close()
    elif what == "close": close()
    elif what == "ensure": ensure(); print(f"ssid {ssid()}  password {password()}")
    elif what == "qr":
        import segno
        ensure()
        segno.make(wifi_qr(password()), error="m").save(sys.stdout.buffer, kind="svg", scale=10, border=2)
    else: print("open until " + time.strftime("%H:%M", time.localtime(_until())) if is_open() else "closed")


if __name__ == "__main__":
    main()
else:
    resume()
