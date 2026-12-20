#!/usr/bin/env python3
"""who gets called, and how recently: only to decide between two names that sound alike (meier / maier).
the yealink tells us about every call, also the ones dialled by hand:
web page of the phone -> Features -> Action URL -> Outgoing call: http://syry.local:8765/call?n=$remote
./history.py = the numbers and their weight"""
import collections
import ipaddress
import json
import os
import re
import socket
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import click
from icecream import ic
from config import config

PATH = os.path.expanduser("~/.cache/syry/calls.jsonl")
PORT = 8765
HALF_LIFE = 30 * 86400  # a call today counts 1, a month ago 0.5
KEEP = 2000             # lines
_lock = threading.Lock()


def weights():
    """number -> how much it was called lately"""
    often = collections.Counter()
    try: lines = open(PATH).read().splitlines()
    except OSError: return often
    for line in lines:
        try:
            call = json.loads(line)
            often[call["n"]] += 0.5 ** ((time.time() - call["t"]) / HALF_LIFE)
        except (ValueError, KeyError, TypeError): pass
    return often


def add(number):
    with _lock:
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        try: lines = open(PATH).read().splitlines()[-KEEP:]
        except OSError: lines = []
        lines.append(json.dumps({"t": time.time(), "n": number}))
        with open(PATH + ".tmp", "w") as f: f.write("\n".join(lines) + "\n")
        os.replace(PATH + ".tmp", PATH)


def from_the_phone(address):
    """only the yealink of the settings may report calls"""
    try: return ipaddress.ip_address(address) in {ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(config()["phone"], None)}
    except (OSError, ValueError): return False


class Listener(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        number = re.sub(r"\D", "", "".join(parse_qs(url.query).get("n", []))[:40].replace("+", "00"))
        if url.path == "/call" and 3 <= len(number) <= 20 and from_the_phone(self.client_address[0]):
            add(number)
            ic("the phone called", number)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args): pass


class Server(ThreadingHTTPServer):
    def server_bind(self):  # the stock one first asks dns for our own name: seconds, on some networks
        socketserver.TCPServer.server_bind(self)


def open_ear():
    """listen for the yealink's reports"""
    threading.Thread(target=Server(("0.0.0.0", PORT), Listener).serve_forever, daemon=True).start()


@click.command(help=__doc__)
def main():
    for number, weight in weights().most_common(): print(f"{weight:6.2f}  {number}")


if __name__ == "__main__":
    main()
