#!/usr/bin/env python3
"""the yealink on the desk: put a number on its display. lift the handset and it calls.
./phone.py --trust = this is my phone: remember its certificate (once, and again when the phone is replaced or reset)
./phone.py 0521234567 = that number · ./phone.py "anna meier" = closest name in kurt's phonebook
by hand in ~/.config/syry/config.json: phone_user, phone_password (the phone's web login), dial_url and loud_url if this model wants other ones.
the phone only obeys addresses it knows: its web page -> Features -> Remote Control -> Action URI allow IP list -> the pi"""
import hashlib
import ssl
import threading
import time
import click
import requests
import urllib3
from icecream import ic
from logli import error
from requests.adapters import HTTPAdapter
from config import config, remember

DIAL_URL = "https://{phone}/servlet?key={number}"
LOUD_URL = "https://{phone}/servlet?key=number={number}"  # the phone calls by itself, on the loudspeaker while the handset lies
EVERY = 20  # seconds between two "are you there?": keeps the line to the phone warm, so dialling is instant
WHY = {401: "the phone's login is wrong: phone_user and phone_password in config.json", 403: "the phone does not obey the pi: its Action URI allow IP list"}

reachable = True
_session, _made_for = None, None
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)  # the yealink signs its own certificate: we compare its fingerprint instead


class Pinned(HTTPAdapter):
    """talk only to the certificate we saw first, so the login cannot be handed to somebody who pretends to be the phone"""
    def __init__(self, fingerprint):
        self.fingerprint = fingerprint
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, assert_fingerprint=self.fingerprint, **kwargs)


def fingerprint(phone):
    host, _, port = phone.partition(":")
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(ssl.get_server_certificate((host, int(port or 443)), timeout=5))).hexdigest()


def trust():
    """remember the certificate the phone shows right now. never by itself, only on the word of somebody who has the box:
    ./phone.py --trust, or a new address saved over the settings wifi. the settings page has no login, so an address
    changed from the lan must not be enough to get the phone's login sent somewhere else"""
    remember(phone_fingerprint=fingerprint(config()["phone"]))
    ic("trusted", config()["phone"])


def session():
    """one open line to the phone of the settings"""
    global _session, _made_for
    now = config()
    if not now.get("phone_fingerprint"): raise RuntimeError("the phone is not trusted yet: ./phone.py --trust")
    if _made_for != (now["phone"], now["phone_fingerprint"]):
        _session = requests.Session()
        _session.trust_env = False  # the phone is in the lan: never through a proxy (which would also get around the fingerprint)
        _session.verify = False
        _session.mount("https://", Pinned(now["phone_fingerprint"]))
        _made_for = (now["phone"], now["phone_fingerprint"])
    return _session


def dial(number, loud=False):
    """the number appears on the phone. loud: the phone calls it right away, on its loudspeaker. True = the phone took it"""
    global reachable
    now = config()
    url = (now.get("loud_url", LOUD_URL) if loud else now.get("dial_url", DIAL_URL)).format(phone=now["phone"], number=number)
    try:
        answer = session().get(url, auth=(now.get("phone_user", "admin"), now.get("phone_password", "")), timeout=3)
        reachable = answer.status_code == 200
        if reachable: ic("dial", number, loud, answer.status_code)
        else: error("dial", number, loud, answer.status_code, WHY.get(answer.status_code, "the phone did not take it"))
    except Exception as e:
        reachable = False
        error("dial", number, loud, e)
    return reachable


def keep_warm():
    """ask the phone every 20 seconds if it is there (without the login)"""
    def ask():
        global reachable
        while True:
            try:
                session().get(f"https://{config()['phone']}/", timeout=3)
                if not reachable: ic("the phone answers again")
                reachable = True
            except Exception as e:
                if reachable: error("phone", e)
                reachable = False
            time.sleep(EVERY)
    threading.Thread(target=ask, daemon=True).start()


@click.command(help=__doc__)
@click.argument("who", required=False)
@click.option("--loud", is_flag=True, help="the phone calls right away, on its loudspeaker")
@click.option("--trust", "trust_anew", is_flag=True, help="this is my phone: remember the certificate it shows now")
def main(who, loud, trust_anew):
    if trust_anew: trust()
    if not who: return
    number = who
    if any(letter.isalpha() for letter in who):
        import difflib, phonebook
        phonebook.refresh()
        close = difflib.get_close_matches(phonebook.normal(who), list(phonebook.phrases), n=1, cutoff=0.7)
        if not close: raise click.ClickException(f"nobody like {who} in kurt's phonebook")
        whom = phonebook.understand(close[0])
        number = whom.number
        print(whom.name, number)
    import phonebook
    if not dial(phonebook.dialable(number), loud): raise click.ClickException("the phone did not take it")


if __name__ == "__main__":
    main()
