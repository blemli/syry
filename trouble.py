#!/usr/bin/env python3
"""what is missing right now, as the number the ring blinks. ./trouble.py = says it in words"""
import time
from icecream import ic
from logli import error
import microphone
import phone
import phonebook

CODES = {2: "kurt does not answer (the phonebook is the copy from last time)", 3: "the telephone does not answer", 4: "the microphone delivers nothing"}
LASTING = 10  # seconds a trouble has to last (or be gone) before the log hears of it: no word about a hiccup, or the first seconds

_told, _seen, _since = 0, 0, 0.0


def code():
    """0 = all fine. the worst first: without a microphone nothing works, without kurt nearly everything"""
    global _told, _seen, _since
    now = 4 if not microphone.works() else 3 if not phone.reachable else 2 if not phonebook.fresh else 0
    if now != _seen: _seen, _since = now, time.monotonic()
    if now != _told and time.monotonic() - _since > LASTING:
        _told = now
        if now: error("the ring blinks", now, CODES[now])
        else: ic("all fine again")
    return now


if __name__ == "__main__":
    microphone.open(); phone.keep_warm(); phonebook.fetch()
    time.sleep(5)
    print(code(), CODES.get(code(), "all fine"))
