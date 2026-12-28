#!/usr/bin/env python3
"""what is missing right now, as the number the ring blinks. ./trouble.py = says it in words"""
import microphone
import phone
import phonebook

CODES = {2: "kurt does not answer (the phonebook is the copy from last time)", 3: "the telephone does not answer", 4: "the microphone delivers nothing"}


def code():
    """0 = all fine. the worst first: without a microphone nothing works, without kurt nearly everything"""
    if not microphone.works(): return 4
    if not phone.reachable: return 3
    if not phonebook.fresh: return 2
    return 0


if __name__ == "__main__":
    import time
    microphone.open(); phone.keep_warm(); phonebook.fetch()
    time.sleep(5)
    print(code(), CODES.get(code(), "all fine"))
