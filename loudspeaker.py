#!/usr/bin/env python3
"""auto mode: the telephone calls right away, on its loudspeaker, nobody lifts the handset. four clicks switch it on, four switch it off,
and at midnight it is off again: tomorrow nobody is surprised by a box that calls by itself. ./loudspeaker.py = on or off?"""
import datetime
from icecream import ic

_day = None  # the day it was switched on for


def is_on():
    return _day == datetime.date.today()


def switch():
    """on -> off, off -> on (until midnight)"""
    global _day
    _day = None if is_on() else datetime.date.today()
    ic("loudspeaker", is_on())
    return is_on()


if __name__ == "__main__":
    print("off: it only lives in the running syry, four clicks switch it")
