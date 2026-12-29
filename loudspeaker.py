#!/usr/bin/env python3
"""auto mode: the telephone calls right away, on its loudspeaker, nobody lifts the handset. four clicks switch it on, four switch it off,
so does the settings page, and at midnight it is off again: tomorrow nobody is surprised by a box that calls by itself.
./loudspeaker.py = on or off? · ./loudspeaker.py on · ./loudspeaker.py off"""
import datetime
import sys
from icecream import ic
from config import config, remember


def today():
    return datetime.date.today().isoformat()


def is_on():
    return bool(config()["loudspeaker"]) and config().get("loudspeaker_day") == today()


def switch(on=None):
    """on or off. nothing said: the other one. on lasts until midnight"""
    on = not is_on() if on is None else bool(on)
    remember(loudspeaker=on, loudspeaker_day=today())
    ic("loudspeaker", on)
    return on


if __name__ == "__main__":
    if sys.argv[1:]: switch(sys.argv[1] == "on")
    print("on until midnight" if is_on() else "off")
