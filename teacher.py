#!/usr/bin/env python3
"""learn how somebody says a name: on the settings page pick the person and press "aufnehmen", then hold the button
and say the name your way. what the model hears becomes an alias for that person (settings -> Übernamen)."""
import json
import os
import time
from icecream import ic
from config import config, remember

ASKED = os.path.expanduser("~/.cache/syry/teach.json")  # written by the settings page: {"name": ..., "until": ...}
WAIT = 60                                                # seconds the box waits for the button


def ask(name):
    """the settings page: the next press teaches this name"""
    _write({"name": name, "until": time.time() + WAIT})


def asked():
    try: return json.load(open(ASKED))
    except (OSError, ValueError): return {}


def is_waiting():
    return asked().get("until", 0) > time.time()


def learn(said):
    """said: the words the model heard"""
    name = asked()["name"]
    ic(name, said)
    known = config()["aliases"]
    if said and not any(alias["say"] == said and alias["means"] == name for alias in known):
        remember(aliases=known + [{"say": said, "means": name}])
    _write({"name": name, "learned": said, "nothing": not said})


def _write(state):
    os.makedirs(os.path.dirname(ASKED), exist_ok=True)
    with open(ASKED + ".tmp", "w") as f: json.dump(state, f, ensure_ascii=False)
    os.replace(ASKED + ".tmp", ASKED)
