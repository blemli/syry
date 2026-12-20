#!/usr/bin/env python3
"""settings: ~/.config/syry/config.json, edited in the browser (admin/backend.py). fields and defaults: schema.json
other keys in that file (the phone's login, ...) are yours: the backend never shows or overwrites them. ./config.py prints it"""
import json
import os
import just

PATH = os.path.expanduser("~/.config/syry/config.json")
SCHEMA = just.read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.json"))
DEFAULTS = {key: field.get("default") for key, field in SCHEMA["properties"].items()}


def config():
    """read live on every call: a saved setting applies without a restart"""
    try:
        return {**DEFAULTS, **just.read(PATH, no_exist={})}
    except ValueError:  # half-written or hand-broken json
        return dict(DEFAULTS)


def remember(**changes):
    """write these keys, leave every other key in the file alone"""
    try: current = json.load(open(PATH))
    except (OSError, ValueError): current = {}
    current.update(changes)
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH + ".tmp", "w") as f: json.dump(current, f, indent=1, ensure_ascii=False)
    os.chmod(PATH + ".tmp", 0o600)
    os.replace(PATH + ".tmp", PATH)


if __name__ == "__main__":
    from icecream import ic
    secret = lambda key: "password" in key or "secret" in key or "key" in key
    ic(PATH, {key: "***" if secret(key) else value for key, value in config().items()})
