#!/usr/bin/env python3
"""the last 5 things said into the box, kept as sound: the settings page plays them (what did it hear, and why not what was meant?)
./recordings.py = lists them"""
import json
import os
import time
import wave

FOLDER = os.path.expanduser("~/.cache/syry/recordings")
KEEP = 5


def keep(sound, rate, said, meant):
    """sound: 16 bit mono. said: the words it heard. meant: whom it decided on, "" = nobody"""
    if not sound: return
    os.makedirs(FOLDER, exist_ok=True)
    path = os.path.join(FOLDER, str(round(time.time() * 1000)))
    with wave.open(path + ".wav", "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(rate)
        wav.writeframes(sound)
    with open(path + ".json", "w") as f: json.dump({"said": said, "meant": meant}, f, ensure_ascii=False)
    for old in sorted(os.listdir(FOLDER))[:-KEEP * 2]: os.remove(os.path.join(FOLDER, old))  # a wav and a json each


def kept():
    """the newest first: [{"file": "1798560000000.wav", "when": ms, "said": ..., "meant": ...}]"""
    found = []
    for name in sorted(os.listdir(FOLDER) if os.path.isdir(FOLDER) else [], reverse=True):
        if not name.endswith(".wav"): continue
        try: about = json.load(open(os.path.join(FOLDER, name[:-4] + ".json")))
        except (OSError, ValueError): about = {}
        found.append({"file": name, "when": int(name[:-4]), "said": about.get("said", ""), "meant": about.get("meant", "")})
    return found[:KEEP]


if __name__ == "__main__":
    for one in kept(): print(time.strftime("%d.%m. %H:%M:%S", time.localtime(one["when"] / 1000)), one["file"], repr(one["said"]), "->", one["meant"] or "nobody")
