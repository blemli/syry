#!/usr/bin/env python3
"""every ic(), warning() and error() also goes to https://log.problem.li, once "logli_secret" is in config.json (by hand). without it nothing leaves the lan.
over https: logli's udp port is only open to its neighbours on the webhost. logli away: the last 1000 lines wait, older ones are gone.
./logli.py = sends one line"""
import collections
import datetime
import hashlib
import hmac
import re
import subprocess
import sys
import threading
import time
import requests
from icecream import IceCreamDebugger, ic
from config import config

URL = "https://log.problem.li/ingest"
EVERY = 2     # seconds between two deliveries
WAITING = collections.deque(maxlen=1000)
WHERE = re.compile(r"\w+\| (\S+):(\d+) in \S+?(?:- | at |\s+)(.*)", re.S)  # icecream's "ic| syry.py:42 in main()- who: ..."
try: VERSION = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=sys.path[0] or ".").stdout.strip()
except OSError: VERSION = ""


def note(text, severity=6):
    """what ic() calls: into the journal as always, and signed into the queue for logli. severity as in syslog: 6 = info"""
    print(text, file=sys.stderr)
    secret = config().get("logli_secret")
    if not secret: return
    file, line, said = (WHERE.match(text) or re.match("()()(.*)", text, re.S)).groups()
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    body = f'<{128 + severity}>1 {now} - syry - - [l env="production" file="{file}" line="{line}" v="{VERSION}" c=""] {" ".join(said.split())}'
    WAITING.append(body + " sig=" + hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()[:32])


def _deliver():
    while True:
        time.sleep(EVERY)
        lines = [WAITING.popleft() for _ in range(len(WAITING))]
        if not lines: continue
        try:
            answer = requests.post(URL, data="\n".join(lines).encode(), timeout=10)
            answer.raise_for_status()
            if answer.json()["accepted"] < len(lines): print(f"logli took {answer.json()['accepted']} of {len(lines)} lines: is the logli_secret the one logli has?", file=sys.stderr)
        except Exception:
            lines += [WAITING.popleft() for _ in range(len(WAITING))]
            WAITING.extend(lines)  # try again, the oldest fall out when it gets too many
            time.sleep(60)


WIDE = 100_000  # one line per ic(), however long
ic.configureOutput(includeContext=True, lineWrapWidth=WIDE, outputFunction=note)
warning = IceCreamDebugger(prefix="warning| ", includeContext=True, outputFunction=lambda text: note(text, 4))  # like ic(): it still works, but not as it should
error = IceCreamDebugger(prefix="error| ", includeContext=True, outputFunction=lambda text: note(text, 3))      # like ic(): it does not work
warning.configureOutput(lineWrapWidth=WIDE); error.configureOutput(lineWrapWidth=WIDE)
threading.Thread(target=_deliver, daemon=True).start()

if __name__ == "__main__":
    ic("hello logli")
    time.sleep(EVERY + 3)
    print("not sent: no logli_secret in config.json" if not config().get("logli_secret") else "not sent: logli does not answer" if WAITING else "sent", file=sys.stderr)
