#!/usr/bin/env python3
"""
syry desk - hold the button, say a name, release: the Yealink dials.

Runs on a Raspberry Pi 5 with a push button on GPIO and a USB mic.
Speech recognition is Vosk with a closed grammar built from Kurt's
phonebook, so it can only ever answer with a name from the list (or
"don't know"). Audio is decoded *while* the button is held, so on
release only the last few milliseconds are left to finish.

    python desk.py run              # GPIO button, dials for real
    python desk.py run --keyboard   # Enter = press/release, for testing at the desk
    python desk.py run --dry-run    # recognise, but don't dial
    python desk.py check            # phonebook vs. model vocabulary, collisions

Config comes from .env (same file syry.py uses) - see .env.example.
"""
import argparse
import collections
import json
import logging
import os
import queue
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path

import requests
import urllib3
from dotenv import load_dotenv
from lxml import etree

load_dotenv()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HERE = Path(__file__).resolve().parent
log = logging.getLogger("syry-desk")


def env(name, default=None, cast=str):
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return cast(v)


CFG = dict(
    phone_ip=env("PHONE_IP"),
    phone_user=env("PHONE_USER"),
    phone_password=env("PHONE_PASSWORD"),
    kurt_ip=env("KURT_IP"),
    phonebook_url=env("SYRY_PHONEBOOK_URL"),  # default built from KURT_IP
    # Same URL syry.py uses. Some firmwares want key=number={number} instead.
    dial_url=env("SYRY_DIAL_URL", "https://{ip}/servlet?key={number}"),
    model=env("SYRY_MODEL", str(Path.home() / ".cache/vosk/vosk-model-small-de-0.15")),
    aliases=env("SYRY_ALIASES", str(HERE / "aliases.txt")),
    cache=env("SYRY_CACHE", str(Path.home() / ".cache/syry/phonebook.xml")),
    button_pin=env("SYRY_BUTTON_PIN", 17, int),
    led_pin=env("SYRY_LED_PIN", None, int),
    audio_device=env("SYRY_AUDIO_DEVICE", None),
    min_conf=env("SYRY_MIN_CONF", 0.85, float),
    tail_ms=env("SYRY_TAIL_MS", 60, int),          # audio kept after release
    preroll_ms=env("SYRY_PREROLL_MS", 300, int),   # audio kept from before press
    min_press_ms=env("SYRY_MIN_PRESS_MS", 250, int),
    block_ms=env("SYRY_BLOCK_MS", 20, int),
    reload_s=env("SYRY_RELOAD_S", 600, int),
    keepalive_s=env("SYRY_KEEPALIVE_S", 20, int),
    short_names=env("SYRY_SHORT_NAMES", "1") not in ("0", "false", "no"),
)


# --------------------------------------------------------------------------
# Phonebook -> grammar
# --------------------------------------------------------------------------

def normalize(text):
    """'Dr. Hans-Peter Müller' -> 'dr hans peter müller' (umlauts kept)."""
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("ß", "ss")
    text = re.sub(r"[-_/.,()&+']", " ", text)
    text = re.sub(r"[^\w ]", "", text)
    text = re.sub(r"\d", "", text)
    return re.sub(r"\s+", " ", text).strip()


def dialable(number):
    """'+41 79 123 45 67' -> '0041791234567'. Keeps the + as 00 instead of dropping it."""
    number = number.strip()
    if number.startswith("+"):
        number = "00" + number[1:]
    return re.sub(r"\D", "", number)


def fetch_phonebook():
    url = CFG["phonebook_url"] or f"http://{CFG['kurt_ip']}:8000/phonebook.xml"
    cache = Path(CFG["cache"])
    try:
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(r.text, encoding="utf-8")
        return r.text
    except Exception as e:
        if cache.exists():
            log.warning("phonebook fetch failed (%s), using cached copy", e)
            return cache.read_text(encoding="utf-8")
        raise


def parse_phonebook(xml):
    """Yealink remote phonebook XML -> [(name, first_number)]."""
    root = etree.fromstring(xml.encode("utf-8"))
    out = []
    for entry in root.iter("DirectoryEntry"):
        name = entry.findtext("Name")
        phones = [t.text for t in entry.findall("Telephone") if t.text and t.text.strip()]
        if name and name.strip() and phones:
            out.append((name.strip(), phones[0].strip()))
    return out


def load_aliases(path):
    """aliases.txt lines:  spoken words = Contact Name  |  spoken words = +41 79 ..."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            log.warning("aliases.txt:%d: missing '=', ignored", n)
            continue
        spoken, target = (s.strip() for s in line.split("=", 1))
        out.append((spoken, target))
    return out


class Directory:
    """Maps every allowed spoken phrase to exactly one (name, number)."""

    def __init__(self, contacts, aliases, in_vocab, short_names=True):
        self.phrases = {}       # phrase -> (name, number)
        self.collisions = {}    # phrase -> {names}
        self.oov = {}           # name -> [missing words]
        by_name = {normalize(n): (n, num) for n, num in contacts}
        candidates = collections.defaultdict(set)  # phrase -> {(name, number)}
        explicit = set()

        def add(phrase, target, is_alias=False):
            phrase = normalize(phrase)
            if not phrase:
                return
            missing = [w for w in phrase.split() if not in_vocab(w)]
            if missing:
                self.oov.setdefault(target[0], [])
                self.oov[target[0]] = sorted(set(self.oov[target[0]] + missing))
                return
            candidates[phrase].add(target)
            if is_alias:
                explicit.add(phrase)

        first_count = collections.Counter()
        last_count = collections.Counter()
        for name, _ in contacts:
            words = normalize(name).split()
            if len(words) >= 2:
                first_count[words[0]] += 1
                last_count[words[-1]] += 1

        for name, number in contacts:
            target = (name, number)
            words = normalize(name).split()
            add(" ".join(words), target)
            if len(words) >= 2:
                add(" ".join(reversed(words)), target)  # "meier anna" and "anna meier"
                if short_names:
                    # a lone first/last name only if nobody else shares it
                    if first_count[words[0]] == 1:
                        add(words[0], target)
                    if last_count[words[-1]] == 1:
                        add(words[-1], target)

        for spoken, tgt in aliases:
            if re.fullmatch(r"[+\d\s/()-]+", tgt):
                add(spoken, (spoken, tgt), is_alias=True)
            elif normalize(tgt) in by_name:
                add(spoken, by_name[normalize(tgt)], is_alias=True)
            else:
                log.warning("alias '%s' points to unknown contact '%s'", spoken, tgt)

        # A name we couldn't add because of a missing word is fixed by an alias.
        aliased = {t[0] for p in explicit for t in candidates[p]}
        self.oov = {k: v for k, v in self.oov.items() if k not in aliased}

        for phrase, targets in candidates.items():
            numbers = {dialable(t[1]) for t in targets}
            if len(numbers) == 1:
                self.phrases[phrase] = sorted(targets)[0]
            else:
                self.collisions[phrase] = sorted(t[0] for t in targets)

    def grammar(self):
        return json.dumps(sorted(self.phrases) + ["[unk]"], ensure_ascii=False)


def build_directory(model):
    contacts = parse_phonebook(fetch_phonebook())
    aliases = load_aliases(CFG["aliases"])
    d = Directory(contacts, aliases, lambda w: model.find_word(w) >= 0, CFG["short_names"])
    log.info("%d contacts, %d phrases, %d without a usable spelling, %d collisions",
             len(contacts), len(d.phrases), len(d.oov), len(d.collisions))
    for name, words in d.oov.items():
        log.warning("not callable yet: %s (model doesn't know: %s) -> add an alias",
                    name, ", ".join(words))
    for phrase, names in d.collisions.items():
        log.warning("ambiguous, left out: '%s' = %s", phrase, " / ".join(names))
    return d


# --------------------------------------------------------------------------
# Dialing
# --------------------------------------------------------------------------

class Phone:
    def __init__(self, dry_run=False):
        self.dry_run = dry_run
        self.s = requests.Session()
        self.s.auth = (CFG["phone_user"], CFG["phone_password"])
        self.s.verify = False
        self.base = CFG["dial_url"].split("/servlet")[0].format(ip=CFG["phone_ip"])
        if CFG["keepalive_s"] and not dry_run:
            threading.Thread(target=self._keepalive, daemon=True).start()

    def _keepalive(self):
        # keeps the TLS connection open so dialing doesn't pay for a handshake
        while True:
            try:
                self.s.get(self.base + "/", timeout=3)
            except Exception as e:
                log.debug("keepalive: %s", e)
            time.sleep(CFG["keepalive_s"])

    def dial(self, number):
        url = CFG["dial_url"].format(ip=CFG["phone_ip"], number=dialable(number))
        if self.dry_run:
            log.info("[dry-run] would GET %s", url)
            return True
        r = self.s.get(url, timeout=3)
        if r.status_code != 200:
            log.error("phone answered HTTP %s: %s", r.status_code, r.text[:200])
        return r.status_code == 200


# --------------------------------------------------------------------------
# Feedback (LED is optional)
# --------------------------------------------------------------------------

class Feedback:
    def __init__(self, led_pin):
        self.led = None
        if led_pin is not None:
            from gpiozero import LED
            self.led = LED(led_pin)

    def listening(self):
        if self.led:
            self.led.on()

    def ok(self):
        if self.led:
            self.led.off()

    def reject(self):
        if self.led:
            self.led.blink(on_time=0.08, off_time=0.08, n=4, background=True)


# --------------------------------------------------------------------------
# Recognition loop
# --------------------------------------------------------------------------

class Desk:
    def __init__(self, dry_run=False):
        import vosk
        vosk.SetLogLevel(-1)
        self.vosk = vosk
        t = time.monotonic()
        self.model = vosk.Model(CFG["model"])
        log.info("model loaded in %.1fs", time.monotonic() - t)
        self.rate = self._pick_rate()
        self.lock = threading.Lock()
        self._rebuild()
        self.phone = Phone(dry_run)
        self.fb = Feedback(CFG["led_pin"])
        self.audio = queue.Queue()
        self.events = queue.Queue()   # ("press"|"release", monotonic time)

    def _pick_rate(self):
        import sounddevice as sd
        try:
            sd.check_input_settings(device=CFG["audio_device"], samplerate=16000,
                                    channels=1, dtype="int16")
            return 16000
        except Exception:
            rate = int(sd.query_devices(CFG["audio_device"], "input")["default_samplerate"])
            log.info("mic doesn't do 16 kHz, using %d Hz (Vosk resamples)", rate)
            return rate

    def _rebuild(self):
        d = build_directory(self.model)
        rec = self.vosk.KaldiRecognizer(self.model, self.rate, d.grammar())
        rec.SetWords(True)
        with self.lock:
            self.dir, self.rec = d, rec

    def _reloader(self):
        last = Path(CFG["cache"]).read_bytes() if Path(CFG["cache"]).exists() else b""
        while True:
            time.sleep(CFG["reload_s"])
            try:
                fetch_phonebook()
                now = Path(CFG["cache"]).read_bytes()
                if now != last:
                    log.info("phonebook changed, rebuilding grammar")
                    self._rebuild()
                    last = now
            except Exception as e:
                log.warning("phonebook reload failed: %s", e)

    # -- audio ---------------------------------------------------------------

    def _audio_cb(self, data, frames, t, status):
        self.audio.put(bytes(data))

    # -- decision ------------------------------------------------------------

    def _decide(self, results):
        """results: list of Vosk JSON results for one press."""
        hits = []
        for r in results:
            words = r.get("result", [])
            text = r.get("text", "").strip()
            if not text or "[unk]" in text:
                continue
            conf = min((w.get("conf", 0) for w in words), default=0)
            hits.append((text, conf))
        if not hits:
            return None, "heard nothing usable"
        phrases = {h[0] for h in hits}
        if len(phrases) > 1:
            return None, f"heard several names: {sorted(phrases)}"
        text, conf = max(hits, key=lambda h: h[1])
        if conf < CFG["min_conf"]:
            return None, f"'{text}' only {conf:.2f} sure"
        target = self.dir.phrases.get(text)
        if not target:
            return None, f"'{text}' not in directory"
        return (text, conf, target), None

    # -- main loop -----------------------------------------------------------

    def run(self):
        import sounddevice as sd
        threading.Thread(target=self._reloader, daemon=True).start()
        block = int(self.rate * CFG["block_ms"] / 1000)
        preroll = collections.deque(maxlen=max(1, CFG["preroll_ms"] // CFG["block_ms"]))
        tail_blocks = max(1, -(-CFG["tail_ms"] // CFG["block_ms"]))

        state, results, pressed_at, released_at, tail_left = "idle", [], 0.0, 0.0, 0
        with sd.RawInputStream(samplerate=self.rate, blocksize=block, device=CFG["audio_device"],
                               channels=1, dtype="int16", callback=self._audio_cb):
            log.info("ready - hold the button and say a name")
            while True:
                chunk = self.audio.get()

                while not self.events.empty():
                    ev, t = self.events.get_nowait()
                    if ev == "press" and state == "idle":
                        state, results, pressed_at = "listening", [], t
                        self.fb.listening()
                        self.lock.acquire()          # no grammar swap mid-utterance
                        for c in preroll:
                            if self.rec.AcceptWaveform(c):
                                results.append(json.loads(self.rec.Result()))
                    elif ev == "release" and state == "listening":
                        state, released_at, tail_left = "tail", t, tail_blocks

                if state == "idle":
                    preroll.append(chunk)
                    continue

                if self.rec.AcceptWaveform(chunk):
                    results.append(json.loads(self.rec.Result()))

                if state == "tail":
                    tail_left -= 1
                    if tail_left > 0:
                        continue
                    results.append(json.loads(self.rec.FinalResult()))
                    self.rec.Reset()
                    self.lock.release()
                    state = "idle"
                    preroll.clear()
                    self._finish(results, pressed_at, released_at)

    def _finish(self, results, pressed_at, released_at):
        held = (released_at - pressed_at) * 1000
        if held < CFG["min_press_ms"]:
            log.info("press too short (%.0f ms), ignored", held)
            self.fb.ok()
            return
        decided = time.monotonic()
        hit, why = self._decide(results)
        if not hit:
            log.info("no call: %s  (%.0f ms after release)", why, (decided - released_at) * 1000)
            self.fb.reject()
            return
        text, conf, (name, number) = hit
        ok = self.phone.dial(number)
        done = time.monotonic()
        log.info("'%s' -> %s %s  conf %.2f | decided %.0f ms, phone answered %.0f ms after release%s",
                 text, name, number, conf, (decided - released_at) * 1000,
                 (done - released_at) * 1000, "" if ok else "  (DIAL FAILED)")
        if ok:
            self.fb.ok()
        else:
            self.fb.reject()

    # -- inputs --------------------------------------------------------------

    def use_gpio(self):
        from gpiozero import Button
        self.button = Button(CFG["button_pin"], pull_up=True, bounce_time=0.02)
        self.button.when_pressed = lambda: self.events.put(("press", time.monotonic()))
        self.button.when_released = lambda: self.events.put(("release", time.monotonic()))
        log.info("button on GPIO%d", CFG["button_pin"])

    def use_keyboard(self):
        def loop():
            while True:
                input("[Enter] to start talking ")
                self.events.put(("press", time.monotonic()))
                input("[Enter] when done ")
                self.events.put(("release", time.monotonic()))
        threading.Thread(target=loop, daemon=True).start()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def cmd_check(args):
    import vosk
    vosk.SetLogLevel(-1)
    model = vosk.Model(CFG["model"])
    d = build_directory(model)
    print(f"\n{len(d.phrases)} callable phrases:")
    for phrase, (name, number) in sorted(d.phrases.items()):
        print(f"  {phrase:<32} -> {name} ({dialable(number)})")
    if d.oov:
        print("\nNot callable yet - the model doesn't know these words.")
        print("Add a line to aliases.txt spelling the name with words it does know, e.g.:")
        for name, words in sorted(d.oov.items()):
            print(f"  # {name}: unknown {', '.join(words)}")
            print(f"  ??? = {name}")
    if d.collisions:
        print("\nAmbiguous (left out, use the full name or an alias):")
        for phrase, names in sorted(d.collisions.items()):
            print(f"  {phrase}: {' / '.join(names)}")


def cmd_run(args):
    desk = Desk(dry_run=args.dry_run)
    if args.keyboard:
        desk.use_keyboard()
    else:
        desk.use_gpio()
    desk.run()


def main():
    p = argparse.ArgumentParser(description="syry desk: push-to-talk dialer for the Yealink")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the dialer")
    r.add_argument("--keyboard", action="store_true", help="use Enter instead of the GPIO button")
    r.add_argument("--dry-run", action="store_true", help="don't actually dial")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("check", help="show which names are callable and what needs an alias")
    c.set_defaults(fn=cmd_check)
    args = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args.fn(args)


if __name__ == "__main__":
    main()
