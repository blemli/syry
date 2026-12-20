#!/usr/bin/env python3
"""
syry - call by voice, offline.

Hold the button (Pi) or the hotkey (Mac), say a name, let go: the Yealink dials.

Speech recognition is Vosk with a closed grammar built from Kurt's phonebook,
so it can only ever answer with a name from the list (or "don't know"). Audio
is decoded *while* you hold the key, so on release only a few milliseconds are
left to finish.

    syry run                # Pi: GPIO button.  Mac: hold right Option.
    syry run --keyboard     # anywhere: Enter to start, Enter to stop
    syry run --dry-run      # recognise, but don't dial
    syry check              # which names are callable, which need an alias
    syry call "anna meier"  # dial by name or number, no microphone
    syry model              # download the Vosk model

Config comes from .env - see .env.example.
"""
import platform
import collections
import zipfile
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
import click
from lxml import etree

load_dotenv()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HERE = Path(__file__).resolve().parent
log = logging.getLogger("syry")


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
    model_url=env("SYRY_MODEL_URL", "https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip"),
    hotkey=env("SYRY_HOTKEY", "alt_r"),   # Mac/desktop: key to hold (pynput name or a letter)
    button_pin=env("SYRY_BUTTON_PIN", 17, int),
    led_pin=env("SYRY_LED_PIN", None, int),
    audio_device=env("SYRY_AUDIO_DEVICE", None),
    # Probability (after the recent-calls boost) the best name needs before we dial.
    # A wrong guess only lands on the display - you'd just not lift the handset - so
    # this can be fairly relaxed. Tune it with the logs.
    min_conf=env("SYRY_MIN_CONF", 0.6, float),
    alternatives=env("SYRY_ALTERNATIVES", 8, int),   # n-best list from Vosk
    alt_temp=env("SYRY_ALT_TEMP", 1.0, float),       # turns Vosk scores into probabilities
    prior_weight=env("SYRY_PRIOR_WEIGHT", 1.0, float),  # 0 = ignore call history
    history=env("SYRY_HISTORY", str(Path.home() / ".cache/syry/calls.jsonl")),
    history_port=env("SYRY_HISTORY_PORT", 8765, int),  # 0 = off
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


def split_word(word, in_vocab, min_len=3, max_parts=3):
    """Split an unknown compound name into known pieces: 'waldvogel' -> ['wald', 'vogel'].
    Prefers the fewest, longest pieces. Returns None if the word is known or can't be split."""
    if in_vocab(word):
        return None
    best = None

    def walk(rest, parts):
        nonlocal best
        if not rest:
            if best is None or len(parts) < len(best):
                best = list(parts)
            return
        if len(parts) >= max_parts:
            return
        for i in range(len(rest), min_len - 1, -1):
            piece = rest[:i]
            if (len(rest) - i == 0 or len(rest) - i >= min_len) and in_vocab(piece):
                walk(rest[i:], parts + [piece])

    walk(word, [])
    return best if best and len(best) > 1 else None


class History:
    """Who you call, and how recently. Used only to break ties between similar names.
    Fed by syry's own dials and (optionally) by the Yealink's Action URL, so calls
    dialled by hand count too."""

    def __init__(self, path, half_life_days=30):
        self.path = Path(path)
        self.half_life = half_life_days * 86400
        self.lock = threading.Lock()

    def add(self, number, source="syry"):
        n = dialable(number)
        if not n:
            return
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps({"t": time.time(), "n": n, "src": source}) + "\n")

    def weights(self):
        """number -> recency-weighted call count (a call today = 1, 30 days ago = 0.5)."""
        out = collections.Counter()
        if not self.path.exists():
            return out
        now = time.time()
        with self.lock:
            lines = self.path.read_text().splitlines()[-5000:]
        for line in lines:
            try:
                e = json.loads(line)
                out[e["n"]] += 0.5 ** ((now - e["t"]) / self.half_life)
            except Exception:
                pass
        return out

    def serve(self, port):
        """Tiny HTTP endpoint for the Yealink Action URL, e.g.
        Outgoing call:  http://<pi>:8765/call?n=$remote"""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from urllib.parse import urlparse, parse_qs
        hist = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                q = parse_qs(urlparse(self.path).query)
                n = (q.get("n") or [""])[0]
                if n and not n.startswith("$"):
                    hist.add(n, "phone")
                    log.debug("phone reported call to %s", n)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("0.0.0.0", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        log.info("listening for Yealink call events on :%d/call?n=$remote", port)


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
            # "schneeberger" unknown? try "schnee berger"
            words = []
            for w in phrase.split():
                words += split_word(w, in_vocab) or [w]
            phrase = " ".join(words)
            missing = [w for w in words if not in_vocab(w)]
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
    def __init__(self, history, dry_run=False, keepalive=True):
        self.history = history
        self.dry_run = dry_run
        self.s = requests.Session()
        self.s.auth = (CFG["phone_user"], CFG["phone_password"])
        self.s.verify = False
        self.base = CFG["dial_url"].split("/servlet")[0].format(ip=CFG["phone_ip"])
        if keepalive and CFG["keepalive_s"] and not dry_run:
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
            return False
        if not CFG["history_port"]:
            # without the Action URL we only know what we put on the display
            self.history.add(number, "syry")
        return True


# --------------------------------------------------------------------------
# Feedback (LED is optional)
# --------------------------------------------------------------------------

class Feedback:
    def __init__(self, led_pin):
        self.led = None
        if led_pin is not None and is_raspberry_pi():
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

class Syry:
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
        self.history = History(CFG["history"])
        if CFG["history_port"]:
            self.history.serve(CFG["history_port"])
        self.phone = Phone(self.history, dry_run)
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
        t = time.monotonic()
        rec = self.vosk.KaldiRecognizer(self.model, self.rate, d.grammar())
        rec.SetMaxAlternatives(CFG["alternatives"])
        log.info("grammar with %d phrases compiled in %.1fs", len(d.phrases), time.monotonic() - t)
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

    def _rank(self, alternatives, weights):
        """One Vosk n-best list -> [(prob, phrase, (name, number), acoustic_prob)], best first.
        Several phrases for the same number ("anna meier", "meier anna") are pooled."""
        import math
        alts = [(a.get("confidence", 0.0), a.get("text", "").strip()) for a in alternatives]
        if not alts:
            return []
        top = max(c for c, _ in alts)
        ac = collections.defaultdict(float)
        phrase_for = {}
        for c, text in alts:
            p = math.exp((c - top) / CFG["alt_temp"])
            if not text or "[unk]" in text or text not in self.dir.phrases:
                key = None                       # "something else"
            else:
                target = self.dir.phrases[text]
                key = dialable(target[1])
                if key not in phrase_for:
                    phrase_for[key] = (text, target)
            ac[key] += p
        total = sum(ac.values())
        # prior: everyone starts at 1, each recent call adds up to 1 more
        post = {}
        for key, p in ac.items():
            prior = 1.0 + (weights.get(key, 0.0) if key else 0.0)
            post[key] = (p / total) * prior ** CFG["prior_weight"]
        z = sum(post.values())
        ranked = [(v / z, *phrase_for.get(k, ("[unk]", None)), ac[k] / total) for k, v in post.items()]
        return sorted(ranked, key=lambda r: -r[0])

    def _decide(self, results):
        """results: the Vosk JSON results of one press (usually one, more if you paused)."""
        weights = self.history.weights() if CFG["prior_weight"] else {}
        best = []
        for r in results:
            alts = r.get("alternatives")
            if alts is None:  # recognizer without n-best
                alts = [{"text": r.get("text", ""), "confidence": 0.0}]
            ranked = self._rank(alts, weights)
            if ranked and ranked[0][2] is not None:
                best.append(ranked)
        if not best:
            return None, "heard nothing usable"
        names = {r[0][1] for r in best}
        if len(names) > 1:
            return None, f"heard several names: {sorted(names)}"
        ranked = max(best, key=lambda r: r[0][0])
        shortlist = ", ".join(f"{p:.2f} {ph} (ac {a:.2f})" for p, ph, _, a in ranked[:3])
        log.info("candidates: %s", shortlist)
        prob, text, target, _ = ranked[0]
        if prob < CFG["min_conf"]:
            return None, f"not sure enough: {shortlist}"
        return (text, prob, target), None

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

    def use_hotkey(self):
        """Hold a key anywhere on the desktop (macOS needs Accessibility/Input Monitoring)."""
        from pynput import keyboard
        name = CFG["hotkey"]
        target = getattr(keyboard.Key, name, None) or keyboard.KeyCode.from_char(name)
        held = False

        def on_press(key):
            nonlocal held
            if key == target and not held:      # ignore auto-repeat
                held = True
                self.events.put(("press", time.monotonic()))

        def on_release(key):
            nonlocal held
            if key == target and held:
                held = False
                self.events.put(("release", time.monotonic()))

        keyboard.Listener(on_press=on_press, on_release=on_release, daemon=True).start()
        log.info("hold %s to talk", name)

    def use_auto(self):
        if is_raspberry_pi():
            self.use_gpio()
        elif platform.system() == "Darwin":
            self.use_hotkey()
        else:
            self.use_keyboard()


def is_raspberry_pi():
    try:
        return "raspberry pi" in Path("/proc/device-tree/model").read_text().lower()
    except OSError:
        return False


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def ensure_model():
    path = Path(CFG["model"])
    if path.exists():
        return path
    url = CFG["model_url"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".zip.part")
    click.echo(f"downloading {url}")
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with tmp.open("wb") as f, click.progressbar(length=total or None, label="model") as bar:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
                bar.update(len(chunk))
    with zipfile.ZipFile(tmp) as z:
        top = z.namelist()[0].split("/")[0]
        z.extractall(path.parent)
    tmp.unlink()
    if (path.parent / top) != path:
        (path.parent / top).rename(path)
    click.echo(f"model in {path}")
    return path


def load_model():
    import vosk
    vosk.SetLogLevel(-1)
    return vosk.Model(str(ensure_model()))


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="debug logging")
def cli(verbose):
    """syry - call by voice, offline."""
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


@cli.command()
@click.option("--keyboard", is_flag=True, help="Enter to start/stop instead of button or hotkey")
@click.option("--dry-run", is_flag=True, help="recognise, but don't dial")
def run(keyboard, dry_run):
    """Push-to-talk dialer: button on the Pi, hotkey on the Mac."""
    ensure_model()
    s = Syry(dry_run=dry_run)
    if keyboard:
        s.use_keyboard()
    else:
        s.use_auto()
    s.run()


@cli.command()
def check():
    """Show which names are callable and which need an alias."""
    d = build_directory(load_model())
    click.echo(f"\n{len(d.phrases)} callable phrases:")
    for phrase, (name, number) in sorted(d.phrases.items()):
        click.echo(f"  {phrase:<32} -> {name} ({dialable(number)})")
    if d.oov:
        click.echo("\nNot callable yet - the model doesn't know these words.")
        click.echo("Add a line to aliases.txt spelling the name with words it does know:")
        for name, words in sorted(d.oov.items()):
            click.echo(f"  # {name}: unknown {', '.join(words)}")
            click.echo(f"  ??? = {name}")
    if d.collisions:
        click.echo("\nAmbiguous (left out, use the full name or an alias):")
        for phrase, names in sorted(d.collisions.items()):
            click.echo(f"  {phrase}: {' / '.join(names)}")


@cli.command()
@click.argument("who")
@click.option("--dry-run", is_flag=True, help="show what would be dialed")
def call(who, dry_run):
    """Dial a number, or a name from the phonebook (closest match)."""
    import difflib
    if not re.search(r"[a-zA-ZäöüÄÖÜ]", who):
        number = who
    else:
        contacts = parse_phonebook(fetch_phonebook())
        d = Directory(contacts, load_aliases(CFG["aliases"]), lambda w: True, CFG["short_names"])
        key = normalize(who)
        hit = d.phrases.get(key)
        if not hit:
            close = difflib.get_close_matches(key, list(d.phrases), n=1, cutoff=0.75)
            hit = d.phrases[close[0]] if close else None
        if not hit:
            raise click.ClickException(f"nobody like '{who}' in the phonebook")
        click.echo(f"{hit[0]} ({dialable(hit[1])})")
        number = hit[1]
    history = History(CFG["history"])
    if not Phone(history, dry_run=dry_run, keepalive=False).dial(number):
        raise click.ClickException("phone didn't accept the call")


@cli.command()
def contacts():
    """List the phonebook as syry sees it."""
    for name, number in parse_phonebook(fetch_phonebook()):
        click.echo(f"{name:<40} {dialable(number)}")


@cli.command()
def model():
    """Download the Vosk model (if it isn't there yet)."""
    ensure_model()


if __name__ == "__main__":
    cli()
