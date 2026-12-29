#!/usr/bin/env python3
"""the microphone always listens into a small buffer. vosk turns what was said while the button was held into words.
./microphone.py = bench test: hold enter, speak, read what it heard. ./microphone.py anna meier "hans muster" = only these can be heard"""
import collections
import json
import os
import pathlib
import queue
import threading
import time
import click
from icecream import ic
from logli import error
from config import config

MODEL = os.path.expanduser("~/.cache/vosk/vosk-model-small-de-0.15")  # the small one: only it can be told which phrases to expect
MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-de-0.15.zip"
BLOCK = 0.02      # seconds of sound per piece
BUFFER = 1.0      # seconds the buffer keeps
TAIL = 0.06       # still heard after the release: the finger is faster than the mouth
SHORTEST = 0.25   # a shorter press is a slip of the finger
GUESSES = 8       # how many guesses vosk gives per utterance
PRETEND = os.environ.get("SYRY_MIC")  # tests without a microphone: a 16 kHz mono wav, played from the start with every listen()

_model = None
_vocabulary = None
_rate = None
_phrases = None                 # what may be heard; None = not told yet
_strict = None                  # the recognizer that only knows _phrases
_built = None                   # (rate, phrases) _strict was made for
_blocks = queue.Queue()         # from the microphone
_ring = collections.deque(maxlen=round(BUFFER / BLOCK))
_take = None                    # the sound since listen(), None = nobody listens
_sound = b""                    # the last take, for heard_freely()
_results = []
_started = 0.0
_alive = 0.0                    # when the microphone last delivered sound that was not digital silence
_replay = None                  # PRETEND: position in the wav
_lock = threading.RLock()


def download():
    """the model, once: 45 MB"""
    if os.path.isdir(MODEL): return MODEL
    import io, zipfile, requests
    ic("downloading", MODEL_URL)
    zipped = requests.get(MODEL_URL, timeout=120)
    zipped.raise_for_status()
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    zipfile.ZipFile(io.BytesIO(zipped.content)).extractall(os.path.dirname(MODEL))
    return MODEL


def load():
    global _model
    if _model is None:
        import vosk
        vosk.SetLogLevel(-1)
        _model = vosk.Model(download())
    return _model


def vocabulary():
    """every word the model can hear, read out of the model file (openfst symbol table): vosk itself cannot list them"""
    global _vocabulary
    if _vocabulary is None:
        import struct
        data = pathlib.Path(download(), "graph", "Gr.fst").read_bytes()
        at = data.index(struct.pack("<i", 2125658996))  # the table's magic number
        name, = struct.unpack_from("<i", data, at + 4)
        count, = struct.unpack_from("<q", data, at + 8 + name + 8)
        at, _vocabulary = at + 8 + name + 16, set()
        for _ in range(count):
            length, = struct.unpack_from("<i", data, at)
            _vocabulary.add(data[at + 4:at + 4 + length].decode())
            at += 4 + length + 8
    return _vocabulary


def open():
    """from now on the microphone listens, always"""
    load()
    threading.Thread(target=_pretend if PRETEND else _microphone, daemon=True).start()
    threading.Thread(target=_digest, daemon=True).start()


def works():
    return bool(PRETEND) or time.monotonic() - _alive < 3


def expect(phrases):
    """from now on only these phrases can be understood"""
    global _phrases
    _phrases = sorted(set(phrases))


def listen(since=0.3):
    """start to listen, and take what the buffer still has of the last moment"""
    global _take, _started, _replay
    with _lock:
        _build()
        _results.clear()
        _take, _started, _replay = [], time.monotonic(), 0
        for block in list(_ring)[-round(since / BLOCK):]: _feed(block)


def heard():
    """stop listening. what was understood: per utterance vosk's guesses [(words, score), ...], the best first"""
    global _take, _sound
    if _take is None: return []
    time.sleep(TAIL)
    while not _blocks.empty(): time.sleep(0.005)
    with _lock:
        if _strict: _results.append(json.loads(_strict.FinalResult()))
        results, _sound, _take = list(_results), b"".join(_take), None
        if _strict: _strict.Reset()
    if time.monotonic() - _started < SHORTEST + TAIL: return []
    return [[(guess["text"], guess["confidence"]) for guess in result.get("alternatives", [])] for result in results]


def recording():
    """the sound of the last take and its rate, for recordings.py"""
    return _sound, _rate or 16000


def heard_freely():
    """stop listening. the same sound, but any german word is allowed: how does the model spell what was said?"""
    import vosk
    heard()
    free = vosk.KaldiRecognizer(load(), _rate or 16000)
    free.AcceptWaveform(_sound)
    return json.loads(free.FinalResult())["text"]


def _build():
    """a recognizer for the phrases, when they or the microphone changed"""
    global _strict, _built
    if _rate is None or _phrases is None or _built == (_rate, _phrases): return
    import vosk
    began = time.monotonic()
    _strict = vosk.KaldiRecognizer(load(), _rate, json.dumps(_phrases + ["[unk]"], ensure_ascii=False))
    _strict.SetMaxAlternatives(GUESSES)
    _built = (_rate, _phrases)
    ic("recognizer", len(_phrases), round(time.monotonic() - began, 2))


def _feed(block):
    _take.append(block)
    if _strict and _strict.AcceptWaveform(block): _results.append(json.loads(_strict.Result()))


def _digest():
    global _alive
    while True:
        block = _blocks.get()
        if any(block): _alive = time.monotonic()
        with _lock:
            if _take is None:
                _ring.append(block)
                _build()
            else:
                _feed(block)


def _microphone():
    """keep the microphone open. unplugged: look for it again every few seconds"""
    global _rate
    import sounddevice as sd
    while True:
        try:
            wanted = str(config().get("microphone", "usb")).lower()  # by hand in config.json: part of the name from `python -m sounddevice`
            named = [i for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] and wanted in d["name"].lower()]
            device = named[0] if named else None  # None = whatever the system calls its microphone
            if device is None and sd.default.device[0] < 0:
                raise RuntimeError("no microphone to be found. not plugged in? or the service has it: only one can listen (sudo systemctl stop syry)")
            try:
                sd.check_input_settings(device=device, samplerate=16000, channels=1, dtype="int16")
                rate = 16000
            except Exception:
                rate = int(sd.query_devices(device, "input")["default_samplerate"])  # vosk resamples
            with sd.RawInputStream(samplerate=rate, blocksize=round(rate * BLOCK), device=device, channels=1, dtype="int16",
                                   callback=lambda data, *_: _blocks.put(bytes(data))) as stream:
                _rate = rate
                ic("microphone", sd.query_devices(device, "input")["name"], rate)
                time.sleep(3)
                while stream.active and works(): time.sleep(1)
            error("microphone is silent or gone")
        except Exception as e:
            error("microphone", e)
        time.sleep(3)
        sd._terminate(); sd._initialize()  # portaudio only sees a replugged microphone after this


def _pretend():
    global _rate, _replay
    import wave
    with wave.open(PRETEND) as wav:
        _rate, sound = wav.getframerate(), wav.readframes(wav.getnframes())
    size = round(_rate * BLOCK) * 2
    while True:
        time.sleep(BLOCK)
        block = b""
        if _replay == 0:
            with wave.open(PRETEND) as wav: sound = wav.readframes(wav.getnframes())
        if _replay is not None and _replay < len(sound):
            block, _replay = sound[_replay:_replay + size], _replay + size
        _blocks.put(block.ljust(size, b"\0"))


@click.command(help=__doc__)
@click.argument("phrases", nargs=-1)
def main(phrases):
    open()
    if phrases: expect(phrases)
    while True:
        input("enter, then speak ")
        listen()
        input("enter when done ")
        ic(heard() if phrases else heard_freely())
        if not works(): print("the microphone delivers nothing")


if __name__ == "__main__":
    main()
