#!/usr/bin/env python3
"""the ring around the button: solid while it listens, pulsing while it thinks, and while nobody talks whatever the mood is:
dark, glowing, breathing, or blinking a number (n blinks, a break, again). ./light.py = shows them all"""
import threading
import time
from hardware import led

_mood = None                  # a function: 0 = dark, "glowing", "breathing", or how many blinks
_resting = threading.Event()  # nobody talks
_lock = threading.Lock()      # the led belongs to the resting loop only while resting


def solid():
    _busy()
    led.on()


def pulse():
    """vigorously"""
    _busy()
    led.pulse(fade_in_time=0.08, fade_out_time=0.08)


def idle(mood):
    """nobody talks: show mood(), asked again and again"""
    global _mood
    with _lock:
        _mood = mood
        led.off()
        _resting.set()


def _busy():
    with _lock:
        _resting.clear()
        led.off()  # also stops a pulse


def _show(value, seconds):
    """the resting loop's only way to the led: nothing happens once somebody pressed"""
    with _lock:
        if not _resting.is_set(): return False
        led.value = value
    time.sleep(seconds)
    return True


def _rest():
    while True:
        _resting.wait()
        mood = _mood()
        if mood == "breathing":
            for step in list(range(0, 21)) + list(range(20, -1, -1)):
                if not _show(step / 20, 0.08): break
        elif mood == "glowing":
            _show(0.04, 0.5)  # barely there
        elif mood:
            for _ in range(mood):
                if not (_show(1, 0.25) and _show(0, 0.25)): break
            _show(0, 1.5)
        else:
            _show(0, 0.5)


threading.Thread(target=_rest, daemon=True).start()

if __name__ == "__main__":
    for name, show in [("solid", solid), ("pulse", pulse), ("breathing", lambda: idle(lambda: "breathing")), ("glowing", lambda: idle(lambda: "glowing")), ("3 blinks", lambda: idle(lambda: 3)), ("dark", lambda: idle(lambda: 0))]:
        print(name)
        show()
        time.sleep(6)
