#!/usr/bin/env python3
"""call by voice, offline"""
import time
import click
from icecream import ic
from hardware import button
import microphone
import history
import hotkey
import hotspot
import light
import loudspeaker
from logli import error
import phone
import phonebook
import recordings
import teacher
import trouble

CLICK = 0.4   # a press shorter than this is a click, not a name
NEXT = 1.0    # seconds to the next click of the same row. no click for that long: the row is over and counted


def mood():
    """what the ring shows while nobody talks: dark · glowing = it calls by itself, on the loudspeaker ·
    breathing = the settings wifi is open · blinking = something is missing: 2x kurt, 3x the telephone, 4x the microphone"""
    return "breathing" if hotspot.is_open() else trouble.code() or ("glowing" if loudspeaker.is_on() else 0)


def clicked(clicks):
    """a row of clicks is over. 3: kurt asks cashctrl for the names now · 4: the loudspeaker on or off"""
    ic(clicks)
    if clicks == 3:
        light.pulse()
        try: phonebook.renew()                # kurt does not answer: the ring blinks 2x afterwards
        except Exception as e: error("phonebook", e)
    if clicks == 4: loudspeaker.switch()      # the ring glows while it is on


@click.command(help=__doc__)
def main():
    ic("syry starts")
    microphone.open()                         # the microphone listens always, into a small buffer
    phonebook.open()                          # kurt's names, asked again every 10 minutes
    phone.keep_warm()
    history.listen()                          # the yealink tells whom it called: they win when two names sound alike
    button.when_held = hotspot.open           # held for 10 seconds: wifi for the settings page (qr code on the box)
    clicks = 0                                # how many clicks the row has so far
    while True:
        light.idle(mood)
        if not button.wait_for_press(NEXT if clicks else None):
            clicked(clicks)
            clicks = 0
            continue
        pressed = time.monotonic()
        light.solid()
        microphone.listen(since=0.3)          # the last 300 ms before the press count too
        button.wait_for_release()
        held = round(time.monotonic() - pressed, 2)
        if hotspot.just_opened(): continue    # that was the long hold, not a name
        if held < CLICK:
            microphone.heard()                # stop listening, nothing was said
            clicks += 1
            continue
        clicks = 0
        light.pulse()
        if teacher.is_waiting():              # the settings page asked: remember how this name sounds
            said = microphone.heard_freely()
            ic("teaching", said, held)
            recordings.keep(*microphone.recording(), said, "")
            teacher.learn(said)
            continue
        heard = microphone.heard()
        said = [guesses[0][0] for guesses in heard if guesses]  # the best guess per utterance
        ic(said, held)
        who = phonebook.find(heard)
        ic(who)
        recordings.keep(*microphone.recording(), ", ".join(said), who.name if who else "")  # the settings page plays the last 5
        if who:
            phone.dial(phonebook.dialable(who.number), loud=loudspeaker.is_on())


if __name__ == "__main__":
    try: main()
    except Exception as e:
        error("syry stops", e)
        time.sleep(5)  # logli gets to hear of it
        raise
