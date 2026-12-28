#!/usr/bin/env python3
"""call by voice, offline"""
import click
from icecream import ic
from hardware import button
import microphone
import history
import hotkey
import hotspot
import light
import phone
import phonebook
import teacher
import trouble


def mood():
    """what the ring shows while nobody talks: dark · breathing = the settings wifi is open ·
    blinking = something is missing: 2x kurt, 3x the telephone, 4x the microphone"""
    return "breathing" if hotspot.is_open() else trouble.code()


@click.command(help=__doc__)
def main():
    microphone.open()                         # the microphone listens always, into a small buffer
    phonebook.open()                          # kurt's names, asked again every 10 minutes
    phone.keep_warm()
    history.listen()                          # the yealink tells whom it called: they win when two names sound alike
    button.when_held = hotspot.open           # held for 10 seconds: wifi for the settings page (qr code on the box)
    while True:
        light.idle(mood)
        button.wait_for_press()
        light.solid()
        microphone.listen(since=0.3)          # the last 300 ms before the press count too
        button.wait_for_release()
        if hotspot.just_opened(): continue    # that was the long hold, not a name
        light.pulse()
        if teacher.is_waiting():              # the settings page asked: remember how this name sounds
            teacher.learn(microphone.heard_freely())
            continue
        who = phonebook.find(microphone.heard())
        ic(who)
        if who:
            phone.dial(phonebook.dialable(who.number))


if __name__ == "__main__":
    main()
