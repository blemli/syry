#!/usr/bin/env python3
"""what is plugged into which pin (BCM numbers). ./hardware.py = bench test"""
import simulator  # on the mac: fake pins, buttons and leds pop up in the browser. does nothing on the pi
from gpiozero import Button, PWMLED

button = Button(17, hold_time=10)  # the switch: pin 11 and the ground next to it (pin 9). held for 10 seconds = wifi for the settings
led = PWMLED(27)                   # the ring: + on pin 13, - on ground (pin 14)

if __name__ == "__main__":
    from signal import pause
    led.pulse()
    button.when_pressed = lambda: print("pressed")
    button.when_released = lambda: print("released")
    button.when_held = lambda: print("held for 10 seconds")
    pause()
