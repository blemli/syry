# syry

*call by voice, offline*

<img src="syry.svg" alt="syry" width="200pt">

## use

1. plug in the purple cable, wait 30 seconds
2. hold the button: the ring lights up
3. say a name: "Anna Meier", "Meier Anna", "Anna", "Frau Meier", "Muster AG", "ruf Anna Meier an", "Anna Handy"
4. let go: the ring flickers, the number is on the telephone. lift the handset and it calls
5. the ring stays dark and nothing is on the telephone: it was not sure whom you meant. say it again
6. somebody new in cashctrl: click the button three times, the ring flickers while kurt fetches the names
7. hands full: click four times (or settings → "Lautsprecher"), the ring glows. now the telephone calls right away, on its loudspeaker. four clicks again, or midnight, and it is off
8. settings: http://syry.local. no network at hand: hold the button for 10 seconds and scan the sticker

## features

names from kurt · swiss surnames respelled for a german model (Waldvogel = "wald vogel") · teach it how you say a name · the 300 ms before the press count too · decides about 0.1 s after you let go · who you call often wins when two sound alike · settings in the browser, also over its own wifi · no cloud

## develop

```bash
gh repo clone blemli/syry && cd syry
uv venv && uv pip install --python .venv -r requirements.txt
.venv/bin/python syry.py            # no pi needed: button and ring pop up in the browser, the mac's microphone listens. right option key = the button
.venv/bin/python admin/backend.py   # settings on http://localhost:8080
.venv/bin/python phonebook.py       # what can be said for whom, and who needs teaching
.venv/bin/python phone.py "anna meier"   # dial without talking
```

every module is its own bench test: `microphone.py` (what does it hear? on the pi the service has the microphone: `sudo systemctl stop syry` first), `swiss.py rüegg`, `light.py`, `hardware.py`, `trouble.py`, `hotspot.py`, `history.py`, `logli.py`, `recordings.py`, `loudspeaker.py`.
without a microphone: `SYRY_MIC=some.wav .venv/bin/python syry.py` plays the file (16 kHz mono) into the microphone with every press.

## deploy

`git push`, then on the pi: `update`

## maintain

`ssh syry` (key only): `follow` · `errors` · `restart` · `status` · `update`

the log from afar: with `"logli_secret"` in `~/.config/syry/config.json` every line also goes to https://log.problem.li/#@syry (`logli.py`): what was heard, who was meant, what was dialled. names and numbers leave the house then, without the key nothing does. `./logli.py` sends one line.

## install

fresh pi: [setup-raspberry.md](~/problemli/howto/setup-raspberry.md), then `/opt/syry/setup/setup.sh` (sudo asks for the password of "syry Raspberry Login"). after that:

1. http://syry.local: the address of the telephone and of kurt
2. the phone's login, by hand: `~/.config/syry/config.json` gets `"phone_user"` and `"phone_password"`. then `./phone.py --trust`: this is my phone
3. on the yealink's web page, Features → Remote Control → Action URI allow IP list: the pi's address. the first call asks on the phone's display, say yes
4. the sticker: `scp syry:sticker.svg .`, print it 3 cm wide, stick it on the box

## names

syry only ever hears what is in kurt's phonebook, it cannot dial anything else. per person: first and last name in both orders, the first name alone (if nobody shares it), Herr/Frau and the last name, the firm. "ruf ... an" and "... anrufen" around it are fine.

the german model does not know many swiss names. `swiss.py` spells them with words it does know, and tries what a swiss mouth makes of them (Bühlmann = "bühl mann" and "bühl me"). what it cannot spell, and whatever it keeps getting wrong, you teach: settings → "Namen aufnehmen", pick the person, hold the button and say the name your way. what the model heard becomes an "Übername". nicknames go there too ("mami"), also for a bare number.

why did it not understand? settings → "Zuletzt gehört" plays the last 5 things said into the box, with what it heard and whom it meant (`recordings.py`). the settings page has no login: whoever is in the lan can listen to them.

several numbers: the order in the settings decides, "Anna Handy / privat / Geschäft" picks one. kurt does not label the numbers yet, so syry guesses: 07x is a mobile, and of two alike the first is work. a `label="mobileWork"` on kurt's `<Telephone>` would end the guessing (`phonebook.KINDS`).

## ring

    solid       it listens
    flickering  it thinks
    dark        ready (or not sure whom you meant)
    glowing     ready, and it calls by itself on the loudspeaker (four clicks, until midnight)
    breathing   the settings wifi is open (10 minutes)
    blinking a number, break, again: something is missing
    2x  kurt does not answer (the names are the copy from last time)
    3x  the telephone does not answer, or it is not the trusted one (`./phone.py --trust`)
    4x  the microphone delivers nothing

## telephone

`https://<phone>/servlet?key=<number>` puts the number on the display. another model wants another url: `"dial_url"` in config.json, with `{phone}` and `{number}`.
`https://<phone>/servlet?key=number=<number>` makes it call right away, on the loudspeaker while the handset lies: that is the four clicks (`loudspeaker.py`, `"loud_url"` for another model). nobody looks at the display first then, so it is off by itself at midnight. try it: `./phone.py --loud 0521234567`
the yealink signs its own certificate, so syry is told once which one is its phone (`./phone.py --trust`) and gives the login to nobody else. the settings page has no login, so an address changed there is not enough: the same phone on a new address just works, another phone has to be entered over the settings wifi (somebody stands at the box) or trusted with `./phone.py --trust`.

who gets called often wins when two names sound alike. so that calls dialled by hand count too: yealink web page → Features → Action URL → Outgoing call: `http://syry.local:8765/call?n=$remote` (`history.py`, only the phone of the settings is listened to).

## settings wifi

where the lan is not at hand: hold the button for 10 seconds and the pi's wifi becomes an access point for 10 minutes (`hotspot.py`, ssid = hostname, random password made once by `setup/install-hotspot.sh`). the sticker's qr code joins it, and the phone opens the settings by itself (captive portal: the hotspot's dns answers every name with the pi, `admin/backend.py` sends the phone's connectivity check to the settings page until it has saved once). no internet for the clients, and they reach nothing on the pi but the settings page. the radio is off otherwise. the service is not root: for the six things that need it there is `setup/hotspot-root.sh`, the only file it may sudo without the password.

## wiring

    button, blue (NO)            pin 11 (GPIO17)
    button, green (COM)          pin 9 (ground)
    button ring, red             pin 13 (GPIO27)
    button ring, black           pin 14 (ground)
    button, yellow (NC)          nowhere (it opens when pressed)
    microphone                   usb, through the usb-c adapter

## parts

Checked = received.

- [x] [Raspberry Pi 4 Model B, 4 GB](https://www.galaxus.ch/de/s1/product/raspberry-pi-4-4gb-model-b-entwicklungsboard-kit-11267867) CHF 127.10
- [x] [Raspberry Pi PoE+ HAT](https://www.galaxus.ch/de/s1/product/raspberry-pi-poe-hat-entwicklungsboard-zubehoer-8772361) CHF 21.90 (for the Pi 3B+ and 4, 802.3af/at)
- [ ] [stacking header 2x20, extra tall](https://www.galaxus.ch/de/s1/product/play-zone-stacking-header-for-raspberry-pi-b-2x20-extra-tall-header-elektronikkabel-stecker-5997938) CHF 5.05 (the hat covers the pins: the four wires go onto this, under the hat)
- [x] [Joy-it BUTTON22B-M-RD](https://www.galaxus.ch/de/s4/product/joy-it-button22b-m-rd-tastschalter-250-vac-3-a-1-x-ausein-ik10-ip67-tastend-1-st-schalter-taster-21607598) CHF 9.70, ordered 20.12.2026 (momentary = "M", red ring 3-8 V, IP65, head 24.8 mm, 40 mm deep, cable with plug included)
- [x] [Satechi USB-A to USB-C adapter](https://www.galaxus.ch/de/s1/product/satechi-usb-a-usb-c-usb-a-usb-c-usb-adapter-12499334) CHF 6.70 (EAN 879961008093. the pi has no usb-c port for the microphone)
- [x] [Sennheiser XS Lav USB-C](https://www.galaxus.ch/de/s1/product/sennheiser-xs-lav-usb-c-mikrofon-23128803) CHF 46.90
- [x] [SanDisk Extreme microSDHC, 32 GB](https://www.galaxus.ch/de/s1/product/sandisk-extreme-uhs-i-v30-32-gb-microsdhc-u3-uhs-i-speicherkarte-6405532) CHF 23.90
- [x] [Wirewin patch cable Cat 6A S/FTP, 1 m, violett](https://alltron.ch/de/product/171815) CHF 6.75 (to a PoE port)
- [x] oak board, 18 mm (OBI) CHF 20.-
- [x] lamellos and wood glue
- [x] anti-slip mat for the bottom
- [x] 4 jumper wires
- [ ] [heat-shrink tubing, assortment](https://www.galaxus.ch/de/s4/product/bgs-schrumpfschlauch-sortiment-127x-schrumpfschlauch-22204816) CHF 7.50
- [x] gummi cord (elastic), the microphone hangs in it: the box passes no knocks on to it, the button's click included
- [ ] the qr sticker (see install)

Total CHF 275.50 for the ten parts with a price, of which CHF 34.45 are still to come (PoE+ HAT, stacking header, heat-shrink tubing). The gummi cord, glue, mat and jumper wires have no price here and are not counted.

## todo

- [x] on the pi: `update` (the short settings texts)
- [x] on the pi: `phone_user` and `phone_password` into `~/.config/syry/config.json`, the phone's address on http://syry.local, then `./phone.py --trust`
- [ ] yealink: the pi into the Action URI allow list, and the Action URL for outgoing calls (see telephone)
- [ ] first real call: does `servlet?key=` put the number on this yealink's display?
- [ ] a real swiss voice through the real microphone, and teach the names it misses
- [ ] hold the button for 10 seconds on the pi: does the settings wifi open, does the phone show the page?
- [ ] `scp syry:sticker.svg .`, print, stick it on
- [ ] the button is here: measure the ring's current on pin 1 before it goes to pin 13 (a pin gives 16 mA at most)
- [ ] order the PoE+ HAT and the stacking header, check first that the hat's four PoE pins still reach with the header in between
- [ ] kurt: a `label` on every `<Telephone>`, so "privat" and "Geschäft" are no guess
- [ ] git: take `.syry.py.swp` out of the history (rewrite main, force-push)
