
## desk (Raspberry Pi 5, push-to-talk)

Hold the button, say a name, let go: the Yealink dials. Vosk only listens for the names in Kurt's phonebook (plus `aliases.txt`), and it decodes while you talk, so the call goes out about 100 ms after you release the button.

Wiring: button between GPIO17 and GND (optional LED + resistor on GPIO27). USB mic.

```bash
git clone https://github.com/blemli/syry && cd syry
./deploy/install-pi.sh                       # venv, German small model, systemd service
.venv/bin/python desk.py check               # which names are callable, which need an alias
.venv/bin/python desk.py run --keyboard --dry-run   # try it with Enter instead of the button
journalctl -u syry-desk -f                   # every press logs what it heard + latency
```

The model doesn't know some (Swiss) surnames. `check` lists them; add a line to `aliases.txt` spelling them with words it does know, e.g. `büel mann = Hans-Peter Bühlmann`.
