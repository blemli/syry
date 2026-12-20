# syry
*call by voice, offline*

Hold a key, say a name, let go: the Yealink dials. Works on the Mac and in the desk box (Raspberry Pi 5).

Vosk only listens for the names in Kurt's phonebook (plus `aliases.txt`), and it decodes while you talk, so the call goes out about 100 ms after you let go. A wrong guess just shows up on the phone's display; you only call if you lift the handset.

## macOS

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
cp .env.example .env            # fill in phone + Kurt
.venv/bin/syry model            # downloads the German Vosk model (~45 MB)
.venv/bin/syry check            # which names are callable, which need an alias
.venv/bin/syry run              # hold right Option, say a name, let go
```

On first run macOS asks for **Microphone** access, and the hotkey needs **Input Monitoring** (System Settings → Privacy & Security) for your terminal. Other key: `SYRY_HOTKEY=f13` in `.env`.

## Desk box (Raspberry Pi 5)

Button between GPIO17 and GND (optional LED + resistor on GPIO27), USB mic.

```bash
git clone https://github.com/blemli/syry && cd syry
./deploy/install-pi.sh          # venv, model, systemd service
journalctl -u syry -f           # every press logs what it heard + latency
```

## Everywhere

```bash
syry run --keyboard --dry-run   # Enter instead of button/hotkey, don't dial
syry call "anna meier"          # dial by name (closest match) or number, no mic
syry contacts                   # the phonebook as syry sees it
```

**Names the model doesn't know:** compound surnames are split automatically (`waldvogel` → `wald vogel`). `syry check` lists the rest; add a line to `aliases.txt` spelling them with words it does know, e.g. `büel mann = Hans-Peter Bühlmann`.

**Close calls:** names you call often win when two sound alike (Meier/Maier). So calls dialled by hand count too, point the phone's Action URL at the machine running syry: Yealink web UI → Features → Action URL → **Outgoing call**: `http://<ip>:8765/call?n=$remote`. Only one machine can receive it; on the other set `SYRY_HISTORY_PORT=0` and it logs its own dials.
