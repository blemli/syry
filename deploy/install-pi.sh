#!/usr/bin/env bash
# Run on the Pi 5 (Raspberry Pi OS Bookworm), from the syry folder.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y python3-venv libportaudio2 unzip
python3 -m venv .venv
.venv/bin/pip install -r requirements-pi.txt

MODEL=vosk-model-small-de-0.15   # small models support runtime grammars; the big de-0.21 does not
mkdir -p ~/.cache/vosk
if [ ! -d ~/.cache/vosk/$MODEL ]; then
  curl -L -o /tmp/$MODEL.zip https://alphacephei.com/vosk/models/$MODEL.zip
  unzip -q /tmp/$MODEL.zip -d ~/.cache/vosk
fi
[ -f aliases.txt ] || cp aliases.example.txt aliases.txt
[ -f .env ] || { cp .env.example .env; echo "fill in .env, then re-run"; exit 1; }

.venv/bin/python desk.py check
sed "s#/home/pi/syry#$PWD#g; s#User=pi#User=$USER#" deploy/syry-desk.service | sudo tee /etc/systemd/system/syry-desk.service >/dev/null
sudo usermod -aG gpio,audio "$USER"
sudo systemctl daemon-reload
sudo systemctl enable --now syry-desk
echo "running - logs: journalctl -u syry-desk -f"
