#!/usr/bin/env bash
# Run on the Pi 5 (Raspberry Pi OS Bookworm), from the syry folder.
set -euo pipefail
sudo apt-get update
sudo apt-get install -y python3-venv libportaudio2
python3 -m venv .venv
.venv/bin/pip install -e .

[ -f aliases.txt ] || cp aliases.example.txt aliases.txt
[ -f .env ] || { cp .env.example .env; echo "fill in .env, then re-run"; exit 1; }

.venv/bin/syry model
.venv/bin/syry check
sed "s#/home/pi/syry#$PWD#g; s#User=pi#User=$USER#" deploy/syry.service | sudo tee /etc/systemd/system/syry.service >/dev/null
sudo usermod -aG gpio,audio "$USER"
sudo systemctl daemon-reload
sudo systemctl enable --now syry
echo "running - logs: journalctl -u syry -f"
