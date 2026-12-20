#!/bin/bash
# once per device, on a fresh raspberry pi os lite: /opt/syry/setup/setup.sh
set -e
cd "$(dirname "$0")/.."
NAME="syry"
SLOGAN="call by voice, offline"

echo "~~~ no swap: sd cards live longer ~~~"
sudo swapoff --all
sudo apt-get purge -y dphys-swapfile 2>/dev/null || true

echo "~~~ tools ~~~"
sudo apt-get update
sudo apt-get install -y git vim swig liblgpio-dev python3-dev libportaudio2 nftables   # swig + liblgpio: lgpio builds from source when pypi has no wheel for this python. portaudio: the microphone
curl -LsSf https://astral.sh/uv/install.sh | sh

echo "~~~ aliases + login banner ~~~"
cat > ~/.bash_aliases <<EOF
alias follow='journalctl -u $NAME -u $NAME-admin --follow'
alias errors='journalctl -u $NAME -u $NAME-admin -b -p emerg..err'
alias restart='sudo systemctl restart $NAME $NAME-admin'
alias status='systemctl status $NAME $NAME-admin'
alias update='/opt/$NAME/setup/update.sh'
cd /opt/$NAME && source .venv/bin/activate
EOF
printf '\n  %s by Problemli\n  >> %s <<\n\n  follow · errors · restart · status · update\n\n' "$NAME" "$SLOGAN" | sudo tee /etc/motd

echo "~~~ install ~~~"
setup/install-$NAME.sh

echo "~~~ settings hotspot ~~~"
setup/install-hotspot.sh   # after the install: it needs the venv
