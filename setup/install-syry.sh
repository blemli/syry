#!/bin/bash
# python packages + the speech model + systemd services. safe to run again, update.sh does after every pull
set -e
cd "$(dirname "$0")/.."

echo "~~~ python packages ~~~"
[ -d .venv ] || ~/.local/bin/uv venv
~/.local/bin/uv pip install --python .venv -r requirements.txt

echo "~~~ speech model (45 MB, once) ~~~"
.venv/bin/python3 -c "import microphone; microphone.download()"

echo "~~~ services ~~~"
SERVICES=$(cd setup && ls *.service)
sudo cp -f setup/*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable $SERVICES
sudo systemctl restart $SERVICES
