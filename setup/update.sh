#!/bin/bash
# deploy: git push on the mac, then `update` on the pi
set -e
cd "$(dirname "$0")/.."
git pull --ff-only
setup/install-syry.sh
