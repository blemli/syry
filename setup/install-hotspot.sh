#!/bin/bash
# the settings hotspot (hotspot.py): wifi country + the dns trick that makes phones open the settings page. safe to run again
set -e
cd "$(dirname "$0")/.."
NAME=$(hostname)

echo "~~~ wifi country CH (the radio may not transmit without a regulatory domain) ~~~"
sudo raspi-config nonint do_wifi_country CH   # cmdline.txt cfg80211.ieee80211_regdom=CH + iw reg set; also turns the radio on
sudo nmcli radio wifi off                       # hotspot.py turns it on only while the settings hotspot is open

echo "~~~ hotspot dns: every name resolves to the pi (captive portal -> the settings page opens by itself), nothing upstream ~~~"
# 192.0.2.1 and not 10.42.0.1: android skips its http probe (and says "no internet" instead of "sign in") when the
# probe host resolves to a private address. hotspot.py adds 192.0.2.1 to wlan0 while the hotspot is open.
sudo mkdir -p /etc/NetworkManager/dnsmasq-shared.d
printf 'no-resolv\naddress=/#/192.0.2.1\n' | sudo tee /etc/NetworkManager/dnsmasq-shared.d/$NAME-hotspot.conf

echo "~~~ sudo without a password for the three commands hotspot.py needs, and for nothing else ~~~"
# raspberry pi os asks for the password at every sudo (seen on the 2026-12 image), and the service has nobody to type it
printf '%s ALL=(root) NOPASSWD: /usr/bin/nmcli, /usr/sbin/nft, /usr/bin/ip, /usr/sbin/ip\n' "$USER" | sudo tee /etc/sudoers.d/$NAME-hotspot
sudo chmod 440 /etc/sudoers.d/$NAME-hotspot
sudo visudo -cf /etc/sudoers.d/$NAME-hotspot

echo "~~~ the ap connection (random password: ./hotspot.py qr > sticker.svg) ~~~"
.venv/bin/python3 hotspot.py ensure
