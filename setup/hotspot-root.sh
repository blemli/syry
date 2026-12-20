#!/bin/bash
# what hotspot.py does as root. install-hotspot.sh copies it to /usr/local/sbin/<hostname>-hotspot (owned by root) and lets
# the service sudo this one file without a password, nothing else. only these words, nothing of the caller is passed on
CONNECTION="$(hostname)-hotspot"
IFACE=wlan0

case "$1" in
  firewall)      # the clients reach dhcp, dns, http and ping on the pi. nothing else, and nothing behind it
    nft -f - <<EOF
table inet $CONNECTION
delete table inet $CONNECTION
table inet $CONNECTION {
  chain forward {
    type filter hook forward priority -10; policy accept;
    iifname "$IFACE" meta l4proto tcp reject with tcp reset
    iifname "$IFACE" reject
    oifname "$IFACE" reject
  }
  chain input {
    type filter hook input priority -10; policy accept;
    iifname "$IFACE" udp dport { 53, 67, 5353 } accept
    iifname "$IFACE" tcp dport { 53, 80 } accept
    iifname "$IFACE" icmp type echo-request accept
    iifname "$IFACE" drop
  }
}
EOF
    ;;
  no-firewall)   nft delete table inet "$CONNECTION" ;;
  radio-on)      nmcli radio wifi on ;;
  radio-off)     nmcli radio wifi off ;;
  up)            nmcli con up "$CONNECTION" || exit 1
                 ip addr add 192.0.2.1/32 dev $IFACE 2>/dev/null   # what every name resolves to on the hotspot. gone again with the connection
                 exit 0 ;;
  down)          nmcli con down "$CONNECTION" ;;
  *)             echo "firewall | no-firewall | radio-on | radio-off | up | down"; exit 2 ;;
esac
