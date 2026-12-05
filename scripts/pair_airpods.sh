#!/bin/bash
# Pair Bluetooth earbuds once: scan until they appear, then pair, trust and connect.
# Usage: scripts/pair_airpods.sh ADDRESS
# Put AirPods in pairing mode first: lid open, hold the case button until the light flashes white.
if [ -z "$1" ]; then
  echo "Usage: $0 ADDRESS   (find it with: bluetoothctl --timeout 30 scan on; bluetoothctl devices)"
  exit 2
fi
M=$1
LOG=/tmp/pair_airpods.log
echo "Scanning for $M (up to 90 s)..."
{
  # One bluetoothctl session keeps its pairing agent registered for the whole exchange.
  echo "agent NoInputNoOutput"; echo "default-agent"; echo "pairable on"; echo "scan on"
  for i in $(seq 90); do
    if bluetoothctl info "$M" 2>/dev/null | grep -q "Name"; then echo "Found after $i s, pairing..." >&2; break; fi
    sleep 1
  done
  echo "pair $M";    sleep 20
  echo "trust $M";   sleep 1
  echo "connect $M"; sleep 12
  echo "scan off";   echo "info $M"; sleep 2; echo "quit"
} | bluetoothctl > "$LOG" 2>&1
bluetoothctl trust "$M" >/dev/null 2>&1
sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -E "Pairing successful|Failed|Connection successful" | tail -4
bluetoothctl info "$M" | grep -E "Name|Paired|Trusted|Connected"
