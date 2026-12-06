#!/bin/bash
# Connect already-paired Bluetooth earbuds and make them the default audio output.
# Usage: scripts/connect_airpods.sh [ADDRESS]   (default: the team's AirPods)
M=${1:-38:EC:0D:C8:F8:AB}
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

if systemctl is-active --quiet sddm; then
  echo "The login screen (sddm) is running and holds the Bluetooth audio."
  echo "Run: sudo systemctl stop sddm   (for good: sudo systemctl disable --now sddm)"
  exit 1
fi

echo "Take the earbuds out of the case (or open the lid)..."
for i in 1 2 3 4 5; do
  if bluetoothctl info "$M" | grep -q "Connected: yes"; then break; fi
  echo "Connecting (attempt $i)..."
  timeout 20 bluetoothctl connect "$M" >/dev/null 2>&1
  sleep 3
done

if ! bluetoothctl info "$M" | grep -q "Connected: yes"; then
  echo "Not connected. Check the earbuds are charged and out of the case, and that"
  echo "nearby phones and laptops have Bluetooth off."
  exit 1
fi

sleep 2
NAME=$(bluetoothctl info "$M" | sed -n 's/^\s*Name: //p')
ID=$(wpctl status | sed -n '/Sinks:/,/Sources:/p' | grep -F "$NAME" | grep -o '[0-9]\+\.' | head -1 | tr -d .)
if [ -z "$ID" ]; then
  echo "Bluetooth is connected but PipeWire shows no output for $NAME."
  echo "Run: systemctl --user restart wireplumber   then run this script again."
  exit 1
fi
wpctl set-default "$ID"
echo "Connected: $NAME is the default audio output."
espeak-ng -s 160 "AirPods connected" 2>/dev/null
