# Demo Wi-Fi

On the Cubie, save the phone hotspot and the campus Wi-Fi as NetworkManager
profiles. Use `sudo nmtui edit` to enter credentials on the Cubie. List saved
profile names, then set the hotspot to a higher autoconnect priority.

```sh
nmcli -f NAME,TYPE,AUTOCONNECT,AUTOCONNECT-PRIORITY connection show
read -r -p 'Saved phone hotspot profile: ' HOTSPOT_PROFILE
read -r -p 'Saved campus Wi-Fi profile: ' CAMPUS_PROFILE
sudo nmcli connection modify "$HOTSPOT_PROFILE" connection.autoconnect yes \
  connection.autoconnect-priority 20
sudo nmcli connection modify "$CAMPUS_PROFILE" connection.autoconnect yes \
  connection.autoconnect-priority 10
```

NetworkManager uses these priorities when choosing a connection. To change an
already connected interface, pass the saved profile name or UUID to the script.
The second argument defaults to `wlan0`.

```sh
sudo ./scripts/switch_wifi.sh "$HOTSPOT_PROFILE"
sudo ./scripts/switch_wifi.sh "$CAMPUS_PROFILE"
```

If the target is outside scan range, the script keeps the current connection.
If switching fails or the target gets no IPv4 address, it tries to reactivate
the previous profile.

Use a local terminal or run the switch in a systemd unit over SSH. The unit can
finish after the Wi-Fi switch ends the SSH session. Run these commands from the
repository root.

```sh
sudo systemd-run --collect --unit=smartcane-wifi-switch \
  "$PWD/scripts/switch_wifi.sh" "$HOTSPOT_PROFILE"
journalctl -u smartcane-wifi-switch -n 30
```
