#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 1 && $1 == --help ]]; then
    printf 'Usage: %s PROFILE [INTERFACE]\n' "$0"
    exit 0
fi
if [[ $# -lt 1 || $# -gt 2 || -z ${1:-} ]]; then
    printf 'Usage: %s PROFILE [INTERFACE]\n' "$0" >&2
    exit 2
fi

profile=$1
interface=${2:-wlan0}

active_profile() {
    nmcli --get-values GENERAL.CON-UUID device show "$interface"
}

ipv4_address() {
    nmcli --get-values IP4.ADDRESS device show "$interface"
}

if ! details=$(nmcli --escape no \
    --get-values connection.uuid,connection.type,802-11-wireless.ssid \
    connection show "$profile"); then
    printf 'No saved Wi-Fi profile named %s.\n' "$profile" >&2
    exit 1
fi
mapfile -t fields <<<"$details"
if [[ ${#fields[@]} -ne 3 || ${fields[1]} != 802-11-wireless || -z ${fields[2]} ]]; then
    printf 'Expected one saved Wi-Fi profile. Use its UUID if the name is ambiguous.\n' >&2
    exit 1
fi
target=${fields[0]}
ssid=${fields[2]}

previous=$(active_profile)
if [[ $previous == "$target" ]]; then
    address=$(ipv4_address)
    if [[ -z $address || $address == -- ]]; then
        printf '%s is active on %s but has no IPv4 address.\n' "$profile" "$interface" >&2
        exit 1
    fi
    printf '%s is already connected on %s.\n' "$profile" "$interface"
    exit 0
fi

if ! networks=$(nmcli --wait 12 --escape no --get-values SSID \
    device wifi list ifname "$interface" --rescan yes); then
    printf 'Wi-Fi scan failed. Keeping the current connection.\n' >&2
    exit 1
fi
if ! grep -Fqx -- "$ssid" <<<"$networks"; then
    printf 'Network %s is not visible. Keeping the current connection.\n' "$ssid" >&2
    exit 1
fi

if nmcli --wait 25 connection up uuid "$target" ifname "$interface" \
    && [[ $(active_profile) == "$target" ]] \
    && address=$(ipv4_address) && [[ -n $address && $address != -- ]]; then
    printf 'Connected to %s on %s (%s).\n' "$profile" "$interface" "$address"
    exit 0
fi

printf 'Switch failed or no IPv4 address was assigned.\n' >&2
if [[ -z $previous || $previous == -- ]]; then
    nmcli --wait 10 connection down uuid "$target" >/dev/null 2>&1 || true
    exit 1
fi
if [[ $(active_profile) == "$previous" ]]; then
    printf 'Previous Wi-Fi profile is still active.\n' >&2
    exit 1
fi
printf 'Restoring the previous profile.\n' >&2
if nmcli --wait 30 connection up uuid "$previous" ifname "$interface" \
    && [[ $(active_profile) == "$previous" ]]; then
    printf 'Previous Wi-Fi profile restored.\n' >&2
else
    printf 'Could not restore the previous profile on %s.\n' "$interface" >&2
    exit 2
fi
exit 1
