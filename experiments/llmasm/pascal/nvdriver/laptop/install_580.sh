#!/bin/bash
# Step 1 (needs sudo, you run it over SSH): replace the stock 550.163.01 driver with stock 580.178.04
# (the version nvdriver targets; 580 is NVIDIA's last branch for Pascal). Then reboot.
#   ./install_580.sh            shows the plan, changes nothing
#   ./install_580.sh --yes      saves rollback data, installs, asks you to reboot
# Rollback (also printed at the end):  sudo apt install <the saved 550 package list>   then reboot.
# 550.163.01-0ubuntu0.24.04.2 is still in noble-updates (checked 2026-12-15), and the .debs are saved too.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BK="$HOME/nvidia-550-rollback"
mapfile -t OLD < <(dpkg-query -W -f='${Status} ${Package}\n' '*550*' 2>/dev/null | awk '/install ok installed/{print $4}' | grep -E '^(nvidia-|libnvidia-|linux-modules-nvidia-|linux-objects-nvidia-|linux-signatures-nvidia-|xserver-xorg-video-nvidia-)' || true)
[ ${#OLD[@]} -gt 0 ] || { echo "no installed 550 driver packages found; nothing to do"; exit 1; }
# top-level packages to swap: the metapackages and the kernel-module packages; apt pulls the libraries
NEW=()
for p in "${OLD[@]}"; do
  case "$p" in
    nvidia-driver-550|nvidia-driver-550-server|nvidia-headless-550|nvidia-headless-no-dkms-550|nvidia-utils-550|nvidia-dkms-550|nvidia-compute-utils-550|linux-modules-nvidia-550-*)
      NEW+=("${p/550/580}") ;;
  esac
done
echo "installed 550 packages (${#OLD[@]}):"; printf '  %s\n' "${OLD[@]}"
echo "will install: ${NEW[*]}"
echo "currently loaded: $(head -1 /proc/driver/nvidia/version 2>/dev/null)"
[ "${1:-}" = "--yes" ] || { echo; echo "dry run only. Re-run with --yes to: save rollback data to $BK, apt install the list above, then reboot yourself."; exit 0; }
pgrep -af 'bonsai|qwen3_pascal|llama-|run_night|run_control' && { echo "GPU jobs still running (above): stop them first"; exit 1; }
mkdir -p "$BK"; cd "$BK"
printf '%s\n' "${OLD[@]}" > packages-550.txt
dpkg-query -W -f='${Package}=${Version}\n' "${OLD[@]}" > packages-550-versions.txt
apt-get download $(cat packages-550-versions.txt) || echo "(some .debs could not be downloaded; apt can still reinstall 550 from noble-updates)"
cat /proc/driver/nvidia/version > loaded-version.txt 2>/dev/null || true
echo "rollback data saved in $BK"
sudo apt-get update
sudo apt-get install -y "${NEW[@]}"
echo
echo "installed. dkms/modules:"; dkms status 2>/dev/null | grep -i nvidia || ls /lib/modules/$(uname -r)/updates/dkms 2>/dev/null | grep -i nvidia || true
mokutil --sb-state 2>/dev/null | head -1 || true
cat <<MSG

NEXT: sudo reboot   (the 550 module stays loaded until then)
After the reboot, check: cat /proc/driver/nvidia/version   (should say 580.178.04) and nvidia-smi
Rollback if anything is wrong:
  cd $BK && sudo apt install \$(cat packages-550-versions.txt) && sudo reboot
  (or from the saved .debs: sudo apt install ./*.deb)
MSG
