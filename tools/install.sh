#!/bin/sh
# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# tools/install.sh – per-user install for Scandalous
# Usage:
#   tools/install.sh            # install
#   tools/install.sh --uninstall  # remove desktop entry only
set -e

HERE=$(dirname "$(readlink -f "$0")")
REPO=$(dirname "$HERE")
UDEV_SRC="$REPO/plugins/drivers/einscan_hx/udev/70-einscan-hx.rules"
UDEV_RULES_DIR="${UDEV_RULES_DIR:-/etc/udev/rules.d}"
UDEV_DEST="${UDEV_DEST:-$UDEV_RULES_DIR/70-einscan-hx.rules}"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
DESKTOP_DIR="$DATA_HOME/applications"
DESKTOP_FILE="$DESKTOP_DIR/scandalous.desktop"
OLD_DESKTOP_FILE="$DESKTOP_DIR/hxscan.desktop"

# ── uninstall ────────────────────────────────────────────────────────────────
if [ "$1" = "--uninstall" ]; then
    removed=0
    for f in "$DESKTOP_FILE" "$OLD_DESKTOP_FILE"; do
        if [ -f "$f" ]; then
            rm "$f"
            echo "Removed $f"
            removed=1
        fi
    done
    [ "$removed" -eq 1 ] || echo "Nothing to remove: $DESKTOP_FILE not found"
    exit 0
fi

# ── install ──────────────────────────────────────────────────────────────────

# 1. Create the app environment from the lockfile
# With an NVIDIA GPU the mesher runs on it (the "gpu" group: CuPy and the CUDA libraries, about 2 GB). Without one,
# or if that install fails, everything runs on the CPU.
GPU_GROUP=""
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    GPU_GROUP="--group gpu"
    echo "==> NVIDIA GPU found: installing GPU support too."
fi
echo "==> Syncing Python environment (uv sync --frozen --no-dev $GPU_GROUP) …"
# shellcheck disable=SC2086
UV_PROJECT_ENVIRONMENT="$REPO/.venv" uv sync --frozen --no-dev $GPU_GROUP --project "$REPO" || {
    [ -n "$GPU_GROUP" ] || exit 1
    echo "    GPU support did not install; continuing on the CPU."
    UV_PROJECT_ENVIRONMENT="$REPO/.venv" uv sync --frozen --no-dev --project "$REPO"
}
echo "    Done."

# 2. Write the desktop entry (removing the old hxscan.desktop it replaces)
mkdir -p "$DESKTOP_DIR"
if [ -f "$OLD_DESKTOP_FILE" ]; then
    rm "$OLD_DESKTOP_FILE"
    echo "==> Removed the old $OLD_DESKTOP_FILE"
fi
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Scandalous
Comment=EinScan HX 3D scanner (handheld mode)
Exec=$REPO/bin/scandalous --handheld
Icon=camera
Terminal=false
Categories=Graphics;3DGraphics;Science;
StartupNotify=false
EOF
echo "==> Desktop entry written to $DESKTOP_FILE"

# 3. udev rule check (never sudo)
udev_ok=0
if [ -f "$UDEV_DEST" ] && cmp -s "$UDEV_SRC" "$UDEV_DEST"; then
    udev_ok=1
fi
if [ "$udev_ok" -eq 0 ]; then
    echo ""
    echo "WARNING: udev rule is missing or out of date."
    echo "Run these commands once (as root / with sudo):"
    echo ""
    echo "    sudo cp $UDEV_SRC $UDEV_DEST"
    echo "    sudo udevadm control --reload"
    echo "    sudo udevadm trigger"
    echo ""
fi

# 4. plugdev group check
if ! id -nG 2>/dev/null | tr ' ' '\n' | grep -qx plugdev; then
    echo "WARNING: your user is not in the 'plugdev' group."
    echo "Add yourself and re-login:"
    echo ""
    echo "    sudo usermod -aG plugdev $USER"
    echo ""
fi

echo "==> Install complete."
