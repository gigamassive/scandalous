# Copyright (C) 2026 The Scandalous contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Where things live. Calibration is versioned with the driver that owns it (plugins/drivers/einscan_hx/calib). Raw
captures and recordings stay outside the repo, in the data folder: ~/scandalous/data, or $SCANDALOUS_DATA when set.

The user's config folder is ~/.config/scandalous (config_dir, the one place that builds it): extensions.json, the
provider keys and the legacy anthropic_key live there. When the old ~/.config/hxscan folder exists and the new one
does not, it is moved to the new place once (file modes kept). The scans folder is ~/hxscans when that folder already
exists (a user's scans stay where they are), otherwise ~/scandalous; nothing in it is ever moved or renamed."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SCANDALOUS_DATA") or os.path.expanduser("~/scandalous/data")    # raw captures (not in git)
CAPTURE = os.path.join(DATA, "capture")
RAW_LASER = os.path.join(DATA, "calib", "laser")
AUTO_RECORDINGS = os.path.join(CAPTURE, "auto")           # the app's own recording of every live scan (pruned)
SCANS = os.path.expanduser("~/hxscans") if os.path.isdir(os.path.expanduser("~/hxscans")) \
    else os.path.expanduser("~/scandalous")               # where the app saves finished scans
PLUGINS = os.path.join(REPO, "plugins")                   # plugins/<point>s/: implementations that ship with the app


def config_dir():
    """The user's config folder: ~/.config/scandalous (or $XDG_CONFIG_HOME/scandalous). When ~/.config/hxscan
    exists and this one does not, the old folder is moved here once (extensions.json, keys/, the legacy
    anthropic_key, file modes kept). The key files are never read or written during the move, so a key can
    never be printed or logged on the way."""
    cfg_root = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    new = os.path.join(cfg_root, "scandalous")
    old = os.path.join(cfg_root, "hxscan")
    if not os.path.isdir(new) and os.path.isdir(old):
        os.makedirs(os.path.dirname(new), exist_ok=True)
        os.replace(old, new)
    return new


USER_PLUGINS = os.path.join(config_dir(), "plugins")      # the user's own, same layout; absent unless they make it
