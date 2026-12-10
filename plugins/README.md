# Plugins

One folder per extension point, one file or package per implementation:

    plugins/<point>s/<name>.py
    plugins/<point>s/<name>/__init__.py

The app reads these at start; nothing is installed. The same layout under `~/.config/scandalous/plugins/` holds a
user's own plugins. `docs/extension-points.md` says what a plugin must contain and lists the points.
