# Extension points

Anything in scandalous that can be replaced with a new version is an **extension point**, coded to an interface:
scanner drivers, the model provider, meshing, mesh-to-model and exporters all follow the one mechanism in
`scandalous/ext.py`. This page lists the points and shows how to write, package and register an implementation.

## The points

| Point         | Entry-point group | What it replaces |
|---------------|-------------------|------------------|
| `driver`      | `scandalous.driver`   | The scanner driver (talks to the HX over HID) |
| `scan_mode`   | `scandalous.scan_mode` | The scan mode: the light it needs, its reconstructor, and the facts the app and pipeline ask of it |
| `modeller`    | `scandalous.modeller` | Scan → CAD model |
| `exporter`    | `scandalous.exporter` | Model → file format |
| `provider`    | `scandalous.provider` | The AI model the app asks (the first: Anthropic) |
| `fusion`      | `scandalous.fusion`   | Pipeline stage: one scan → its cloud |
| `merge`       | `scandalous.merge`    | Pipeline stage: several scans → one |
| `clean`       | `scandalous.clean`    | Pipeline stage: strays out of a scan |
| `mesh`        | `scandalous.mesh`     | Pipeline stage: a scan → a mesh |

A point is *declared* by its built-in: interface, default name, display name, version and factory. The four
pipeline stages have their folders one level down (`plugins/stages/fusion/`, `plugins/stages/mesh/`, ...) and are
called through `scandalous.pipeline`. The examples below use a made-up `mesher` point to show the mechanism.

## How it works

- **Declare** a point with `ext.declare(point, interface, default, display, version, factory)` — the interface is
  a subclass of `ext.ExtensionPoint`, the factory a zero-argument callable returning a fresh implementation.
- **Register** an implementation in code with
  `ext.register(point, name, display, version, factory)`, or through the entry-point group `scandalous.<point>`
  (one group per point).
- **List** what is installed with `ext.list_implementations(point)` →
  `[{"name", "display", "version", "source", "chosen", "broken"}, ...]`, built-in first.
- **Select** with `ext.get(point)` → the chosen implementation, or the built-in default.
- **The choice is a setting, not a constant**: `~/.config/scandalous/extensions.json` holds
  `{"<point>": "<name>", ...}`, read with `ext.load_settings()` and written with `ext.save_settings(...)`.
  A missing file, an unknown name or a broken plugin all fall back to the built-in.

A plugin that raises on import or on construction is **reported by name and skipped** — it never stops the app.
`ext.broken_notes(point)` gives a status-line note naming the broken implementations.

## Changing a choice while the app runs

The Settings window's **Components** page lists every point with the implementations found for it. Choosing another
and saving needs no restart: the next scan, model or export uses it.

- **Nothing changes in the middle of a scan or a job.** A change made while a capture, a mesh, a series or a model is
  running is kept, the status line says so, and it is made when that ends. The driver is open only inside a capture,
  and a capture ends by closing it, which leaves the emitters in safe idle; so a driver is only ever swapped closed.
- **A plugin that does not load** is in the list greyed out with its error under it, and cannot be chosen.
- **"Read the plugin folders again"** picks up a plugin file added or edited since the app started.

In code: `ext.choose({"<point>": "<name>"})` checks and saves a choice, `ext.chosen(point)` is the name in use, and
`ext.rescan()` reads the folders again. Code that keeps a built implementation compares `ext.generation()`, which goes
up on every saved choice and every rescan (the pipeline does this for its stages). A point is declared with a `title`,
which is what the page shows for it, and a `group`, the heading it is listed under (`Scanner`, `From a scan to a
mesh`, `CAD model`; a point with none is under `Other`). An implementation whose `name` is an identifier can give a
`display` string for the list to show instead.

## Plugins in folders

The quickest way to add an implementation is to put it in the point's folder. No install step, no packaging:

```
plugins/
  exporters/
    obj.py            one file: the implementation is named "obj"
  drivers/
    myscanner/        or a package, when it needs more than one module
      __init__.py
      protocol.py
```

- The folder is the point's name with an s (`drivers`, `exporters`, `modellers`), under `plugins/` in the repo and
  under `~/.config/scandalous/plugins/` for a user's own. The repo's are read first, and a name it holds cannot be
  replaced from the user's folder.
- One implementation per file or package. Its name, the one written in `extensions.json`, is the file's or
  folder's name. Files starting with `_` are not plugins.
- The implementation is the class in the module that implements the point's interface. A module with several says
  which: `PLUGIN = TheClass`. Its `name` and `version` attributes, when they are strings, are what the list shows.
- A plugin that fails to import is listed as broken with its error and skipped.
- `ext.rescan()` forgets what was loaded from folders, so a plugin added or edited while the app runs is read
  again on its next use.

Every point's implementations are there (`plugins/drivers/`, `plugins/modes/`, `plugins/modellers/`,
`plugins/exporters/`, `plugins/providers/`, `plugins/stages/<stage>/`), with the interfaces in `scandalous/interfaces/`.

## Writing an implementation

Pick a point, read its interface, and implement it:

```python
# mymesher/__init__.py
from scandalous import ext


class MyMesher(ext.ExtensionPoint):          # or the point's concrete interface, once declared
    def mesh(self, points, origins, **kwargs):
        ...                                   # returns what the point's interface promises
```

### Adding a scan mode

A scan mode is one object on the `scan_mode` point (the interface is `scandalous.interfaces.mode.ScanMode`) that answers, by
name, everything the app, the pipeline and the tools ask of a mode: its `id` (the stable identifier), `name` and
`version`, the light it needs from the scanner as a capability (`emitter`: `"none"`, `"laser"` or `"projector"`),
its per-frame `reconstructor` (mono frame → `(points, info)`, or `None` for a preview), and the facts
`handheld`, `brightness`, `skippable`, `keeps_reconstructor`, `emitter_on` and `emitter_off`.

A mode never names an HID property: how the light is actually switched is the driver's business. The driver
declares which modes it can run (`supported_modes()`) and sets the device up for one (`set_up_for_mode(mode)`,
plus `emitter_on(mode)` / `emitter_off(mode)`); the HX driver answers them from its own presets (its own `modes.py`), and
the fake driver supports every built-in mode.

Add a mode as a file, `plugins/modes/mymode.py` (or the same path under `~/.config/scandalous/plugins/`):

```python
from scandalous.interfaces.mode import ScanMode

class MyMode(ScanMode):
    id, name, version = "mymode", "My mode", "0.1"
    emitter = "laser"                       # the light it needs (a capability, not a device step)

    @property
    def reconstructor(self):
        return MyReconstructor()           # mono frame -> (points, info); None for a preview
```

From then on, nothing else changes: `pipeline.reconstruct("mymode")` returns its reconstructor, a
`HandheldSession(recon=...)` runs it. The
other facts (`handheld`, `brightness`, `skippable`, ...) have defaults in the interface. A mode can also ship in
a package through the entry-point group `scandalous.scan_mode`. The built-in modes are `preview`,
`preview_led`, `laser`, `handheld` and `led_scan`; the default is `laser`.

## Packaging and registering

Add an entry-point group to your package's `pyproject.toml` — one group per point, one entry per implementation:

```toml
[project.entry-points."scandalous.mesher"]
mymesher = "mymesher:MyMesher"
```

```bash
pip install mymesher        # or: uv tool install / uv pip install mymesher
```

Then choose it on the Settings window's Components page, or edit `~/.config/scandalous/extensions.json`:

```json
{
  "mesher": "mymesher"
}
```

Restart the app if you edited the file by hand. `ext.list_implementations("mesher")` shows it with its display name and version, and
`ext.get("mesher")` returns a fresh instance of it. If the plugin is broken, the app starts with the built-in
and the status line names the plugin and the error.

In-code registration (tests, or a point's own built-ins) needs no packaging:

```python
from scandalous import ext

ext.register("mesher", "mymesher", "My mesher", "0.1", lambda: MyMesher())
```
