# Scandalous: working in this repo

Native Linux software for the EinScan HX 3D scanner (original, type E3; USB 3267:5752). `README.md` explains the
pipeline, `docs/extension-points.md` the plugin mechanism, and `docs/driver-guide.md` the scanner driver interface.

## Where things are
| Folder | What is in it |
|---|---|
| `scandalous/` | The core, which knows no scanner: `ext.py` (the plugin mechanism), `pipeline.py`, `paths.py`, settings and keys |
| `scandalous/interfaces/` | One file per extension point: the contract an implementation meets |
| `scandalous/scanning/` | While a scan runs: frames, markers, tracking, per-frame cleanup, the live view |
| `scandalous/geometry/` | Clouds and meshes: cleaning, fusing, merging, meshing, segmenting |
| `scandalous/cad/` | Scan to CAD: fitted surfaces, the description and its fit, the solid, STEP and script |
| `scandalous/files/` | The scan file, its notes, the recordings |
| `scandalous/ai/`, `scandalous/agent/` | Code that asks a model; the tools an agent calls, and the MCP server |
| `plugins/<point>s/` | Every implementation of every extension point, the EinScan HX driver included |
| `app/` | The window |
| `bin/` | What a user runs: `bin/scandalous` (the app), `bin/scandalous-mcp` (the MCP server) |
| `tools/` | The installer, `cad_regress.py` and the sample-scan writer; a driver's own tools are in its folder |

## Check your work
`make` is the check, and CI runs it on every PR: lockfile, ruff, compile, every test. Tests are offline and use
fakes (no scanner, no network, no API key); new behaviour gets a test that fails without it. Dependencies live in
`pyproject.toml`, locked in `uv.lock`.

A change to the scan-to-CAD code (`scandalous/cad/describe/`, `scandalous/cad/describe_ai.py`) is also replayed over real
scans before its PR: `make cad-regress` runs every scan in the scans folder to its model with no API call and fails if one matches its
scan less well than the baseline. Put its table in the PR; with no scans of your own, say so in the PR.

## Adding to the app: use the extension points
Anything replaceable is added behind an interface, not by editing the code that calls it. Read the interface's
docstrings first; they are the contract. An interface is one file in `scandalous/interfaces/`; an implementation is one
file or folder in `plugins/<point>s/`, found at start with nothing to install (a pip package can use the entry-point group `scandalous.<point>` instead). The
user's choice is in `~/.config/scandalous/extensions.json`, made on the Settings window's Components page and used
without a restart; a plugin that fails to load is reported by name and skipped (`scandalous/ext.py`). Declare a new
point with a `title` and a `group`: what that page shows for it, and the heading it is listed under.

| To add | Implement | Register | Built-ins to copy from |
|---|---|---|---|
| A scanner | `scandalous.interfaces.driver.ScannerDriver` | a folder in `plugins/drivers/` | `plugins/drivers/fake.py` (no hardware), `plugins/drivers/einscan_hx/` (the HX) |
| A way to scan | `scandalous.interfaces.mode.ScanMode` | a file in `plugins/modes/` | `plugins/modes/laser.py` |
| Cloud to mesh, cleaning, fusing, merging | `Fusion`, `Merge`, `Clean` or `Mesh` in `scandalous.interfaces.stage` | a file in `plugins/stages/<stage>/` | `plugins/stages/clean/standard.py` |
| Scan to CAD model | `scandalous.interfaces.modeller.Modeller` | a file in `plugins/modellers/` | `plugins/modellers/surfaces.py` |
| An export format | `scandalous.interfaces.exporter.Exporter` | a file in `plugins/exporters/` | `plugins/exporters/stl.py` |
| An AI model | `scandalous.interfaces.provider.Provider` | a file in `plugins/providers/` | `plugins/providers/anthropic.py` |

- **Scanner driver.** A folder of the same shape as `plugins/drivers/einscan_hx/`. The emitter safety contract in
  `docs/driver-guide.md` is part of the interface. The core (`scandalous/`, `app/`) never imports a driver's modules; what
  the app needs from a scanner goes through `ScannerDriver`. With one scanner driver present it is chosen by itself.
- **Scan mode.** A mode says which light it needs (`emitter`: none, laser or projector) and gives its per-frame
  reconstructor; it never names a device command. The driver says which modes it can run (`supported_modes`) and
  turns the light on and off.
- **Pipeline stage.** The stages are `fusion`, `merge`, `clean` and `mesh`, with plain data between them (scan,
  cloud, mesh; mm). A replacement takes and returns the same data, so its neighbours do not change. The app's workers
  call stages through `scandalous.pipeline` and import no stage module.
- **Modeller and exporter.** A modeller turns a scan and its notes into a `Result`; an exporter writes a `Result` to
  a file. Neither knows about the window.
- **Model provider.** The only place a vendor SDK is imported. The guide text, the schema and the checks on the answer
  stay in the core. The app must keep working with no key: a feature that needs the model is off, with the reason
  shown.

A new kind of replaceable part gets its own interface and `ext.declare` call, with the current code as the built-in,
rather than a flag or a branch in the caller.

## Hard rules
- **Hardware needs its owner.** Never run anything against a real scanner unless the person whose scanner it is asks
  for that run. Lasers, the projector and LEDs turn on only after their go-ahead for that capture. Anything only the
  hardware can prove goes in the PR description as a check to be made on a scanner, and is never reported as verified.
- **Never send HID opcodes EE, EF, F3 or F6** (reboot, FPGA reset, firmware update, user-area write).
  `FORBIDDEN` in `plugins/drivers/einscan_hx/hid.py` must stay exactly that set, and emitter commands stay locked behind
  `unlock_emitters(yes=True)`.
- **Every path that starts emitters ends in `safe_idle()`**, including on errors.
- **Static analysis only.** Never execute the vendor's Windows binaries (no Wine, no VM). Do not commit vendor DLLs
  or decompiled vendor code.
- **Secrets and unit data stay out.** Credentials or passwords found in vendor files stay redacted in notes and code.
  No serial number, no file the vendor's software wrote, and no person's name goes in the tree.
- **No new heavy dependency without asking.** The mesher deliberately runs on numpy, scipy and pyqtgraph.

## Conventions
- Raw captures (`*.raw`) stay outside git, in the data folder (`scandalous.paths.DATA`). The calibration in
  `plugins/drivers/einscan_hx/calib/` is one unit's, kept as an example in the driver's own format.
- Geometry is in mm, in the left-camera frame unless a name says otherwise.
- Saved meshes wind outward. pyqtgraph's `shaded` shader lights the opposite side, so only the app's display reverses
  winding.
- Base PRs on `main`. The maintainer reviews and merges.
