# Scandalous: 3D scanning on Linux, from scan to CAD model

Scandalous scans an object with a handheld 3D scanner, cleans the point cloud, meshes it, and turns it into a CAD
model (STEP / STL / a cadquery script). The AI features are optional: the app runs with no scanner and no API key.

![The app with a CAD model on show, a painted note, and the model's report](docs/img/screenshot.png)

*A scanned test plate: its two scans, the mesh and the CAD model down the left, the model on show with a note
painted on the dome, and on the right what the AI model saw and how well the model matches the scan.*

Every part that can be replaced (the scanner driver, the scan modes, each stage from scan to mesh, the scan-to-CAD
modeller, the export formats, the AI model) is a plugin behind an interface: see [How the code is laid
out](#how-the-code-is-laid-out) and [Extending it](#extending-it).

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/gigamassive/scandalous.git
cd scandalous
tools/install.sh
```

`tools/install.sh` creates `.venv` from the lockfile and writes a desktop entry
(`~/.local/share/applications/scandalous.desktop`) that opens the app in handheld mode. Run it again at any time to
update. To remove the desktop entry: `tools/install.sh --uninstall`.

To try it with no scanner, open the sample scan: `bin/scandalous samples/sample.scandalous`.

With an NVIDIA GPU the installer also adds GPU support (CuPy, about 2 GB) and the mesher runs on it; without one, or
with `SCANDALOUS_GPU=0`, everything runs on the CPU with the same results. By hand: `uv sync --group gpu`.

A real scanner needs its driver's one-time device setup (a udev rule and group membership). The installer prints the
exact commands when something is missing, and the driver's README has them. Opening a saved scan needs none of it.

## Scan an object
The app has one button.

1. Put the object on the marker board (white dots on black rings; at least 4 must stay in view), or stick markers on
   or around it to scan it in place. The app tells the two apart: when the markers lie on one flat board, the board is
   cut away and the mesh gets a flat base; otherwise nothing is cut and the mesh is an open surface.
2. `bin/scandalous`.
3. Press **SCAN**, then pull the scanner's trigger and sweep slowly at the distance the readout calls *good* (about
   40-55 cm); the light on the unit is green in range and red out of it. The trigger pauses and resumes. The cloud
   builds on the board grid as you go; a spot appears once 3 separate passes have hit it, which hides stray laser lines.
4. Press **STOP** (or hold the trigger). The app works out what is the object and what is stray (`scandalous/geometry/auto_clean.py`),
   picks the mesh resolution from the object's size (up to 120 mm: 0.2 mm, up to 250 mm: 0.3 mm, larger: 0.5 mm) and
   saves `hx_<timestamp>.stl`, `_mesh.ply` and `_scan.npz` in the scans folder (the scans folder is `~/scandalous`,
   or `~/hxscans` when that folder already exists). The line under the button says what it did.

<img src="docs/img/cloud.png" width="48%" alt="One scan as its point cloud"> <img src="docs/img/mesh.png" width="48%" alt="The mesh made from the scans">

*A scan as its point cloud, and the mesh made from two scans of the same part.*

### The scan file

A scan is kept whole in one file, `hx_<timestamp>.scandalous`: the scans as cleaned, the scan they were merged
into, the mesh, the CAD model, the notes and the description the model was built from.

- The card at the top left names the file on show, or where the next scan will be saved.
- The folder icon opens a saved scan (`bin/scandalous FILE.scandalous` does the same at start), the disk icon chooses
  the place and the name, and the gear shows the options.
- The small pictures under the card are the scans, the mesh and the model: click one to put it on show.
- The file is a zip of `.npy` arrays and JSON, so any zip tool can list or unpack it. Files from older versions
  (`.hxscan`, or a loose `_scan.npz`) open too.

Every live scan is also recorded, in the recordings folder (`~/scandalous/data/capture/auto`; set `SCANDALOUS_DATA`
to keep raw data somewhere else). The newest three recordings, at most 30 GB, are kept.

### The CAD model

Press **Model** and the AI model looks at pictures of the scan, says what the part is, and a CAD model is fitted to
the scan from that description. The card on the right says what was seen and how well the model matches.

- **The colours are the model's miss against the scan:** grey where it is on the scan, red where the scan stands
  outside it, blue where the scan is inside it, full colour at 1 mm, dark where nothing was scanned.
  The round switch in the corner of the Model thumbnail takes the colours off, to see the model alone.
- **Every press of Model leaves a log** beside the scan, `NAME_model_log/<time>/`: each picture and text sent, each
  answer as it came, the description made of it, and what measuring it gave. The key is never logged. When a model
  comes out wrong, that folder shows what the AI model was given.

### Correcting it with notes

Paint on the model where something is wrong and say what is there, in your own words; or type a note about the
whole part in the card ("the edges are chamfered"). **Update model** applies every note the model has not seen yet.

A note can also take scan noise out. Paint the bump or the rough patch and say it is noise: the scan points under
the paint are left out, and the surface runs past the place on what is around it. The report says what was left out
for which note.

### Parts that are not boxes

<img src="docs/img/sections.png" width="48%" alt="A twisted column modelled as a body of sections"> <img src="docs/img/freeform.png" width="48%" alt="A lobed blob modelled as one freeform skin">

- **A body of sections** (a vase, a twisted column, a sculpted handle): the outline is measured from the scan every
  2.5 mm of height, with a smooth skin through the outlines and a flat top. Features on the flat top are still
  modelled; nothing on its sides is.
- **One freeform skin** (a dome, a pebble, a cloud of rounded lobes, a handle lying down): a part with no flat top
  that comes down to the board all round is one smooth skin over the whole part.

### The options

<img src="docs/img/options.png" width="230" align="right" alt="The options panel">

Everything the app decides by itself can still be set by hand under the gear on the file card:

- **Scanning:** the mode, board or in place, laser brightness, and **Colour pass** (lasers off, white LEDs on; sweep
  again and the saved mesh gets vertex colours).
- **View** and **Mesh:** the resolution, **Mesh + save STL…** with a file dialog, the PLY export.
- **CAD model:** how the model is made and the file it is saved as.
- **Several scans of one object:** scan each side, **Add scan to series**, then **Merge series + save STL…**.
- **Scanner**, and **Advanced** for what few people need (a replay file as the source, keeping the raw recording).
- **Settings…** at the foot: the AI model's key, and which plugin does each job.

<br clear="right">

## The AI features (optional)

The AI features are optional. The app runs with **no API key**: without one, the AI buttons are simply disabled. It
**never ships a key** — you provide your own, and it is never logged, printed, or sent anywhere except the model
provider.

When a key **is** set, here is what is sent (stated in `scandalous/cad/describe_ai.py`): only the pictures rendered from the scan
(its shape, and its colours when it has them), the candidates' sizes, and the user's hint. **No paths, no names, no
key** leave the machine.

**Key setup** — pick one:

1. Environment variable (recommended for scripts):

       export ANTHROPIC_API_KEY=sk-ant-...

2. Persistent login via the Anthropic CLI (`ant`):

       pip install anthropic-cli   # one-time
       ant auth login              # follows the browser OAuth flow

Or save it in the app: **Settings…** keeps it in `~/.config/scandalous/keys/` (mode 600). An older
`~/.config/scandalous/anthropic_key` is still read.

**Cost note:** each request sends up to four 768 px PNG images plus a JSON region summary
(typically under 15 KB of text) to the model with adaptive thinking. At current pricing this is roughly $0.10–$0.40
per cleanup call, depending on thinking depth and the size of the reply. The request ID and token counts are shown in
the status bar after each call so you can monitor usage.

The model is a plugin (`plugins/providers/anthropic.py` is the first, and the only place a model provider's SDK is imported).
A provider says what it supports (pictures, structured output, tools), and the app turns a feature off with the
reason when its provider lacks what the feature needs. To use another model, see [Extending it](#extending-it).

## Work on scans with Claude (MCP)

`bin/scandalous-mcp` serves Scandalous's scan and mesh tools to Claude over MCP (stdio): list, load, inspect, render views, measure,
transform, cut, mesh, merge scans, save STL and undo. It reads and writes files only in its workspace folder
(`--workdir`, default `~/hx_agent`), so copy the `*_scan.npz` or `.stl` files you want worked on there. It makes no model
calls, needs no API key, and cannot reach the scanner. Run `tools/install.sh` first so `.venv` has the `mcp` package.

Claude Code:

    claude mcp add scandalous -- /path/to/scandalous/bin/scandalous-mcp
    claude mcp add scandalous -- /path/to/scandalous/bin/scandalous-mcp --workdir ~/scans     # another folder

Claude Desktop: add the server to `claude_desktop_config.json` (on Linux `~/.config/Claude/claude_desktop_config.json`)
and restart the app:

    {
      "mcpServers": {
        "scandalous": {"command": "/path/to/scandalous/bin/scandalous-mcp", "args": ["--workdir", "/home/you/hx_agent"]}
      }
    }

Then ask, for example: "load part_scan.npz, show me the top view, and mesh it at 0.3 mm".

**Region cleanup example — "keep only the dashboard":**

    # In Claude Code (after the scandalous MCP is set up)
    # 1. Load the scan and segment it to see what regions exist:
    segment_regions("car_interior")
    # Claude shows numbered colour images; region 1 might be the large floor plane,
    # region 2 the dashboard surface, region 3 small clumps, etc.
    # 2. Confirm with the user, then keep only the dashboard region:
    keep_regions("car_interior", [2])
    # 3. Mesh the cleaned scan:
    mesh_scan("car_interior", voxel=0.5)

You can also use `remove_regions` to drop unwanted parts (e.g. the floor plane), or `clip_plane` to cut
everything below a picked set of surface points:

    clip_plane("car_interior", from=[[10,0,5],[30,0,5],[-10,20,5]], keep="above")

## How the code is laid out

| Folder | What is in it |
|---|---|
| `scandalous/` | The core. It knows no scanner: `ext.py` is the plugin mechanism, `pipeline.py` runs the stages |
| `scandalous/interfaces/` | One file per extension point: the contract an implementation meets |
| `scandalous/scanning/` | While a scan runs: frames, markers, tracking, per-frame cleanup, the live view |
| `scandalous/geometry/` | Clouds and meshes: cleaning, fusing, merging, meshing, segmenting |
| `scandalous/cad/` | Scan to CAD: fitted surfaces, the description and its fit, the solid, STEP and script |
| `scandalous/files/` | The scan file, its notes, the recordings |
| `scandalous/ai/`, `scandalous/agent/` | Code that asks a model; the tools an agent calls, and the MCP server |
| `plugins/` | Every implementation of every extension point, the scanner driver included |
| `app/` | The window |
| `bin/` | What a user runs: `bin/scandalous`, `bin/scandalous-mcp` |
| `tools/` | The installer and two maintenance scripts |
| `docs/` | The guides for plugin authors |

A scan goes through the code in this order:

1. **The driver** (`plugins/drivers/`) talks to the scanner: control, capture, the frame layout, the unit's
   calibration. The driver interface carries an emitter safety contract: lasers and projector stay locked until
   unlocked for a capture, and every capture ends in safe idle.
2. **The scan mode** (`plugins/modes/`) says which light it needs and gives the per-frame reconstructor. The laser
   mode finds line centres in both cameras, triangulates them and pairs them with the calibrated laser planes; the
   LED structured-light mode matches one projected speckle pattern between the cameras.
3. **Tracking** (`scandalous/scanning/markers.py`, `tracking.py`) finds the markers in each frame and places the
   frame in a marker map. `scandalous/scanning/scan.py` keeps only points that at least 3 other frames confirm.
4. **The pipeline stages** (`plugins/stages/`): *clean* decides what is the object and what is stray, *fusion* fuses
   the laser stripes into a weighted voxel field and carves away what the scanner looked through, *mesh* takes the
   surface from it with marching cubes, and *merge* fits several scans of one object together. Only plain data
   (scan, cloud, mesh; mm) crosses between them, so one can be replaced without its neighbours changing.
5. **The modeller** (`plugins/modellers/`) turns a scan and its notes into a CAD model. *By description* asks the AI
   model what the part is and fits that description to the scan (`scandalous/cad/describe/`); *by surface fitting*
   fits planes, cylinders, cones, spheres and freeform patches with no model call (`scandalous/cad/surfaces.py`).
6. **The exporter** (`plugins/exporters/`) writes the result: STEP, STL, a cadquery script that rebuilds the solid
   from named parameters, or a report.

## Extending it

Add a part by putting a file or a folder in the point's folder under `plugins/` (or under
`~/.config/scandalous/plugins/` for your own). There is nothing to install or register: it is found at start, and
chosen on the Settings window's Components page, with no restart. A plugin that fails to load is listed with its
error and skipped.

| To add | Implement | Put it in | Copy from |
|---|---|---|---|
| A scanner | `scandalous.interfaces.driver.ScannerDriver` | `plugins/drivers/` | `plugins/drivers/fake.py` |
| A way to scan | `scandalous.interfaces.mode.ScanMode` | `plugins/modes/` | `plugins/modes/laser.py` |
| Cleaning, fusing, meshing, merging | `Clean`, `Fusion`, `Mesh` or `Merge` in `scandalous.interfaces.stage` | `plugins/stages/<stage>/` | `plugins/stages/clean/standard.py` |
| Scan to CAD model | `scandalous.interfaces.modeller.Modeller` | `plugins/modellers/` | `plugins/modellers/surfaces.py` |
| An export format | `scandalous.interfaces.exporter.Exporter` | `plugins/exporters/` | `plugins/exporters/stl.py` |
| An AI model | `scandalous.interfaces.provider.Provider` | `plugins/providers/` | `plugins/providers/anthropic.py` |

The interface's docstrings are the contract. `docs/extension-points.md` shows how to write, package and choose an
implementation; `docs/driver-guide.md` is the guide for a scanner driver, with the emitter safety contract first.

## Development
`make` runs what CI runs (`.github/workflows/check.yml`): lockfile check, ruff, compile, and the offline tests. It needs
[uv](https://docs.astral.sh/uv/) and keeps its own `.venv-check`. No scanner is needed. Rules for changes: `CLAUDE.md`.
Contributing: `CONTRIBUTING.md`.

When the window stops answering for more than 0.15 s, the app notes when, for how long and where its thread was
in `ui_stalls.log` in the data folder (`~/scandalous/data`): names and line numbers only, nothing of a scan.
`SCANDALOUS_STALL_LOG=0` turns it off.

Every scan file keeps the description its model was built from, so a change to the scan-to-CAD code can be checked
against real scans with no call to the AI model: `make cad-regress` replays every scan in the scans folder, prints
how well each model matches its scan, and fails when one is worse than the saved baseline (`make cad-baseline`
saves a new one).

## Scanner drivers
A scanner is a driver plugin: a folder in `plugins/drivers/`, loaded at start with nothing to install. The core
(`scandalous/`, `app/`) never imports a driver; what the app needs from a scanner goes through the `ScannerDriver`
interface. With no scanner attached the app runs on the fake driver (`plugins/drivers/fake.py`): saved scans open and
recordings replay.

The only driver so far is for the EinScan HX (`plugins/drivers/einscan_hx/`). Everything about that scanner is in
its folder, and its README covers device setup, the scanner's buttons, calibration and its own tools.

A driver for another scanner is a folder of the same shape beside it. `docs/driver-guide.md` is the driver author's
guide, with the emitter safety contract first.

## Tools
`tools/install.sh` is the installer. `tools/cad_regress.py` (`make cad-regress`) replays saved scans to their CAD
models, and `tools/make_sample_scan.py` writes the sample scan again. A driver's own tools are in its folder. Raw
captures stay outside the repo (the recordings folder, `scandalous.paths.CAPTURE`).

## What is not supported

- **Other scanners.** One driver is included (see [Scanner drivers](#scanner-drivers)). Another scanner needs a
  driver plugin (`docs/driver-guide.md`).
- **Other operating systems.** Linux only.
- **Live scanning without the hardware.** You can open saved scans and replay recordings with no scanner, but a live
  capture needs a scanner.
- **AI without a key.** The AI features are off with no API key (see above); they are not required for scanning,
  meshing or CAD.

## Who wrote this

The code, the tests and the documents here were written by AI models, Claude (Anthropic) for nearly all of it,
working as coding agents. A person directed the work, decided what it should do, reviewed and merged each change,
and ran every check that needs a scanner. Nothing was verified on hardware by a model.

Contributions written with a model's help are welcome on the same terms: say so in the commit, with an
`Assisted-by:` or `Co-Authored-By:` line naming the model (`CONTRIBUTING.md`).

## Licence

Copyright (C) 2026 The Scandalous contributors.

Scandalous is free software under the GNU General Public License, version 3 or (at your option) any later version
(`LICENSE`). In short: you may use, change and share it; if you distribute it, or anything built on it (a changed
copy, or a driver, mode or other extension shipped with or for it), you must give the recipients the source under
the same licence and keep the copyright and licence notices, so the work stays credited. It comes with no warranty.
