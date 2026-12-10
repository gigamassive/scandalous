# Writing a scanner driver

A scanner driver is an implementation of the `driver` extension point, in `plugins/drivers/`.
The interface is `scandalous.interfaces.driver.ScannerDriver`, and the safety contract below is **part of the interface** — it is not
left to each driver. The built-in is the fake driver (`plugins/drivers/fake.py`), which plays synthetic frames and serves
tests and anyone without hardware. The EinScan HX driver is the first real one: the folder
`plugins/drivers/einscan_hx/`.

Read `docs/extension-points.md` for the general mechanism (declare, register, select). This page is the driver's
part: the safety contract, and the interface method by method.

## The safety contract (read this first)

These are not suggestions. A driver that breaks them can reboot the scanner, brick its FPGA, or leave a laser or
the projector on. The app and the tests check them.

1. **Emitters stay locked until unlocked on purpose.** Lasers, the projector and the LEDs must not turn on until
   `control.unlock_emitters(yes=True)` has been called. Every command that would turn an emitter on raises
   `scandalous.interfaces.driver.EmitterLocked` before that.
2. **Every path that starts emitters ends in safe idle, including on errors.** `start()` first turns everything
   off (`control.safe_idle()`); `stop()` turns everything off again; `close()` runs `stop()` in a `finally`. So the
   emitters are off when the driver is closed, whatever happened in between.
3. **Declare the commands you must never send.** `forbidden_commands()` returns the set of commands the transport
   must refuse. On the HX that is exactly `scandalous_plugins.drivers.einscan_hx.hid.FORBIDDEN` — the HID opcodes for reboot, FPGA reset,
   firmware update and user-area write. A driver that tried to send one gets an error, not a reboot.

The app unlocks the emitters for exactly the modes that mark `emits` in `modes()`. A mode that turns an emitter on
always starts from everything off, because `start()` and `set_up_for_mode()` both safe-idle first.

## The interface

A driver instance is the open device: build it with `get_driver()` (or the point's factory), use it as a context
manager, and close it when done. `probe()` is the only call made before opening.

### Identify and probe

- `probe()` (classmethod) — is a scanner of this driver's kind plugged in? `True`/`False`. **Must not raise and
  must not open the device**: it decides whether a capture can start at all.
- `info()` — device information as a dict of strings (firmware, serial, status). Read-only: sends no command that
  changes anything.

### Open and close

- `__enter__` / `__exit__` — context manager. Contract: the emitters are safe idle when `__exit__` returns, even if
  the body raised.
- `close()` — close the device. Idempotent. Contract: the emitters are safe idle when this returns, even if the
  capture was running or the device is already gone.

### Modes and capture

- `modes()` — the capture modes this driver offers: a dict of name → preset (name, steps, trigger_mode, `emits`,
  ready, note). `emits` marks the modes that turn on a laser, the projector or the LEDs.
- `supported_modes()` — the ids of the scan modes (`plugins/modes/`) this driver can set the device up for (a set of mode
  ids). A mode is scanner-independent; the driver says which of them it can run.
- `set_up_for_mode(mode)` — set the device up for the scan mode `mode`. Applies the mode's own steps to the
  emitter control. The mode never names an HID property — it only says which light it needs, and the driver
  translates that into the device's own commands. Contract: the emitters are safe idle before the steps are
  applied.
- `emitter_on(mode)` / `emitter_off(mode)` — turn the mode's emitter on / off. A mode with no emitter (a preview)
  is untouched. Safe to call from the UI thread.
- `leds_off(mode)` / `leds_on(mode)` — turn off / back on the unit's own lights that are not the mode's emitter
  (on the HX, the white LEDs that strobe with the cameras), for a pause. Default: nothing.
- `start(mode)` — start a capture in the given mode. Contract: the emitters are safe idle before the mode's steps
  are applied.
- `stop()` — stop the capture. Contract: the emitters are safe idle when this returns, even if the capture was
  already stopped or the device is gone.
- `frames(timeout=1.0)` — the frame stream: yield `(seq, ts, kind, images)` while the capture runs. `seq` is the
  device's frame sequence number, `ts` its timestamp in seconds, `kind` a `frames.FrameKind` (MONO or COLOR) and
  `images` the decoded arrays (a mono frame is the stereo pair (slot A, slot B), a colour frame its raw Bayer
  image). Timeouts are skipped, not yielded.

### Emitters

- `control` (property) — the device's emitter control: the object the mode presets and the app talk to for the
  lasers, the projector and the LEDs.
- `forbidden_commands()` — the commands this driver must never send, as a set of ints (see the safety contract).

### Buttons

- `heartbeat()` — the raw heartbeat reply (bytes): the device's status report the buttons are read from.

### Calibration

- `calib` (property) — the path of this driver's calibration folder.
- `fans()` — the emitter's fan models, keyed as the calibration loads them.
- `reconstructor(**kwargs)` — a per-frame reconstructor for this driver's mono frames: (slot A, slot B) →
  `(points Nx3 mm in the driver's reference frame, info)`. Built from the driver's calibration.
- `speckle_reconstructor(**kwargs)` — the same for structured-light (speckle) frames.

### Recordings

- `frame_bytes` (property) — the size in bytes of one raw frame: a recording is a stream of chunks of exactly this
  size, and replaying one reads them back in this order.

### Optional capabilities (the app disables the feature when a driver returns None)

These are the only scanner-specific surface the app touches beyond the capture loop — it never imports the
driver's own modules directly. A driver that does not offer a capability returns `None`:

- `frame_source()` — the live frame source the capture loop reads from (an object with `.start()` / `.read(t)`).
  `None` when there is no live camera — the app then cannot run a live capture and says so.
- `apply_mode(ctl, preset)` — apply a mode's steps to the emitter control. Default: nothing.
- `has_laser(preset)` / `set_laser(ctl, preset, on)` — does the mode switch a laser on, and turn it on/off.
- `set_projector(ctl, preset, on)` — turn the mode's projector on/off.
- `button_poller(ctl, on_press)` — a poller that reads the scanner's buttons and calls `on_press(name)` once per
  press. `None` when there are no buttons.
- `color_camera()` / `color_points(...)` / `vertex_colors(...)` — the colour camera and per-point colour. `None`
  when there is no colour camera.

## Registering a driver

The driver is a plugin on the `driver` point: a folder `plugins/drivers/mydriver/` (or the same path under
`~/.config/scandalous/plugins/`) whose `__init__.py` names the class:

```python
from .driver import MyDriver

PLUGIN = MyDriver
```

Nothing is installed; the app finds the folder at start. A driver shipped as a pip package can instead name its
class in the entry-point group `scandalous.driver`. When exactly one scanner driver is installed and none is chosen in the settings,
`get_driver()` picks it automatically — the folder being there is enough. Otherwise the choice is a setting in
`~/.config/scandalous/extensions.json`:

```json
{
  "driver": "mydriver"
}
```

A broken plugin (raises on import or construction) is reported by name and skipped; the app falls back to the
built-in fake driver.

## What a driver must not do

- Send a forbidden command (reboot, FPGA reset, firmware update, user-area write).
- Turn an emitter on before `unlock_emitters(yes=True)`.
- Leave an emitter on when `close()` returns.
- Import the app's modules. The driver is a leaf: it talks to the device and answers the interface; the app talks
  to it.
