# The EinScan HX driver

The driver for the original EinScan HX (type E3; USB 3267:5752): HID control on `/dev/hidrawN`, UVC camera on
`/dev/videoN`. Everything about this scanner is in this folder: the HID and camera code, an example calibration
(`calib/`), the udev rule (`udev/`), and the hardware and calibration tools (`tools/`).
`docs/driver-guide.md` describes the interface it implements.

Emitters are locked unless unlocked explicitly, every capture ends in safe idle, and reboot, FPGA reset, firmware
update and user-area write (HID opcodes EE EF F3 F6) are never sent.

## Device setup (one time, needs sudo)

`tools/install.sh` prints these commands when the rule is missing or out of date:

```sh
sudo cp plugins/drivers/einscan_hx/udev/70-einscan-hx.rules /etc/udev/rules.d/
sudo udevadm control --reload
sudo udevadm trigger
```

Your user must be in the `plugdev` group:

```sh
sudo usermod -aG plugdev $USER   # then log out and back in
```

## Scanner buttons

The scanner has five buttons. In handheld mode:

| Button | Action |
|--------|--------|
| Trigger (single tap) | Pause / resume scanning. Live handheld scans start paused, so the first tap starts the scan. |
| Trigger (double-tap) | Reset the 3-D view. |
| Trigger (long hold) | Stop: the scan is cleaned, meshed and saved to the scans folder. |
| Left | Brightness level down. |
| Right | Brightness level up. |
| Up | Zoom in. |
| Down | Zoom out. |

Buttons are reported in byte 6 of the heartbeat reply (HID opcode F8) as a bitmask decoded by `buttons.py`. The
firmware latches each press for about 0.25 to 0.5 s, so polling at 20 Hz misses none.

## Calibration

The calibration in `calib/` is one unit's, kept as an example in the driver's own format: the stereo and colour
cameras (`calib/cameras.json`) and the laser planes (2 fans of 7). `tools/import_calibration.py` makes your own
unit's from the calibration files that came with it (`calib/README.md`). The factory laser planes are tilted a little
against the stereo geometry, so `tools/laser_refit_planes.py RECORDING.raw ...` refits them to your unit's own scans,
which pairs laser lines better.

## Tools

All in `tools/` here. Both work offline, on files.

- `import_calibration.py FOLDER`: your own unit's calibration (offline).
- `laser_refit_planes.py RECORDING.raw ...`: the laser planes refitted to your unit's own scans (offline).

