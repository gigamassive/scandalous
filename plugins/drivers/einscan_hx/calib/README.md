# Calibration

A scanner's calibration belongs to one unit: the cameras' lenses and positions, and where its laser planes lie. The
files here are one EinScan HX's, kept as an example and so that the tests and offline replays have real numbers to
run on. They are in the driver's own format. Scanning with another unit on these numbers gives wrong geometry.

## Files

- `cameras.json`: the left and right mono cameras and the colour camera. Per camera 33 numbers: `[0]` fx, `[1]` fy,
  `[4]` cx, `[5]` cy, `[8]` skew, `[10..14]` distortion k1 k2 p1 p2 k3 (OpenCV order), `[20..22]` T in mm,
  `[23..31]` R row-major (calibration board to camera), `[32]` the fit's error.
- `laser/factory_planes.json`: the factory laser planes. Per fan (`"-1"`, `"1"`) seven planes as unit normal and
  offset (n.x + d = 0), in the left camera's frame, mm.
- `laser/planes_refit.json`: planes refitted to scan recordings (`laser_refit_planes.py`); where present, a plane
  here replaces the factory one.
- `laser/fans.json`: the driver's own fan models of the laser, kept as a cross-check.
- `orientation.json`: which half of the packed frame is the left camera, and how each is flipped.

## Your own unit

The vendor's software writes a unit's calibration on Windows as `LeftCCF.txt`, `RightCCF.txt`, `TexCCF.txt`,
`plane_equation_left.txt` and `plane_equation_right.txt`. Copy those five files over and run

    .venv/bin/python plugins/drivers/einscan_hx/tools/import_calibration.py FOLDER

It writes `cameras.json` and `laser/factory_planes.json` to your config folder (`hx/calib` inside it), and the driver
uses that folder from then on in place of this one. The vendor's files are only read, and none of them belongs in
this repository.
