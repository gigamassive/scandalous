# Contributing to Scandalous

Thanks for contributing. This is a 3D scanning app for Linux: it scans an object, cleans the
point cloud, and turns it into a CAD model (STEP / STL / a cadquery script). The pipeline is in `README.md`, and the
extension points — scanner driver, scan mode, model provider, mesher, modeller, exporter — are in
`docs/extension-points.md` (how to add one) and `docs/driver-guide.md` (the driver's safety contract).

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/gigamassive/scandalous.git
cd scandalous
tools/install.sh        # syncs the environment and writes the desktop entry
```

`tools/install.sh` also checks the udev rule and the `plugdev` group (it prints the commands to run if either is
missing; it never runs sudo). Without a scanner, everything still works: the app runs with the built-in fake driver
and can open saved scans and replay captures.

## The check

`make` is the whole check. It verifies the lockfile is in sync, lints (ruff), compiles, and runs every test. CI runs
`make` on every pull request and its result is the verdict.

```sh
make            # lock-check + lint + compile + test
make test       # tests only
```

Tests are **offline and use fakes** — no scanner, no network, no API key. A test that needs a real device or a real
scan is skipped when the file is absent.

## How to add a change

1. **Read the code you are touching first**, including its colocated test file.
2. **New behaviour gets a test that fails without it.** Write the test, watch it fail, then make it pass.
3. **Follow the existing patterns.** If a similar thing already exists, extend or fix it — do not create a parallel
   implementation.
4. **Do not add a heavy dependency** without asking first. The mesher deliberately runs on numpy, scipy and pyqtgraph.

## What you do not need

- **A scanner.** The fake driver (`plugins/drivers/fake.py`) is the built-in default. Anything only a real HX can prove
  goes in your PR description as a check for the maintainer — never as "verified".
- **An API key.** The AI features are optional. The app runs with no key; with a key it sends only pictures rendered
  from the scan (its shape, and its colours when it has them), the candidates' sizes and the user's hint — no paths,
  no names, no key (see `scandalous/cad/describe_ai.py`).

## Safety rules (do not break these)

- **Never send HID opcodes EE, EF, F3 or F6** (reboot, FPGA reset, firmware update, user-area write).
  `scandalous_plugins.drivers.einscan_hx.hid.FORBIDDEN` must stay exactly that set, and emitter commands stay locked behind
  `unlock_emitters(yes=True)`.
- **Every path that starts emitters ends in `safe_idle()`**, including on errors.
- **Static analysis only.** Never execute the vendor's Windows binaries; do not commit vendor DLLs or decompiled
  vendor code.
- **Secrets stay out.** Credentials found in vendor files stay redacted.

## Work done with an AI model
Most of this project was written by AI models, and such work is welcome. Say so: end the commit message with a line
naming the model, for example `Assisted-by: Claude` or `Co-Authored-By: Claude <noreply@anthropic.com>`. You are
answerable for what you send: read it, run `make`, and report nothing as checked on a scanner unless a person ran it
on one.

## Pull requests

Base PRs on `main`. The maintainer reviews and merges. Put any hardware-only check in the PR description.
