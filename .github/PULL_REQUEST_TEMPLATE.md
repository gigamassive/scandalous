## What changes and why

## How it was checked
- [ ] `make` passes (lockfile, ruff, compile, every test)
- [ ] New behaviour has a test that fails without it
- [ ] A change to `scandalous/cad/describe/` or `scandalous/cad/describe_ai.py`: the `make cad-regress` table is below (or: no scans of my own)

## Hardware
What only a scanner can prove, as a check still to be made on one. Nothing here is reported as verified unless the
scanner's owner ran it.

## Safety (scanner drivers)
- [ ] Every path that turns an emitter on ends in safe idle, on errors too
- [ ] No command that reboots, resets or reflashes the device, or writes its user area

By opening this pull request you agree that your contribution is under GPL-3.0-or-later.
