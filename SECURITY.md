# Security

## Reporting a vulnerability

If you find a security issue in Scandalous, please report it privately rather than as a public issue.

- Use GitHub's private reporting: on the repository's **Security** tab, choose **Report a vulnerability**.
- Include: the affected version, a description of the issue, and, if you have one, steps to reproduce or a minimal
  example.

Please give the maintainer a reasonable window to respond and fix the issue before you publish the details.

## Scope

Scandalous talks to a scanner over USB (HID and V4L2 video) and, optionally, to a model provider over the network.
Things that matter most:

- **HID command safety.** The app must never send the forbidden opcodes (reboot, FPGA reset, firmware update,
  user-area write — `scandalous_plugins.drivers.einscan_hx.hid.FORBIDDEN`). If you find a path that can send one, or that can unlock the emitters
  without `unlock_emitters(yes=True)`, that is a security issue.
- **The API key.** The key is read from `~/.config/scandalous/anthropic_key` (mode 600) or the `ANTHROPIC_API_KEY`
  environment variable. It must never be logged, printed, or sent anywhere except the model provider.
- **Scan files.** `.scandalous` files are zips of numpy arrays and JSON. A malformed file should be refused in words,
  never crash the app or execute anything.

## Out of scope

- Issues in the vendor's own firmware or Windows software.
- Issues that require physical access to the scanner.
