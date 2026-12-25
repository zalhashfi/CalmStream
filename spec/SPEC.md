# calmstream

`calmstream` is the CalmStream CLI: it relays 48 kHz stereo audio over a LAN
between two devices and, on the receiver side, runs every sample through a
speaker-protection DSP chain before it reaches the output device. Every stream
is protected by default: a lookahead true-peak limiter is always the last
stage, so no input can exceed the configured ceiling.

This spec covers the deterministic harness (M1 milestone, no audio hardware
needed): the `dsp` and `guard` subcommands that run the protection chain over a
PCM file and report what it did. The `send`/`recv` subcommands (capture, Opus,
UDP transport) are tracked in `.planning/ROADMAP.md` and land in the M1
transport spike.

## Inputs

- `calmstream dsp <in.wav> <out.wav>` — a 16-bit PCM WAV, mono or stereo,
  48 kHz. The chain runs at the file's own sample rate and writes a 16-bit PCM
  WAV with the same rate and channel count.
- `calmstream guard <in.wav> <out.wav>` — same, but injects the hostile
  conditions the chain must survive: a DC offset (`+0.25`) is added to the
  input and every 16000th sample (every third 10 ms frame at 48 kHz) is
  replaced by `NaN`, `+Inf`, `-Inf` in rotation. The output must still be
  finite, DC-free, and under the ceiling.
- `--ceiling <dBTP>` (default `-1.0`, range `-6.0..0.0`) — limiter ceiling.
- `--volume <pct>` (default `100`, range `0..150`) — manual volume, applied
  before the limiter.
- `--json` — print one JSON object to stdout instead of the text report.
- `calmstream --version` — print `calmstream <version>`.

## Outputs

- `dsp` / `guard` exit `0` and print a single line:
  `ok peak=<dBFS> truepeak=<dBTP> gr=<dB> nan=<count> dc=<dBFS> thermal=<bool>`
  where `peak` is the highest absolute output sample, `truepeak` the
  8x oversampled peak of the output (ITU-R BS.1770-4 Annex 2 style), `gr` the
  maximum limiter gain reduction, `nan` the number of non-finite input samples
  sanitised, `dc` the mean signed output level over the whole stream (DC
  residue), and `thermal` whether the thermal sustain guard latched. Levels are
  rounded to two decimals and floored at `-64.00` for digital silence and
  near-silence.
- With `--json`: `{"peak_dbfs":...,"truepeak_dbtp":...,"gain_reduction_db":...,"nan_sanitized":...,"dc_dbfs":...,"thermal_guard_active":...}`.
- Guarantee: for every input, `truepeak <= ceiling + 0.001` dBTP.
- AGC target: -18 LUFS momentary (400 ms, ITU-R BS.1770-4 K-weighting), gate
  -50 LUFS, gain clamped -20..+12 dB, fast downward-only attack.
- Thermal guard: latches when the post-AGC level stays above -12 dBFS for a
  full 200 ms window (or the AGC is attenuating by more than 12 dB), ducks by
  -18 dB, and recovers after a full window without overload.

## Errors

- Bad usage, unknown flag, missing/unreadable input, non-PCM or unsupported
  WAV, `--ceiling` outside `-6.0..0.0`, `--volume` outside `0..150`, or a
  non-finite flag value: print `calmstream: <reason>` to stderr and exit `2`.
- Never panic on malformed WAV input; exit `2` with a reason instead.

## Out of scope

- `send` / `recv` (audio capture, Opus, UDP) — M1 transport spike.
- The `egui` UI — M2.
- Encryption / pairing — M3.

## Open questions

- [x] none open: the M1 transport (Opus/UDP) is out of scope here by design;
  every question this spec can answer is answered.
