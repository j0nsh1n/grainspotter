# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Readings of one picture: noise level, clipping, whiteness, local noise map (`--noise-map`), noise
  against brightness with gain and read noise for linear data (`--noise-curve`).
- Stray pixels: single wrong pixels counted, listed and ringed (`--stray-map`), with a reference also
  counted on the difference. No picture is changed.
- Repeating patterns: stripes and waves with period, direction and strength, and the block grid that
  JPEG leaves. Each stripe says whether it may belong to the scene.
- A second noise reading from patch eigenvalues, with a check on the noise level when the two disagree.
- Comparison with a clean reference (`--reference`): shift, gain, offset, added noise, detail kept per
  scale, noise that is not in the reference, and a map of where the pictures differ (`--map`).
- 16-bit colour PNG files.
- A version and a use (steer training, or only judge) on every reading, SHA-256 of every input, and
  `analyze_pairs` for many pictures in memory.
- `docs/math-walkthrough.html`, the maths of every reading step by step.
