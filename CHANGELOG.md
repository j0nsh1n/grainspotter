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
  JPEG leaves, also behind another repetition. Each stripe says whether it is even over the picture.
- JPEG grid by the DCT comb: the block grid also finds a JPEG's tiles from the rounding of the coefficients, with the crop in both directions, and says whether the borders, the comb or both found it. The comb judges the column and the row each by itself, leaves out pictures of a few repeated tiles, and is the only way past a repeat of 16, 24 or 32 pixels in the scene. A grid it finds where the borders show no excess has no strength (none, with the reason), not 0. `block_grid` is now version 4.
- A second noise reading from patch eigenvalues, with a check on the noise level when the two disagree.
- Comparison with a clean reference (`--reference`): shift, gain, offset, added noise, detail kept per
  scale, noise that is not in the reference, and a map of where the pictures differ (`--map`).
- 16-bit colour PNG files.
- A version and a use (steer training, or only judge) on every reading, SHA-256 of every input, and
  `analyze_pairs` for many pictures in memory.
- `docs/math-walkthrough.html`, the maths of every reading step by step.
- Warnings where a reading cannot see: the share of the picture where a wrong pixel would not show, strong
  peaks turned away as the streak of an edge, small marks that fool the second noise reading.

### Fixed
- Very smooth pictures with single wrong pixels were lined up tens of pixels off. A shift is now taken only
  when the two pictures agree there.
- Scenes that repeat every 16, 24 or 32 pixels were called a JPEG grid.
- The report could not be written for some linear pictures (gain of zero).
