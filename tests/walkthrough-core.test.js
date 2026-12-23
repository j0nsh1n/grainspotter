// Checks the numeric core the walkthrough page runs. Each tolerance is set
// from the theory the page teaches, not from what the code happens to return.
// Run: node --test tests/walkthrough-core.test.js
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const NA = require('../docs/walkthrough/core.js');

const W = 256, H = 256;

function within(actual, expected, relTol, label) {
  const err = Math.abs(actual - expected) / Math.abs(expected);
  assert.ok(err <= relTol,
    `${label}: got ${actual.toFixed(4)}, want ${expected} within ${relTol * 100}% (off by ${(err * 100).toFixed(2)}%)`);
}

test('normal samples have mean 0 and variance 1', () => {
  const r = NA.rng(11), n = 200000, a = new Float64Array(n);
  for (let i = 0; i < n; i++) a[i] = r.normal();
  // Standard error of the mean is 1/sqrt(n) = 0.0022, of the variance sqrt(2/n) = 0.0032.
  assert.ok(Math.abs(NA.mean(a)) < 0.01);
  within(NA.std(a) ** 2, 1, 0.015, 'variance');
});

test('Poisson samples have mean and variance equal to lambda', () => {
  for (const lam of [3, 50]) {
    const r = NA.rng(5), n = 100000, a = new Float64Array(n);
    for (let i = 0; i < n; i++) a[i] = r.poisson(lam);
    within(NA.mean(a), lam, 0.02, `mean at lambda ${lam}`);
    within(NA.std(a) ** 2, lam, 0.03, `variance at lambda ${lam}`);
  }
});

test('median of |Z| over 0.6745 recovers sigma on pure Gaussian samples', () => {
  const r = NA.rng(3), n = 65536, a = new Float64Array(n);
  for (let i = 0; i < n; i++) a[i] = 7 * r.normal();
  // Spread of the estimate is 1.17*sigma/sqrt(n) = 0.46%; allow five spreads.
  within(NA.sigmaMad(a), 7, 0.023, 'sigma');
});

test('HH is zero on a plane and on axis-aligned edges', () => {
  const plane = new Float32Array(W * H), edge = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      plane[y * W + x] = 10 + 0.5 * x + 0.25 * y;
      edge[y * W + x] = x < 101 ? 40 : 200;
    }
  for (const img of [plane, edge]) {
    const hh = NA.haar(img, W, H).hh;
    assert.ok(hh.every((v) => Math.abs(v) < 1e-3));
  }
});

test('HH keeps the noise variance and the median rule reads it back', () => {
  const noisy = NA.addGaussian(NA.scene('ramp', W, H), 10, NA.rng(21));
  const hh = NA.haar(noisy, W, H).hh;
  // 16384 coefficients: sample std spread 0.55%, median-rule spread 0.91%.
  within(NA.std(hh), 10, 0.025, 'std of HH');
  within(NA.sigmaMad(hh), 10, 0.04, 'median rule');
});

test('Immerkaer mask estimate matches sigma on a smooth image', () => {
  const noisy = NA.addGaussian(NA.scene('ramp', W, H), 6, NA.rng(8));
  within(NA.sigmaImmerkaer(noisy, W, H), 6, 0.03, 'Immerkaer');
});

test('Jacobi eigenvalues match a matrix solved by hand', () => {
  // Block [[3,4],[4,9]] has eigenvalues 11 and 1; the 2 stands alone.
  const eig = NA.eigSym([2, 0, 0, 0, 3, 4, 0, 4, 9], 3);
  assert.ok(Math.abs(eig[0] - 11) < 1e-9 && Math.abs(eig[1] - 2) < 1e-9 && Math.abs(eig[2] - 1) < 1e-9);
});

test('pure noise has all patch eigenvalues near sigma squared', () => {
  const noisy = NA.addGaussian(NA.scene('flat', W, H), 5, NA.rng(4));
  const pc = NA.patchCovariance(noisy, W, H, 5, 1);
  const eig = NA.eigSym(pc.cov, pc.d);
  assert.ok(eig[0] / 25 < 1.12 && eig[24] / 25 > 0.88, `eigenvalue range ${eig[24]}..${eig[0]}`);
  within(NA.sigmaPca(eig).sigma, 5, 0.03, 'PCA sigma');
});

test('on a regular fine pattern the median rule reads high and PCA does not', () => {
  const noisy = NA.addGaussian(NA.scene('weave', W, H), 10, NA.rng(9));
  const mad = NA.sigmaMad(NA.haar(noisy, W, H).hh);
  const pc = NA.patchCovariance(noisy, W, H, 5, 1);
  const pca = NA.sigmaPca(NA.eigSym(pc.cov, pc.d)).sigma;
  assert.ok(mad > 13, `median rule should be fooled, got ${mad}`);
  within(pca, 10, 0.06, 'PCA sigma');
});

test('variance against brightness recovers gain and read noise', () => {
  const a = 0.5, b = 16;
  const noisy = NA.addPoissonGaussian(NA.scene('ramp', W, H), a, b, NA.rng(13));
  const fit = NA.fitNoiseModel(NA.noiseLevelFunction(noisy, W, H, 16));
  // Each bin holds about 1150 coefficients, so its variance is known to
  // 2*1.17/sqrt(1150) = 6.9%. Carried through the weighted fit that gives a
  // spread of 4% on the slope and 1.7 on the intercept; allow four spreads.
  within(fit.a, a, 0.17, 'slope a');
  assert.ok(Math.abs(fit.b - b) < 7, `intercept b: got ${fit.b}, want ${b} within 7`);
});

test('the stabilizing transform flattens the noise to 1', () => {
  const a = 0.5, b = 16;
  const noisy = NA.addPoissonGaussian(NA.scene('ramp', W, H), a, b, NA.rng(13));
  const z = NA.stabilize(noisy, a, b);
  within(NA.sigmaMad(NA.haar(z, W, H).hh), 1, 0.04, 'stabilized sigma');
});

test('pixel minus its 3x3 median has spread 0.9715 sigma in flat noise', () => {
  const noisy = NA.addGaussian(NA.scene('flat', W, H), 6, NA.rng(41));
  const res = NA.medianResidual(noisy, W, H), inner = [];
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) inner.push(res[y * W + x]);
  // 64516 values; neighbouring residuals overlap, so allow 1.5% not 0.3%.
  within(NA.std(inner), 6 * Math.sqrt(1 + 0.1661 - 2 / 9), 0.015, 'residual spread');
});

test('a slanted edge is not mistaken for impulses', () => {
  const img = new Float32Array(W * H);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) img[y * W + x] = y - 0.6 * H > 0.35 * x ? 170 : 90;
  const noisy = NA.addGaussian(img, 3, NA.rng(43));
  // Every edge pixel keeps four similar neighbours. One with exactly four is
  // flagged only when it stands more than the limit away from the nearest of
  // its five like pixels: about 0.2 flags along the edge, plus 0.28 from the
  // flat pixels.
  assert.ok(NA.detectImpulses(noisy, W, H, 3, 5, false).count <= 2);
});

test('impulses are found and a flat noisy image raises almost no flags', () => {
  const base = NA.addGaussian(NA.scene('flat', W, H), 4, NA.rng(2));
  // At threshold 5 the false-flag chance is 2*Q((0.9715*5 + 0.1525)/1.0896) =
  // 4.3e-6 per pixel, so 65k flat pixels give 0.28 flags on average.
  const clean = NA.detectImpulses(base, W, H, 4, 5, false);
  assert.ok(clean.count <= 4, `false flags on clean image: ${clean.count}`);
  const hit = NA.addImpulse(base, 0.01, NA.rng(6));
  const found = NA.detectImpulses(hit.img, W, H, 4, 5, false);
  let planted = 0, caught = 0;
  for (let y = 1; y < H - 1; y++)
    for (let x = 1; x < W - 1; x++) {
      const i = y * W + x;
      if (hit.mask[i]) { planted++; if (found.flags[i]) caught++; }
    }
  assert.ok(caught / planted > 0.97, `recall ${caught}/${planted}`);
  assert.ok(found.count - caught <= 6, `false flags: ${found.count - caught}`);
});

test('FFT of a single spike is flat and total power obeys Parseval', () => {
  const re = new Float64Array(16), im = new Float64Array(16);
  re[3] = 1;
  NA.fft(re, im);
  for (let k = 0; k < 16; k++) assert.ok(Math.abs(re[k] * re[k] + im[k] * im[k] - 1) < 1e-12);
  const noisy = NA.addGaussian(NA.scene('flat', 64, 64), 3, NA.rng(1));
  const m = NA.mean(noisy);
  let energy = 0;
  for (let i = 0; i < noisy.length; i++) energy += (noisy[i] - m) ** 2;
  const ps = NA.powerSpectrum(noisy, 64, 64, false);
  let total = 0;
  for (let i = 0; i < ps.power.length; i++) total += ps.power[i];
  within(total / (64 * 64), energy, 1e-9, 'Parseval');
});

test('white noise fills every bin with M*N*sigma^2 and raises no peaks', () => {
  const sigma = 5;
  const noisy = NA.addGaussian(NA.scene('flat', W, H), sigma, NA.rng(17));
  const flat = NA.powerSpectrum(noisy, W, H, false);
  within(NA.mean(flat.power), W * H * sigma * sigma, 0.02, 'mean bin power');
  const ps = NA.powerSpectrum(noisy, W, H, true);
  const floor = NA.ringFloor(ps.power, W, H);
  within(floor[60], sigma * sigma * ps.sumW2, 0.25, 'ring floor against sigma^2 * sum of w^2');
  const t = NA.peakThreshold(W * H / 2, 0.01);
  assert.equal(NA.detectPeaks(ps.power, W, H, floor, t, 4).length, 0);
});

test('a stripe pattern ten times weaker than the noise is found at its bin', () => {
  const sigma = 10, amp = 1, u0 = 40, v0 = 24;
  let img = NA.addSinusoid(NA.scene('flat', W, H), W, H, amp, u0, v0, 0.7);
  img = NA.addGaussian(img, sigma, NA.rng(31));
  const ps = NA.powerSpectrum(img, W, H, true);
  const floor = NA.ringFloor(ps.power, W, H);
  const peaks = NA.detectPeaks(ps.power, W, H, floor, NA.peakThreshold(W * H / 2, 0.01), 4);
  assert.equal(peaks.length, 1);
  assert.deepEqual([peaks[0].u, peaks[0].v], [u0, v0]);
  // Predicted ratio with a Hann window: A^2*M*N / (9*sigma^2) = 72.8.
  // One noisy bin moves the ratio by about sqrt(2/ratio) = 17%, and the ring
  // floor adds scatter of its own; allow 60%.
  within(peaks[0].ratio, amp * amp * W * H / (9 * sigma * sigma), 0.6, 'peak ratio');
});

test('one long straight edge fakes a grid unless strong jumps are left out', () => {
  const base = NA.addGaussian(NA.scene('shapes', 264, 264), 2, NA.rng(12));
  const img = NA.crop(base, 264, 264, 0, 0, W, H);
  assert.ok(NA.blockiness(img, W, H, Infinity).across.score > 0.15);
  assert.ok(NA.blockiness(img, W, H).across.score < 0.08);
});

test('blockiness is flat on an uncompressed image and spikes at the border after JPEG', () => {
  const base = NA.addGaussian(NA.scene('shapes', 264, 264), 2, NA.rng(12));
  const raw = NA.blockiness(NA.crop(base, 264, 264, 0, 0, W, H), W, H);
  assert.ok(raw.across.score < 0.08 && raw.down.score < 0.08, `raw scores ${raw.across.score}, ${raw.down.score}`);
  const jpg = NA.jpegLike(base, 264, 264, 20);
  const aligned = NA.blockiness(NA.crop(jpg, 264, 264, 0, 0, W, H), W, H);
  assert.equal(aligned.across.phase, 7);
  assert.equal(aligned.down.phase, 7);
  assert.ok(aligned.across.score > 0.3, `score ${aligned.across.score}`);
  // Cropping 3 columns and 5 rows moves the borders to positions 7-3 = 4 and 7-5 = 2.
  const shifted = NA.blockiness(NA.crop(jpg, 264, 264, 3, 5, W, H), W, H);
  assert.equal(shifted.across.phase, 4);
  assert.equal(shifted.down.phase, 2);
});

test('JPEG at quality 100 changes pixels only by rounding', () => {
  const base = NA.scene('shapes', 64, 64);
  const out = NA.jpegLike(base, 64, 64, 100);
  let worst = 0;
  for (let i = 0; i < base.length; i++) worst = Math.max(worst, Math.abs(out[i] - base[i]));
  assert.ok(worst <= 2.5, `largest change ${worst}`);
});

test('local map reads sigma with the predicted window-to-window spread', () => {
  const noisy = NA.addGaussian(NA.scene('flat', W, H), 8, NA.rng(19));
  const m = NA.localSigmaMap(noisy, W, H, 32);
  assert.equal(m.perWindow, 256);
  within(NA.mean(m.map), 8, 0.03, 'map mean');
  // Predicted relative spread 1.17/sqrt(256) = 7.3%. 64 windows pin the
  // spread itself to about 9%, so accept 5.5% to 9.5%.
  const rel = NA.std(m.map) / NA.mean(m.map);
  assert.ok(rel > 0.055 && rel < 0.095, `relative spread ${rel}`);
});

test('whiteness ratio is 1 for white noise, 2/7 after a 3x3 binomial blur, 0 after an aligned 2x copy', () => {
  const noise = NA.addGaussian(NA.scene('flat', W, H), 10, NA.rng(23));
  within(NA.whiteness(noise, W, H).ratio, 1, 0.08, 'white');
  within(NA.whiteness(NA.blur3(noise, W, H), W, H).ratio, 2 / 7, 0.08, 'blurred');
  const small = NA.addGaussian(NA.scene('flat', 128, 128), 10, NA.rng(23));
  const up = NA.upscale2x(small, 128, 128, false);
  assert.equal(NA.whiteness(up.img, up.w, up.h).s1, 0);
});
