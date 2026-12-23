/* Numeric core for the math walkthrough page.
   Images are grayscale Float32Array rows of length w*h, in gray levels 0..255.
   The same file loads as a browser script (global NA) and as a Node module,
   so tests/walkthrough-core.test.js checks the exact code the page runs. */
(function (root, factory) {
  const NA = factory();
  if (typeof module === 'object' && module.exports) module.exports = NA;
  else root.NA = NA;
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // Phi^-1(0.75): the median of |Z| for Z ~ N(0,1).
  const MAD_K = 0.6744897501960817;

  /* ---------- random numbers ---------- */

  function rng(seed) {
    let s = (seed >>> 0) || 1;
    let spare = null;
    function uniform() {
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function normal() {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u = 0;
      while (u === 0) u = uniform();
      const r = Math.sqrt(-2 * Math.log(u));
      const th = 2 * Math.PI * uniform();
      spare = r * Math.sin(th);
      return r * Math.cos(th);
    }
    function poisson(lam) {
      if (lam <= 0) return 0;
      if (lam < 30) {
        const limit = Math.exp(-lam);
        let k = 0, p = 1;
        do { k++; p *= uniform(); } while (p > limit);
        return k - 1;
      }
      // Above 30 counts a rounded Gaussian with the same mean and variance
      // is within a fraction of a percent, which is enough for the demos.
      return Math.max(0, Math.round(lam + Math.sqrt(lam) * normal()));
    }
    return { uniform, normal, poisson };
  }

  /* ---------- clean scenes ---------- */

  function scene(name, w, h, seed) {
    const img = new Float32Array(w * h);
    if (name === 'flat') {
      img.fill(128);
    } else if (name === 'ramp') {
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) img[y * w + x] = 16 + 224 * x / (w - 1);
    } else if (name === 'shapes') {
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const u = x / w, v = y / h;
          let val = 90 + 50 * v;
          const bx = u - 0.75, by = v - 0.78;
          val += 60 * Math.exp(-(bx * bx + by * by) / (2 * 0.08 * 0.08));
          if (v - 0.6 > 0.35 * u) val = 170;
          const dx = u - 0.3, dy = v - 0.33;
          if (dx * dx + dy * dy < 0.18 * 0.18) val = 205;
          if (u >= 0.55 && u < 0.9 && v >= 0.15 && v < 0.45) val = 45;
          img[y * w + x] = val;
        }
      }
    } else if (name === 'weave') {
      const T = 2 * Math.PI;
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++)
          img[y * w + x] = 128
            + 22 * Math.cos(T * (x / 4 + y / 5))
            + 16 * Math.cos(T * (x / 3.2 - y / 6.4))
            + 12 * Math.cos(T * (y / 3.6));
    } else if (name === 'grain') {
      const r = rng(seed || 7);
      const raw = new Float32Array(w * h);
      for (let i = 0; i < raw.length; i++) raw[i] = r.normal();
      const soft = blur3(raw, w, h);
      const s = std(soft);
      for (let i = 0; i < img.length; i++) img[i] = 128 + 14 * soft[i] / s;
    } else {
      throw new Error('unknown scene: ' + name);
    }
    return img;
  }

  /* ---------- degradations ---------- */

  function addGaussian(img, sigma, r) {
    const out = new Float32Array(img.length);
    for (let i = 0; i < img.length; i++) out[i] = img[i] + sigma * r.normal();
    return out;
  }

  // y = a * Poisson(x / a) + N(0, b): mean x, variance a*x + b.
  function addPoissonGaussian(img, a, b, r) {
    const out = new Float32Array(img.length);
    const sb = Math.sqrt(Math.max(b, 0));
    for (let i = 0; i < img.length; i++) {
      const x = Math.max(img[i], 0);
      const shot = a > 0 ? a * r.poisson(x / a) : x;
      out[i] = shot + sb * r.normal();
    }
    return out;
  }

  // Each pixel is replaced with probability p, half by `hi` and half by `lo`.
  // mask: 0 untouched, 1 salt, 2 pepper.
  function addImpulse(img, p, r, lo, hi) {
    lo = lo === undefined ? 0 : lo;
    hi = hi === undefined ? 255 : hi;
    const out = Float32Array.from(img);
    const mask = new Uint8Array(img.length);
    for (let i = 0; i < img.length; i++) {
      if (r.uniform() < p) {
        const salt = r.uniform() < 0.5;
        out[i] = salt ? hi : lo;
        mask[i] = salt ? 1 : 2;
      }
    }
    return { img: out, mask };
  }

  // Adds amp * cos(2*pi*(u0*x/w + v0*y/h) + phase): u0, v0 are whole cycles
  // across the image, so the pattern lands on one exact frequency bin.
  function addSinusoid(img, w, h, amp, u0, v0, phase) {
    const out = new Float32Array(img.length);
    const T = 2 * Math.PI;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        out[y * w + x] = img[y * w + x]
          + amp * Math.cos(T * (u0 * x / w + v0 * y / h) + (phase || 0));
    return out;
  }

  function toneCurve(img, gamma) {
    const out = new Float32Array(img.length);
    for (let i = 0; i < img.length; i++)
      out[i] = 255 * Math.pow(Math.min(Math.max(img[i], 0), 255) / 255, 1 / gamma);
    return out;
  }

  // Variance-stabilizing transform for variance a*x + b: f(y) = (2/a)*sqrt(a*y + b).
  function stabilize(img, a, b) {
    const out = new Float32Array(img.length);
    for (let i = 0; i < img.length; i++)
      out[i] = (2 / a) * Math.sqrt(Math.max(a * img[i] + b, 0));
    return out;
  }

  function clip(img, lo, hi) {
    const out = new Float32Array(img.length);
    for (let i = 0; i < img.length; i++) out[i] = Math.min(Math.max(img[i], lo), hi);
    return out;
  }

  // 3x3 binomial blur, kernel [1 2 1] x [1 2 1] / 16, edges clamped.
  function blur3(img, w, h) {
    const tmp = new Float32Array(img.length), out = new Float32Array(img.length);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const l = img[y * w + Math.max(x - 1, 0)], c = img[y * w + x];
        const r = img[y * w + Math.min(x + 1, w - 1)];
        tmp[y * w + x] = (l + 2 * c + r) / 4;
      }
    }
    for (let y = 0; y < h; y++) {
      const ya = Math.max(y - 1, 0), yb = Math.min(y + 1, h - 1);
      for (let x = 0; x < w; x++)
        out[y * w + x] = (tmp[ya * w + x] + 2 * tmp[y * w + x] + tmp[yb * w + x]) / 4;
    }
    return out;
  }

  function upscale2x(img, w, h, bilinear) {
    const W = 2 * w, H = 2 * h, out = new Float32Array(W * H);
    for (let Y = 0; Y < H; Y++) {
      for (let X = 0; X < W; X++) {
        if (!bilinear) {
          out[Y * W + X] = img[(Y >> 1) * w + (X >> 1)];
        } else {
          const sx = Math.min(Math.max((X + 0.5) / 2 - 0.5, 0), w - 1);
          const sy = Math.min(Math.max((Y + 0.5) / 2 - 0.5, 0), h - 1);
          const x0 = Math.floor(sx), y0 = Math.floor(sy);
          const x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1);
          const fx = sx - x0, fy = sy - y0;
          out[Y * W + X] =
            (1 - fy) * ((1 - fx) * img[y0 * w + x0] + fx * img[y0 * w + x1]) +
            fy * ((1 - fx) * img[y1 * w + x0] + fx * img[y1 * w + x1]);
        }
      }
    }
    return { img: out, w: W, h: H };
  }

  function crop(img, w, h, x0, y0, cw, ch) {
    const out = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) out[y * cw + x] = img[(y + y0) * w + (x + x0)];
    return out;
  }

  const JPEG_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
  ];

  // Quantization table for a JPEG quality setting (the libjpeg scaling rule).
  function jpegTable(quality) {
    const q = Math.min(Math.max(Math.round(quality), 1), 100);
    const scale = q < 50 ? 5000 / q : 200 - 2 * q;
    return JPEG_LUMA.map(function (base) {
      return Math.min(Math.max(Math.floor((base * scale + 50) / 100), 1), 255);
    });
  }

  const DCT = (function () {
    const c = new Float64Array(64);
    for (let u = 0; u < 8; u++)
      for (let x = 0; x < 8; x++)
        c[u * 8 + x] = Math.sqrt((u === 0 ? 1 : 2) / 8) * Math.cos((2 * x + 1) * u * Math.PI / 16);
    return c;
  })();

  // What a JPEG encoder and decoder do to brightness: 8x8 DCT, round each
  // coefficient to a multiple of its table step, inverse DCT, round to 0..255.
  // w and h must be multiples of 8; blocks start at (0, 0).
  function jpegLike(img, w, h, quality) {
    const table = jpegTable(quality);
    const out = new Float32Array(img.length);
    const f = new Float64Array(64), t = new Float64Array(64), F = new Float64Array(64);
    for (let by = 0; by < h; by += 8) {
      for (let bx = 0; bx < w; bx += 8) {
        for (let y = 0; y < 8; y++)
          for (let x = 0; x < 8; x++) f[y * 8 + x] = img[(by + y) * w + bx + x] - 128;
        for (let y = 0; y < 8; y++)
          for (let u = 0; u < 8; u++) {
            let s = 0;
            for (let x = 0; x < 8; x++) s += f[y * 8 + x] * DCT[u * 8 + x];
            t[y * 8 + u] = s;
          }
        for (let v = 0; v < 8; v++)
          for (let u = 0; u < 8; u++) {
            let s = 0;
            for (let y = 0; y < 8; y++) s += t[y * 8 + u] * DCT[v * 8 + y];
            F[v * 8 + u] = Math.round(s / table[v * 8 + u]) * table[v * 8 + u];
          }
        for (let y = 0; y < 8; y++)
          for (let u = 0; u < 8; u++) {
            let s = 0;
            for (let v = 0; v < 8; v++) s += F[v * 8 + u] * DCT[v * 8 + y];
            t[y * 8 + u] = s;
          }
        for (let y = 0; y < 8; y++)
          for (let x = 0; x < 8; x++) {
            let s = 0;
            for (let u = 0; u < 8; u++) s += t[y * 8 + u] * DCT[u * 8 + x];
            out[(by + y) * w + bx + x] = Math.min(Math.max(Math.round(s + 128), 0), 255);
          }
      }
    }
    return out;
  }

  /* ---------- basic statistics ---------- */

  function mean(a) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i];
    return s / a.length;
  }

  function std(a) {
    const m = mean(a);
    let s = 0;
    for (let i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m);
    return Math.sqrt(s / a.length);
  }

  function median(a) {
    const s = Float64Array.from(a).sort();
    const n = s.length;
    if (n === 0) return NaN;
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }

  function medianAbs(a) {
    const s = new Float64Array(a.length);
    for (let i = 0; i < a.length; i++) s[i] = Math.abs(a[i]);
    return median(s);
  }

  function histogram(a, lo, hi, bins) {
    const counts = new Float64Array(bins);
    const scale = bins / (hi - lo);
    for (let i = 0; i < a.length; i++) {
      const k = Math.floor((a[i] - lo) * scale);
      if (k >= 0 && k < bins) counts[k]++;
    }
    return counts;
  }

  /* ---------- method 1: finest diagonal detail and the median rule ---------- */

  // One level of the orthonormal Haar transform on non-overlapping 2x2 blocks
  // [a b; c d]: ll = (a+b+c+d)/2, hh = (a-b-c+d)/2.
  function haar(img, w, h) {
    const w2 = w >> 1, h2 = h >> 1;
    const ll = new Float32Array(w2 * h2), hh = new Float32Array(w2 * h2);
    for (let y = 0; y < h2; y++) {
      for (let x = 0; x < w2; x++) {
        const i = 2 * y * w + 2 * x;
        const a = img[i], b = img[i + 1], c = img[i + w], d = img[i + w + 1];
        ll[y * w2 + x] = (a + b + c + d) / 2;
        hh[y * w2 + x] = (a - b - c + d) / 2;
      }
    }
    return { ll, hh, w: w2, h: h2 };
  }

  function sigmaMad(detail) {
    return medianAbs(detail) / MAD_K;
  }

  // Immerkaer 1996: the mask is [1 -2 1] x [1 -2 1], whose squared entries
  // sum to 36, and E|Z| = s*sqrt(2/pi) for Z ~ N(0, s^2).
  function sigmaImmerkaer(img, w, h) {
    let s = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        s += Math.abs(
          img[i - w - 1] - 2 * img[i - w] + img[i - w + 1]
          - 2 * img[i - 1] + 4 * img[i] - 2 * img[i + 1]
          + img[i + w - 1] - 2 * img[i + w] + img[i + w + 1]);
      }
    }
    return Math.sqrt(Math.PI / 2) * s / (6 * (w - 2) * (h - 2));
  }

  /* ---------- method 2: patch covariance and its eigenvalues ---------- */

  function patchCovariance(img, w, h, k, stride) {
    const d = k * k, step = stride || 1;
    const sum = new Float64Array(d), outer = new Float64Array(d * d);
    const v = new Float64Array(d);
    let n = 0;
    for (let y = 0; y + k <= h; y += step) {
      for (let x = 0; x + k <= w; x += step) {
        for (let j = 0; j < k; j++)
          for (let i = 0; i < k; i++) v[j * k + i] = img[(y + j) * w + x + i];
        for (let p = 0; p < d; p++) {
          sum[p] += v[p];
          const vp = v[p];
          for (let q = p; q < d; q++) outer[p * d + q] += vp * v[q];
        }
        n++;
      }
    }
    const cov = new Float64Array(d * d);
    for (let p = 0; p < d; p++)
      for (let q = p; q < d; q++) {
        const c = outer[p * d + q] / n - (sum[p] / n) * (sum[q] / n);
        cov[p * d + q] = c;
        cov[q * d + p] = c;
      }
    return { cov, d, n };
  }

  // Eigenvalues of a symmetric d x d matrix by cyclic Jacobi rotations,
  // returned largest first.
  function eigSym(matrix, d) {
    const A = Float64Array.from(matrix);
    let total = 0;
    for (let i = 0; i < A.length; i++) total += A[i] * A[i];
    for (let sweep = 0; sweep < 80; sweep++) {
      let off = 0;
      for (let p = 0; p < d; p++)
        for (let q = p + 1; q < d; q++) off += A[p * d + q] * A[p * d + q];
      if (off <= 1e-22 * total) break;
      for (let p = 0; p < d - 1; p++) {
        for (let q = p + 1; q < d; q++) {
          const apq = A[p * d + q];
          if (apq === 0) continue;
          const theta = (A[q * d + q] - A[p * d + p]) / (2 * apq);
          const t = theta === 0 ? 1
            : Math.sign(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
          const c = 1 / Math.sqrt(t * t + 1), s = t * c;
          for (let k = 0; k < d; k++) {
            const akp = A[k * d + p], akq = A[k * d + q];
            A[k * d + p] = c * akp - s * akq;
            A[k * d + q] = s * akp + c * akq;
          }
          for (let k = 0; k < d; k++) {
            const apk = A[p * d + k], aqk = A[q * d + k];
            A[p * d + k] = c * apk - s * aqk;
            A[q * d + k] = s * apk + c * aqk;
          }
        }
      }
    }
    const eig = new Float64Array(d);
    for (let i = 0; i < d; i++) eig[i] = A[i * d + i];
    return eig.sort().reverse();
  }

  // Chen, Zhu and Heng 2015: drop the largest eigenvalues one at a time until
  // the mean of what is left is also its median. That mean estimates sigma^2.
  // `eigs` must be sorted largest first.
  function sigmaPca(eigs) {
    const d = eigs.length;
    for (let i = 0; i < d; i++) {
      let s = 0;
      for (let j = i; j < d; j++) s += eigs[j];
      const tau = s / (d - i);
      let above = 0, below = 0;
      for (let j = i; j < d; j++) {
        if (eigs[j] > tau) above++;
        else if (eigs[j] < tau) below++;
      }
      if (above === below) return { sigma: Math.sqrt(Math.max(tau, 0)), kept: d - i };
    }
    return { sigma: Math.sqrt(Math.max(eigs[d - 1], 0)), kept: 1 };
  }

  /* ---------- method 3: noise against brightness ---------- */

  // Pairs each 2x2 block's mean with its HH coefficient, sorts the pairs into
  // equal-width brightness bins, and applies the median rule inside each bin.
  function noiseLevelFunction(img, w, h, bins, lo, hi) {
    const t = haar(img, w, h);
    lo = lo === undefined ? 0 : lo;
    hi = hi === undefined ? 255 : hi;
    const groups = [];
    for (let k = 0; k < bins; k++) groups.push([]);
    const sums = new Float64Array(bins);
    for (let i = 0; i < t.hh.length; i++) {
      const m = t.ll[i] / 2;
      const k = Math.floor((m - lo) / (hi - lo) * bins);
      if (k < 0 || k >= bins) continue;
      groups[k].push(Math.abs(t.hh[i]));
      sums[k] += m;
    }
    const out = [];
    for (let k = 0; k < bins; k++) {
      const n = groups[k].length;
      if (n < 60) continue;
      const sigma = median(groups[k]) / MAD_K;
      out.push({ mean: sums[k] / n, sigma, variance: sigma * sigma, n });
    }
    return out;
  }

  // Least-squares line y = a*x + b with weights.
  function fitLine(xs, ys, ws) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < xs.length; i++) {
      const wgt = ws ? ws[i] : 1;
      sw += wgt; sx += wgt * xs[i]; sy += wgt * ys[i];
      sxx += wgt * xs[i] * xs[i]; sxy += wgt * xs[i] * ys[i];
    }
    const det = sw * sxx - sx * sx;
    const a = (sw * sxy - sx * sy) / det;
    return { a, b: (sy - a * sx) / sw };
  }

  // Fits variance = a*mean + b to noise-level-function points. Each point's
  // variance estimate has spread proportional to variance/sqrt(n), so the
  // weight is n / variance^2.
  function fitNoiseModel(points) {
    const xs = [], ys = [], ws = [];
    for (const p of points) {
      xs.push(p.mean); ys.push(p.variance);
      ws.push(p.n / Math.max(p.variance * p.variance, 1e-9));
    }
    return fitLine(xs, ys, ws);
  }

  /* ---------- method 4: impulses ---------- */

  function neighbours(img, w, i, out) {
    out[0] = img[i - w - 1]; out[1] = img[i - w]; out[2] = img[i - w + 1];
    out[3] = img[i - 1]; out[4] = img[i + 1];
    out[5] = img[i + w - 1]; out[6] = img[i + w]; out[7] = img[i + w + 1];
  }

  // Pixel minus the median of the 3x3 window around it, itself included, so
  // five of nine values decide the median. A pixel on a slanted edge has four
  // similar neighbours; with itself that is a majority and it is not flagged.
  // Border pixels stay 0.
  function medianResidual(img, w, h) {
    const out = new Float32Array(w * h), nb = new Float64Array(9);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        neighbours(img, w, i, nb);
        nb[8] = img[i];
        nb.sort();
        out[i] = img[i] - nb[4];
      }
    }
    return out;
  }

  // Garnett et al. 2005: sum of the four smallest absolute differences
  // between a pixel and its eight neighbours.
  function road(img, w, h) {
    const out = new Float32Array(w * h), nb = new Float64Array(8);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        neighbours(img, w, i, nb);
        for (let k = 0; k < 8; k++) nb[k] = Math.abs(nb[k] - img[i]);
        nb.sort();
        out[i] = nb[0] + nb[1] + nb[2] + nb[3];
      }
    }
    return out;
  }

  // In a flat area with Gaussian noise the residual has variance
  // sigma^2 * (1 + 0.1661 - 2/9): the pixel, plus the median of nine unit
  // normals (0.1661), minus twice their covariance (1/9 each way).
  const RESIDUAL_SPREAD = Math.sqrt(1 + 0.1661 - 2 / 9);

  function detectImpulses(img, w, h, sigma, k, extremesOnly) {
    const res = medianResidual(img, w, h);
    const limit = k * RESIDUAL_SPREAD * Math.max(sigma, 0.5);
    const flags = new Uint8Array(w * h);
    let count = 0;
    for (let i = 0; i < res.length; i++) {
      if (Math.abs(res[i]) <= limit) continue;
      if (extremesOnly && img[i] > 0.5 && img[i] < 254.5) continue;
      flags[i] = res[i] > 0 ? 1 : 2;
      count++;
    }
    return { flags, count, residual: res, limit };
  }

  /* ---------- method 5: the Fourier transform ---------- */

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, half = len >> 1;
      const wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < half; k++) {
          const a = i + k, b = a + half;
          const vr = re[b] * cr - im[b] * ci, vi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - vr; im[b] = im[a] - vi;
          re[a] += vr; im[a] += vi;
          const next = cr * wr - ci * wi;
          ci = cr * wi + ci * wr;
          cr = next;
        }
      }
    }
  }

  // Squared magnitude of the 2-D transform, power[v*w + u]. The mean is
  // removed first. With `hann` each pixel is multiplied by a raised-cosine
  // window so the image fades to zero at its borders. w and h are powers of 2.
  function powerSpectrum(img, w, h, hann) {
    const m = mean(img);
    const re = new Float64Array(w * h), im = new Float64Array(w * h);
    const wx = new Float64Array(w).fill(1), wy = new Float64Array(h).fill(1);
    if (hann) {
      for (let x = 0; x < w; x++) wx[x] = 0.5 * (1 - Math.cos(2 * Math.PI * x / w));
      for (let y = 0; y < h; y++) wy[y] = 0.5 * (1 - Math.cos(2 * Math.PI * y / h));
    }
    let sumW = 0, sumW2 = 0;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const win = wx[x] * wy[y];
        re[y * w + x] = (img[y * w + x] - m) * win;
        sumW += win; sumW2 += win * win;
      }
    const rr = new Float64Array(w), ri = new Float64Array(w);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) { rr[x] = re[y * w + x]; ri[x] = im[y * w + x]; }
      fft(rr, ri);
      for (let x = 0; x < w; x++) { re[y * w + x] = rr[x]; im[y * w + x] = ri[x]; }
    }
    const cr = new Float64Array(h), ci = new Float64Array(h);
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) { cr[y] = re[y * w + x]; ci[y] = im[y * w + x]; }
      fft(cr, ci);
      for (let y = 0; y < h; y++) { re[y * w + x] = cr[y]; im[y * w + x] = ci[y]; }
    }
    const power = new Float64Array(w * h);
    for (let i = 0; i < power.length; i++) power[i] = re[i] * re[i] + im[i] * im[i];
    return { power, sumW, sumW2 };
  }

  function ringIndex(u, v, w, h) {
    const us = u < w / 2 ? u : u - w, vs = v < h / 2 ? v : v - h;
    return Math.round(Math.sqrt(us * us + vs * vs));
  }

  // Expected noise-and-scene power at each distance from the centre: the
  // median over the ring, divided by ln 2 because an exponential variable's
  // median is ln 2 times its mean.
  function ringFloor(power, w, h) {
    const maxR = Math.round(Math.sqrt(w * w / 4 + h * h / 4));
    const rings = [];
    for (let r = 0; r <= maxR; r++) rings.push([]);
    for (let v = 0; v < h; v++)
      for (let u = 0; u < w; u++) rings[ringIndex(u, v, w, h)].push(power[v * w + u]);
    const floor = new Float64Array(maxR + 1);
    for (let r = 0; r <= maxR; r++)
      floor[r] = rings[r].length ? median(rings[r]) / Math.LN2 : 0;
    return floor;
  }

  // Bins that exceed `threshold` times the ring floor and beat their eight
  // neighbours. Only one of each mirror pair is reported.
  function detectPeaks(power, w, h, floor, threshold, minRadius) {
    const peaks = [];
    for (let v = 0; v < h; v++) {
      for (let u = 0; u < w; u++) {
        const us = u < w / 2 ? u : u - w, vs = v < h / 2 ? v : v - h;
        if (us === -w / 2 || vs === -h / 2) continue;
        if (!(vs > 0 || (vs === 0 && us > 0))) continue;
        const r = ringIndex(u, v, w, h);
        if (r < (minRadius || 2) || floor[r] <= 0) continue;
        const p = power[v * w + u], ratio = p / floor[r];
        if (ratio <= threshold) continue;
        let top = true;
        for (let dv = -1; dv <= 1 && top; dv++)
          for (let du = -1; du <= 1; du++) {
            if (!du && !dv) continue;
            const q = power[((v + dv + h) % h) * w + ((u + du + w) % w)];
            if (q > p) { top = false; break; }
          }
        if (top) peaks.push({ u: us, v: vs, ratio, radius: r });
      }
    }
    return peaks.sort(function (a, b) { return b.ratio - a.ratio; });
  }

  // Bar for calling a bin a peak: with `bins` independent noise bins, each
  // exceeding t times its mean with probability exp(-t), the expected number
  // of false peaks is bins * exp(-t).
  function peakThreshold(bins, falseAlarms) {
    return Math.log(bins / falseAlarms);
  }

  /* ---------- method 6: the 8-pixel grid ---------- */

  // Mean absolute difference between neighbouring pixels, grouped by the
  // position of the left (or upper) pixel modulo 8. Blocks that start at
  // column 0 put their borders at position 7. Jumps above `edgeCap` gray
  // levels are left out: a block step is small, and one long straight edge
  // would otherwise load a single position and pass for a grid.
  function blockiness(img, w, h, edgeCap) {
    const cap = edgeCap === undefined ? 30 : edgeCap;
    const across = new Float64Array(8), down = new Float64Array(8);
    const nAcross = new Float64Array(8), nDown = new Float64Array(8);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w - 1; x++) {
        const d = Math.abs(img[y * w + x + 1] - img[y * w + x]);
        if (d > cap) continue;
        across[x % 8] += d;
        nAcross[x % 8]++;
      }
    for (let y = 0; y < h - 1; y++)
      for (let x = 0; x < w; x++) {
        const d = Math.abs(img[(y + 1) * w + x] - img[y * w + x]);
        if (d > cap) continue;
        down[y % 8] += d;
        nDown[y % 8]++;
      }
    for (let k = 0; k < 8; k++) {
      across[k] = nAcross[k] ? across[k] / nAcross[k] : 0;
      down[k] = nDown[k] ? down[k] / nDown[k] : 0;
    }
    function summarize(profile) {
      let phase = 0;
      for (let k = 1; k < 8; k++) if (profile[k] > profile[phase]) phase = k;
      const rest = [];
      for (let k = 0; k < 8; k++) if (k !== phase) rest.push(profile[k]);
      const base = median(rest);
      return { profile, phase, score: base > 0 ? profile[phase] / base - 1 : 0 };
    }
    return { across: summarize(across), down: summarize(down) };
  }

  /* ---------- method 7: local maps and the whiteness check ---------- */

  // The median rule inside each win x win window. win must be even.
  function localSigmaMap(img, w, h, win) {
    const mw = Math.floor(w / win), mh = Math.floor(h / win);
    const map = new Float32Array(mw * mh);
    const half = win >> 1, vals = new Float64Array(half * half);
    for (let my = 0; my < mh; my++) {
      for (let mx = 0; mx < mw; mx++) {
        let n = 0;
        for (let y = 0; y < half; y++)
          for (let x = 0; x < half; x++) {
            const i = (my * win + 2 * y) * w + mx * win + 2 * x;
            vals[n++] = Math.abs((img[i] - img[i + 1] - img[i + w] + img[i + w + 1]) / 2);
          }
        map[my * mw + mx] = median(vals) / MAD_K;
      }
    }
    return { map, w: mw, h: mh, perWindow: half * half };
  }

  // White noise gives the same reading at both scales, so the ratio is 1.
  function whiteness(img, w, h) {
    const t1 = haar(img, w, h);
    const t2 = haar(t1.ll, t1.w, t1.h);
    const s1 = sigmaMad(t1.hh), s2 = sigmaMad(t2.hh);
    return { s1, s2, ratio: s2 > 0 ? s1 / s2 : NaN };
  }

  return {
    MAD_K, RESIDUAL_SPREAD, rng, scene,
    addGaussian, addPoissonGaussian, addImpulse, addSinusoid,
    toneCurve, stabilize, clip, blur3, upscale2x, crop, jpegTable, jpegLike,
    mean, std, median, medianAbs, histogram,
    haar, sigmaMad, sigmaImmerkaer,
    patchCovariance, eigSym, sigmaPca,
    noiseLevelFunction, fitLine, fitNoiseModel,
    medianResidual, road, detectImpulses,
    fft, powerSpectrum, ringFloor, detectPeaks, peakThreshold,
    blockiness, localSigmaMap, whiteness,
  };
});
