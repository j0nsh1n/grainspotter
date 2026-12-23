/* The interactive figures. Each one builds its own controls inside a
   <figure class="demo" data-demo="name">, generates a synthetic image with a
   known answer, runs the method from core.js on it, and shows both. */
(function () {
  'use strict';
  const P = window.Plot, NA = window.NA, N = 256;
  const fmt = P.fmt, updates = [];

  function frame(root) {
    const f = {
      controls: P.h('div', { class: 'controls' }), panels: P.h('div', { class: 'panels' }),
      readout: P.h('dl', { class: 'readout' }), verdict: P.h('p', { class: 'verdict' }),
    };
    root.append(f.controls, f.panels, f.readout, f.verdict);
    return f;
  }

  // Runs `update` now, on every control change, and on a theme switch.
  function live(f, update) {
    f.controls.addEventListener('input', update);
    updates.push(update);
    update();
  }

  function reseed(f, update) {
    const state = { seed: 1 };
    P.button(f.controls, 'New noise').addEventListener('click', function () { state.seed += 1; update(); });
    return state;
  }

  function pct(ratio) {
    const v = (ratio - 1) * 100;
    return (v >= 0 ? '+' : '\u2212') + Math.abs(v).toFixed(Math.abs(v) < 10 ? 1 : 0) + '%';
  }

  function off(ratio) {
    const v = Math.abs(ratio - 1) * 100;
    return v.toFixed(v < 10 ? 1 : 0) + '% too ' + (ratio >= 1 ? 'high' : 'low');
  }

  // Two buttons that set the controls to a state where the method works and
  // to one where it is fooled, so both are one click away.
  function cases(f, good, bad) {
    function apply(pairs) {
      for (const pair of pairs) {
        if (pair[0].type === 'checkbox') pair[0].checked = pair[1]; else pair[0].value = pair[1];
        pair[0].dispatchEvent(new Event('input', { bubbles: true }));
      }
    }
    P.button(f.controls, 'Show a good case').addEventListener('click', function () { apply(good); });
    P.button(f.controls, 'Show a bad case').addEventListener('click', function () { apply(bad); });
  }

  function rms(a) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * a[i];
    return Math.sqrt(s / a.length);
  }

  function ring(svg, x, y, r, cls) {
    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('cx', x); c.setAttribute('cy', y); c.setAttribute('r', r);
    c.setAttribute('class', 'ring' + (cls ? ' ' + cls : ''));
    svg.append(c);
  }

  function box(svg, x, y, w, h) {
    const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    r.setAttribute('x', x); r.setAttribute('y', y); r.setAttribute('width', w); r.setAttribute('height', h);
    r.setAttribute('class', 'box');
    svg.append(r);
  }

  const demos = {};

  /* ---- 1. what each kind of noise looks like ---- */
  demos.zoo = function (root) {
    const n = 128, base = NA.scene('shapes', n, n);
    const items = [
      ['Clean', 'The scene with nothing added.', base],
      ['Gaussian, \u03c3 = 12', 'The same spread everywhere, bright or dark.', NA.addGaussian(base, 12, NA.rng(1))],
      ['Photon noise, gain 2', 'Grainier where the scene is brighter.', NA.addPoissonGaussian(base, 2, 0, NA.rng(2))],
      ['Impulses, 3% of pixels', 'Most pixels untouched, a few completely wrong.', NA.addImpulse(base, 0.03, NA.rng(3)).img],
      ['Periodic, amplitude 8', 'One regular stripe laid over everything.', NA.addSinusoid(base, n, n, 8, 16, 8, 0)],
      ['Blocking, JPEG quality 8', 'Flat 8 by 8 tiles with steps at their borders.', NA.jpegLike(base, n, n, 8)],
    ];
    const tiles = P.h('div', { class: 'tiles' });
    root.append(tiles);
    for (const it of items) {
      const st = P.stack(n, n, 2);
      P.paint(st.canvas, it[2], n, n, 0, 255, 2);
      const p = P.panel(st.root, '');
      p.cap.innerHTML = '<b>' + it[0] + '.</b> ' + it[1];
      tiles.append(p.root);
    }
  };

  /* ---- 2. the median rule on the finest diagonal detail ---- */
  demos.mad = function (root) {
    const f = frame(root);
    const scene = P.select(f.controls, 'Scene', [['ramp', 'Smooth ramp'], ['shapes', 'Shapes with edges'],
      ['weave', 'Regular fine weave'], ['grain', 'Random fine grain']]);
    const sig = P.range(f.controls, 'Noise \u03c3', 0, 30, 0.5, 10, 1);
    const a = P.stack(N, N, 1), b = P.stack(N / 2, N / 2, 2), c = P.h('div');
    const pb = P.panel(b.root, ''), pc = P.panel(c, '', 'chart'), kb = P.h('div');
    pb.root.append(kb);
    f.panels.append(P.panel(a.root, 'Noisy image').root, pb.root, pc.root);
    const state = reseed(f, update);
    function update() {
      const s = +sig.value;
      const noisy = NA.addGaussian(NA.scene(scene.value, N, N, 7), s, NA.rng(state.seed));
      const t = NA.haar(noisy, N, N), abs = Float32Array.from(t.hh, Math.abs);
      const est = NA.sigmaMad(t.hh), plain = rms(t.hh), imm = NA.sigmaImmerkaer(noisy, N, N);
      P.paint(a.canvas, noisy, N, N, 0, 255, 1);
      const top = Math.max(3 * est, 1);
      P.paint(b.canvas, abs, t.w, t.h, 0, top, 2, true);
      pb.cap.textContent = '|HH|: one value per 2 by 2 block. Values above ' + fmt(top) + ' take the strongest colour.';
      kb.textContent = '';
      kb.append(P.rampKey(0, top, 'gray levels'));
      const hi = Math.max(4 * est, 2), bins = 40, bw = hi / bins;
      const counts = NA.histogram(abs, 0, hi, bins), bars = [], curve = [];
      let inside = 0, ymax = 1;
      for (let k = 0; k < bins; k++) inside += counts[k];
      const beyond = abs.length - inside;
      counts[bins - 1] += beyond;
      for (let k = 0; k < bins; k++) {
        bars.push({ x0: k * bw, x1: (k + 1) * bw, y: counts[k], title: fmt(k * bw) + ' to ' + fmt((k + 1) * bw) + ': ' + counts[k] + ' blocks' });
        ymax = Math.max(ymax, counts[k]);
      }
      const e = Math.max(est, 1e-6), peak = abs.length * bw * 2 / (e * Math.sqrt(2 * Math.PI));
      for (let i = 0; i <= 80; i++) {
        const x = hi * i / 80;
        curve.push([x, peak * Math.exp(-x * x / (2 * e * e))]);
      }
      P.chart(c, {
        w: 528, title: 'Histogram of the absolute HH values',
        x: { min: 0, max: hi, label: '|HH| in gray levels' },
        y: { min: 0, max: Math.max(ymax, peak) * 1.08, label: 'Blocks per bin' },
        marks: [{ type: 'bars', data: bars, cls: 's1' }, { type: 'line', data: curve, cls: 's2' },
          { type: 'vrule', x: est * NA.MAD_K, cls: 'ink', label: 'median' }],
        legend: [{ cls: 's1', label: 'measured' }, { cls: 's2', label: 'pure Gaussian noise at the estimate' }],
      });
      pc.cap.textContent = 'Half of the blocks lie left of the median line. The last bar also holds the ' + beyond + ' of ' + abs.length + ' blocks that lie beyond the right edge.';
      P.readout(f.readout, [['True \u03c3', fmt(s)], ['Median rule', fmt(est)],
        ['Plain root mean square of HH', fmt(plain)], ['Immerk\u00e6r mask', fmt(imm)]]);
      if (s === 0) {
        P.verdict(f.verdict, 'none', 'No noise was added, so whatever the estimators report is scene detail. The median rule reads ' + fmt(est) + '.');
      } else if (Math.abs(est / s - 1) <= 0.05) {
        P.verdict(f.verdict, 'good', '<b>Good.</b> The median rule is within 5% of the truth (' + pct(est / s) + ').' +
          (plain / s > 1.2 ? ' The plain root mean square reads ' + off(plain / s) + ', because a few edge blocks dominate a sum of squares.' : ''));
      } else {
        const why = { weave: 'a regular fine pattern puts energy into every block', grain: 'random fine detail looks like noise to any filter',
          shapes: 'at low noise the edges and corners are no longer a small minority', ramp: 'chance; press New noise' }[scene.value];
        P.verdict(f.verdict, 'bad', '<b>Reads ' + off(est / s) + '.</b> Scene detail is reaching HH: ' + why + '.');
      }
    }
    cases(f, [[scene, 'ramp'], [sig, 10]], [[scene, 'weave'], [sig, 10]]);
    live(f, update);
  };

  /* ---- 3. eigenvalues of the patch covariance ---- */
  demos.pca = function (root) {
    const f = frame(root);
    const scene = P.select(f.controls, 'Scene', [['weave', 'Regular fine weave'], ['shapes', 'Shapes with edges'], ['grain', 'Random fine grain']]);
    const sig = P.range(f.controls, 'Noise \u03c3', 0, 30, 0.5, 10, 1);
    const a = P.stack(N, N, 1), c = P.h('div');
    const pc = P.panel(c, 'Clean-scene values below the axis are drawn on the bottom edge.', 'chart');
    f.panels.append(P.panel(a.root, 'Noisy image').root, pc.root);
    const state = reseed(f, update), cache = {};
    function update() {
      const s = +sig.value, name = scene.value;
      const clean = NA.scene(name, N, N, 7);
      const noisy = NA.addGaussian(clean, s, NA.rng(state.seed));
      if (!cache[name]) cache[name] = NA.eigSym(NA.patchCovariance(clean, N, N, 5, 1).cov, 25);
      const eC = cache[name], eN = NA.eigSym(NA.patchCovariance(noisy, N, N, 5, 1).cov, 25);
      const est = NA.sigmaPca(eN), least = Math.sqrt(Math.max(eN[24], 0)), mad = NA.sigmaMad(NA.haar(noisy, N, N).hh);
      P.paint(a.canvas, noisy, N, N, 0, 255, 1);
      const ymin = Math.max(s * s / 10, 0.1), ymax = Math.max(eN[0], eC[0], 1) * 2;
      const dC = [], dN = [], rows = [];
      for (let i = 0; i < 25; i++) {
        dC.push({ x: i + 1, y: Math.max(eC[i], ymin), title: 'clean, rank ' + (i + 1) + ': ' + fmt(Math.max(eC[i], 0)) });
        dN.push({ x: i + 1, y: Math.max(eN[i], ymin), title: 'noisy, rank ' + (i + 1) + ': ' + fmt(eN[i]) });
        rows.push([i + 1, fmt(Math.max(eC[i], 0)), fmt(eN[i])]);
      }
      const marks = [{ type: 'dots', data: dC, cls: 's1' }, { type: 'dots', data: dN, cls: 's2' }];
      if (s > 0) marks.unshift({ type: 'hrule', y: s * s, cls: 'ink', dash: true, label: 'true \u03c3\u00b2 = ' + fmt(s * s) });
      P.chart(c, {
        w: 470, title: 'Eigenvalues of the 5 by 5 patch covariance',
        x: { min: 0, max: 26, label: 'Eigenvalue rank, largest first', ticks: [1, 5, 10, 15, 20, 25], fmt: String },
        y: { min: ymin, max: ymax, log: true, label: 'Eigenvalue (gray levels squared), log scale' },
        marks: marks, legend: [{ cls: 's1', label: 'clean scene' }, { cls: 's2', label: 'noisy image' }],
      });
      P.table(pc.root, ['Rank', 'Clean', 'Noisy'], rows);
      P.readout(f.readout, [['True \u03c3', fmt(s)], ['Eigenvalue rule', fmt(est.sigma) + ' (kept ' + est.kept + ' of 25)'],
        ['Root of smallest eigenvalue', fmt(least)], ['Median rule (section 2)', fmt(mad)]]);
      if (s === 0) {
        P.verdict(f.verdict, 'none', 'No noise was added. The orange dots are the scene itself.');
      } else if (Math.abs(est.sigma / s - 1) <= 0.05) {
        P.verdict(f.verdict, 'good', '<b>Good.</b> The eigenvalue rule is within 5% (' + pct(est.sigma / s) + ').' +
          (Math.abs(mad / s - 1) > 0.1 ? ' The median rule reads ' + off(mad / s) + ' on the same image.' : ''));
      } else {
        P.verdict(f.verdict, 'bad', '<b>Reads ' + off(est.sigma / s) + '.</b> The scene fills too many of the 25 directions, so no eigenvalue is noise alone.');
      }
    }
    cases(f, [[scene, 'weave'], [sig, 10]], [[scene, 'grain'], [sig, 4]]);
    live(f, update);
  };

  /* ---- 4. variance against brightness ---- */
  demos.pg = function (root) {
    const f = frame(root);
    const gain = P.range(f.controls, 'Gain a', 0, 2, 0.05, 0.5, 2);
    const read = P.range(f.controls, 'Read noise', 0, 10, 0.5, 4, 1);
    const form = P.select(f.controls, 'Data', [['linear', 'Linear sensor values'], ['gamma', 'After a gamma 2.2 tone curve'], ['vst', 'After the stabilizing transform']]);
    const a = P.stack(N, N, 1), c = P.h('div');
    const pa = P.panel(a.root, ''), pc = P.panel(c, '', 'chart');
    f.panels.append(pa.root, pc.root);
    const state = reseed(f, update);
    function update() {
      const ga = +gain.value, b = read.value * read.value, mode = form.value;
      const y = NA.addPoissonGaussian(NA.scene('ramp', N, N), ga, b, NA.rng(state.seed));
      const linPts = NA.noiseLevelFunction(y, N, N, 16);
      const fit = linPts.length >= 3 ? NA.fitNoiseModel(linPts) : { a: NaN, b: NaN };
      let data = y, pts = linPts, xmax = 255, xlabel = 'Block mean brightness';
      const marks = [], legend = [{ cls: 's1', label: 'measured, one dot per brightness bin' }];
      if (mode === 'gamma') {
        data = NA.toneCurve(y, 2.2);
        pts = NA.noiseLevelFunction(data, N, N, 16);
        xlabel = 'Block mean brightness after the tone curve';
      } else if (mode === 'vst') {
        data = NA.stabilize(y, fit.a, fit.b);
        let lo = Infinity, hi = -Infinity;
        for (let i = 0; i < data.length; i++) { if (data[i] < lo) lo = data[i]; if (data[i] > hi) hi = data[i]; }
        pts = NA.noiseLevelFunction(data, N, N, 16, lo, hi);
        xmax = hi; xlabel = 'Block mean after the transform';
      }
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < data.length; i++) { if (data[i] < lo) lo = data[i]; if (data[i] > hi) hi = data[i]; }
      P.paint(a.canvas, data, N, N, mode === 'vst' ? lo : 0, mode === 'vst' ? hi : 255, 1);
      pa.cap.textContent = mode === 'vst' ? 'Transformed image, stretched to fill the gray range' : 'Noisy ramp, dark on the left';
      let ymax = 1;
      for (const p of pts) ymax = Math.max(ymax, p.variance);
      if (mode === 'linear') ymax = Math.max(ymax, ga * 255 + b);
      ymax *= 1.15;
      if (mode === 'linear') {
        marks.push({ type: 'line', data: [[0, b], [255, ga * 255 + b]], cls: 'ink', dash: true });
        if (isFinite(fit.a)) marks.push({ type: 'line', data: [[0, Math.max(fit.b, 0)], [255, fit.a * 255 + fit.b]], cls: 's2' });
        legend.push({ cls: 's2', label: 'fitted line' }, { cls: 'dashed', label: 'planted line a\u00b7x + b' });
      } else if (mode === 'gamma') {
        const curve = [];
        for (let x = 2; x <= 255; x += 1) {
          const slope = Math.pow(x / 255, 1 / 2.2 - 1) / 2.2, v = slope * slope * (ga * x + b);
          if (v <= ymax) curve.push([255 * Math.pow(x / 255, 1 / 2.2), v]);
        }
        marks.push({ type: 'line', data: curve, cls: 'ink', dash: true });
        legend.push({ cls: 'dashed', label: 'predicted: (slope of the tone curve)\u00b2 \u00d7 (a\u00b7x + b)' });
      } else {
        ymax = Math.max(ymax, 2);
        marks.push({ type: 'hrule', y: 1, cls: 'ink', dash: true, label: 'target: 1 at every brightness' });
      }
      marks.push({ type: 'dots', cls: 's1', data: pts.map(function (p) {
        return { x: p.mean, y: p.variance, title: 'mean ' + fmt(p.mean) + ': variance ' + fmt(p.variance) + ' from ' + p.n + ' blocks' };
      }) });
      P.chart(c, {
        w: 470, title: 'Noise variance against brightness',
        x: { min: 0, max: xmax, label: xlabel }, y: { min: 0, max: ymax, label: 'Noise variance (median rule, squared)' },
        marks: marks, legend: legend,
      });
      P.table(pc.root, ['Mean', 'Variance', 'Blocks'], pts.map(function (p) { return [fmt(p.mean), fmt(p.variance), p.n]; }));
      const share = ga * 128 / (ga * 128 + b || 1);
      P.readout(f.readout, [['Planted gain a', fmt(ga)], ['Fitted gain', fmt(fit.a)], ['Planted read variance b', fmt(b)],
        ['Fitted b', fmt(fit.b)], ['Photon share of variance at mid-gray', Math.round(share * 100) + '%']]);
      if (mode === 'linear') {
        const ok = Math.abs(fit.a - ga) <= Math.max(0.17 * ga, 0.03) && Math.abs(fit.b - b) <= Math.max(7, 0.3 * b);
        P.verdict(f.verdict, ok ? 'good' : 'bad', ok
          ? '<b>Line recovered.</b> The slope is the gain and the intercept is the read-noise variance.'
          : '<b>Off.</b> The fit missed the planted slope or intercept by more than the figure allows. Press New noise to see how often that happens.');
      } else if (mode === 'gamma') {
        P.verdict(f.verdict, 'bad', '<b>No straight line.</b> The tone curve stretches dark values and squeezes bright ones, so the measured variance falls with brightness where the true one rises. A gain read from this plot would be wrong.');
      } else {
        const level = NA.mean(pts.map(function (p) { return p.sigma; }));
        const flat = Math.abs(level - 1) <= 0.06;
        P.verdict(f.verdict, flat ? 'good' : 'bad', flat
          ? '<b>Flat at 1.</b> After the transform the noise is the same at every brightness, so the methods of sections 2 and 3 apply again.'
          : '<b>Not flat.</b> The transform used a poor fit (average level ' + fmt(level) + ').');
      }
    }
    cases(f, [[form, 'linear'], [gain, 0.5], [read, 4]], [[form, 'gamma'], [gain, 0.5], [read, 4]]);
    live(f, update);
  };

  /* ---- 5. impulses ---- */
  demos.impulse = function (root) {
    const f = frame(root);
    const dens = P.range(f.controls, 'Impulse density %', 0, 10, 0.5, 1, 1);
    const sig = P.range(f.controls, 'Background \u03c3', 0, 10, 0.5, 3, 1);
    const thr = P.range(f.controls, 'Threshold k', 3, 8, 0.5, 5, 1);
    const ext = P.check(f.controls, 'Only count pixels at 0 or 255');
    const a = P.stack(N, N, 2), c = P.h('div');
    const pa = P.panel(a.root, ''), pc = P.panel(c, 'Residuals above 12 are stacked in the last bin.', 'chart');
    pa.cap.style.maxWidth = '512px';
    f.panels.append(pa.root, pc.root);
    const state = reseed(f, update);
    function update() {
      const s = +sig.value, k = +thr.value;
      const base = NA.addGaussian(NA.scene('shapes', N, N), s, NA.rng(state.seed));
      const hit = NA.addImpulse(base, dens.value / 100, NA.rng(state.seed + 1000));
      const est = NA.sigmaMad(NA.haar(hit.img, N, N).hh);
      const det = NA.detectImpulses(hit.img, N, N, est, k, ext.checked);
      P.paint(a.canvas, hit.img, N, N, 0, 255, 2);
      a.svg.textContent = '';
      let planted = 0, caught = 0, drawn = 0;
      const unit = NA.RESIDUAL_SPREAD * Math.max(est, 0.5), scaled = new Float32Array(N * N);
      for (let yy = 1; yy < N - 1; yy++) {
        for (let xx = 1; xx < N - 1; xx++) {
          const i = yy * N + xx;
          scaled[i] = Math.min(Math.abs(det.residual[i]) / unit, 11.99);
          if (hit.mask[i]) { planted++; if (det.flags[i]) caught++; }
          if (det.flags[i] && drawn < 900) {
            if (hit.mask[i]) ring(a.svg, xx + 0.5, yy + 0.5, 2.2); else ring(a.svg, xx + 0.5, yy + 0.5, 3.6, 'false');
            drawn++;
          }
        }
      }
      const falseFlags = det.count - caught;
      pa.cap.textContent = 'Image at twice its size. Small red rings: replaced pixels that were caught. Larger blue rings: false flags' + (det.count > drawn ? ' (first ' + drawn + ' shown).' : '.');
      const bins = 48, counts = NA.histogram(scaled, 0, 12, bins), bars = [];
      for (let j = 0; j < bins; j++)
        bars.push({ x0: j / 4, x1: (j + 1) / 4, y: counts[j], title: fmt(j / 4) + ' to ' + fmt((j + 1) / 4) + ': ' + counts[j] + ' pixels' });
      P.chart(c, {
        w: 512, title: 'Histogram of the scaled residual',
        x: { min: 0, max: 12, label: '|pixel \u2212 median of its 3 by 3 window|, in residual spreads', ticks: [0, 2, 4, 6, 8, 10, 12], fmt: String },
        y: { min: 0.7, max: N * N, log: true, label: 'Pixels per bin, log scale' },
        marks: [{ type: 'bars', data: bars, cls: 's1' }, { type: 'vrule', x: k, cls: 'ink', label: 'threshold k' }],
      });
      const interior = (N - 2) * (N - 2);
      P.readout(f.readout, [['Pixels replaced', planted], ['Flagged', det.count], ['Caught', caught], ['Missed', planted - caught],
        ['False flags', falseFlags], ['Estimated density', (100 * det.count / interior).toFixed(2) + '%'], ['Noise \u03c3 by the median rule', fmt(est)]]);
      const good = planted ? caught / planted > 0.95 && falseFlags <= Math.max(5, 0.05 * planted) : falseFlags <= 3;
      let msg;
      if (!planted) msg = good ? '<b>Good.</b> Nothing was planted and ' + falseFlags + ' pixels were flagged.' : '<b>' + falseFlags + ' false flags</b> with nothing planted.';
      else msg = (good ? '<b>Good.</b> ' : '<b>Weak.</b> ') + Math.round(100 * caught / planted) + '% caught, ' + falseFlags + ' false flags.';
      if (falseFlags > 5 && !ext.checked) msg += ' The false flags sit on sharp corners and on the rim of the disk, and at high density on slanted edges whose pixels lost a like neighbour to an impulse. A pixel with fewer than four similar neighbours looks like an impulse. Tick the box to keep only pixels at 0 or 255.';
      if (planted - caught > 0.05 * planted) msg += ' Missed impulses sit where the scene is already near 0 or 255, or fall under a bar that the inflated noise estimate has raised.';
      P.verdict(f.verdict, good ? 'good' : 'bad', msg);
    }
    cases(f, [[dens, 1], [sig, 3], [thr, 5], [ext, false]], [[dens, 8], [sig, 8], [thr, 5], [ext, false]]);
    live(f, update);
  };

  /* ---- 6. periodic patterns in the Fourier transform ---- */
  demos.fft = function (root) {
    const f = frame(root);
    const scene = P.select(f.controls, 'Scene', [['flat', 'Flat gray'], ['shapes', 'Shapes with edges']]);
    const amp = P.range(f.controls, 'Stripe amplitude A', 0, 5, 0.1, 1, 1);
    const cu = P.range(f.controls, 'Cycles across', 1, 100, 1, 40, 0);
    const cv = P.range(f.controls, 'Cycles down', 0, 100, 1, 24, 0);
    const sig = P.range(f.controls, 'Noise \u03c3', 0.5, 20, 0.5, 10, 1);
    const a = P.stack(N, N, 1), b = P.stack(N, N, 1), c = P.h('div');
    const pc = P.panel(c, '', 'chart');
    const ps2 = P.panel(b.root, 'Power spectrum, log colour scale. Zero frequency is at the centre; the edges are 128 cycles. Rings mark bins that pass the bar.'), kb = P.h('div');
    ps2.root.append(kb);
    f.panels.append(P.panel(a.root, 'Image').root, ps2.root, pc.root);
    const state = reseed(f, update);
    function update() {
      const A = +amp.value, u0 = +cu.value, v0 = +cv.value, s = +sig.value;
      let img = NA.addSinusoid(NA.scene(scene.value, N, N), N, N, A, u0, v0, 0.7);
      img = NA.addGaussian(img, s, NA.rng(state.seed));
      const ps = NA.powerSpectrum(img, N, N, true), floor = NA.ringFloor(ps.power, N, N);
      const bar = NA.peakThreshold(N * N / 2, 0.01);
      const peaks = NA.detectPeaks(ps.power, N, N, floor, bar, 4);
      P.paint(a.canvas, img, N, N, 0, 255, 1);
      const shifted = new Float32Array(N * N);
      let top = -Infinity;
      for (let v = 0; v < N; v++)
        for (let u = 0; u < N; u++) {
          const val = Math.log10(ps.power[v * N + u] + 1e-9);
          shifted[((v + N / 2) % N) * N + ((u + N / 2) % N)] = val;
          if (val > top) top = val;
        }
      const mid = Math.log10(NA.median(ps.power) + 1e-9);
      P.paint(b.canvas, shifted, N, N, mid - 0.7, top, 1, true);
      kb.textContent = '';
      kb.append(P.rampKey('less power', 'more power'));
      b.svg.textContent = '';
      for (const p of peaks.slice(0, 60)) {
        ring(b.svg, N / 2 + p.u + 0.5, N / 2 + p.v + 0.5, 5, 'peak');
        ring(b.svg, N / 2 - p.u + 0.5, N / 2 - p.v + 0.5, 5, 'peak');
      }
      const radius = Math.round(Math.sqrt(u0 * u0 + v0 * v0));
      const measured = ps.power[v0 * N + u0] / floor[radius], predicted = A * A * N * N / (9 * s * s);
      const row = [];
      let ymax = Math.max(bar * 4, measured * 2);
      for (let u = 1; u < N / 2; u++) {
        const ratio = ps.power[v0 * N + u] / floor[Math.round(Math.sqrt(u * u + v0 * v0))];
        row.push([u, Math.max(ratio, 0.011)]);
        ymax = Math.max(ymax, ratio * 2);
      }
      P.chart(c, {
        w: 528, title: 'One row of the spectrum, as a ratio to the local floor',
        x: { min: 0, max: 128, label: 'Cycles across, along the row at ' + v0 + ' cycles down', ticks: [0, 32, 64, 96, 128], fmt: String },
        y: { min: 0.01, max: ymax, log: true, label: 'Bin power \u00f7 floor, log scale' },
        marks: [{ type: 'line', data: row, cls: 's1' }, { type: 'hrule', y: bar, cls: 'ink', dash: true, label: 'bar: ' + fmt(bar) + ' \u00d7 floor' }],
      });
      pc.cap.textContent = 'Noise alone wanders around 1 and almost never reaches the dashed bar.';
      const found = peaks.some(function (p) { return p.u === u0 && p.v === v0; });
      const others = peaks.length - (found ? 1 : 0);
      P.readout(f.readout, [['Amplitude \u00f7 noise \u03c3', fmt(A / s)], ['Predicted peak height', fmt(predicted)],
        ['Measured peak height', fmt(measured)], ['Bar', fmt(bar)], ['Bins that pass the bar', peaks.length],
        ['Stripe period', fmt(N / Math.sqrt(u0 * u0 + v0 * v0)) + ' px']]);
      let msg, good;
      if (A === 0) {
        good = peaks.length === 0;
        msg = good ? '<b>Nothing found</b>, as it should be: no stripe was added.' : '<b>' + peaks.length + ' false peaks</b> with no stripe added.';
      } else if (found) {
        good = others === 0;
        msg = '<b>Found</b> the stripe at ' + u0 + ' cycles across and ' + v0 + ' down, ' + fmt(measured) + ' times the floor, although it is ' +
          (A < s ? fmt(s / A) + ' times weaker than the noise.' : 'no weaker than the noise.');
      } else {
        good = false;
        msg = '<b>Missed.</b> The predicted height ' + fmt(predicted) + ' is ' + (predicted < bar ? 'below' : 'close to') + ' the bar of ' + fmt(bar) + '.';
      }
      if (others > 0 && A > 0) msg += ' Another ' + others + ' bins passed the bar.';
      if (others > 0 && scene.value === 'shapes') msg += ' Those come from the scene: straight edges put streaks through the spectrum that a ring median does not follow.';
      P.verdict(f.verdict, good ? 'good' : 'bad', msg);
    }
    cases(f, [[scene, 'flat'], [amp, 1], [sig, 10]], [[scene, 'shapes'], [amp, 0], [sig, 10]]);
    live(f, update);
  };

  /* ---- 7. the 8-pixel grid ---- */
  demos.jpeg = function (root) {
    const f = frame(root);
    const q = P.range(f.controls, 'JPEG quality', 5, 100, 1, 30, 0);
    const cx = P.range(f.controls, 'Columns cropped', 0, 7, 1, 0, 0);
    const cy = P.range(f.controls, 'Rows cropped', 0, 7, 1, 0, 0);
    const skip = P.check(f.controls, 'Skip compression');
    const a = P.stack(N, N, 1), z = P.stack(64, 64, 4), c = P.h('div');
    f.panels.append(P.panel(a.root, 'Image. The dashed square is enlarged on the right.').root,
      P.panel(z.root, 'The marked square at four times its size').root, P.panel(c, '', 'chart').root);
    const big = 264, base = NA.addGaussian(NA.scene('shapes', big, big), 2, NA.rng(12));
    const zx = 150, zy = 150;
    function update() {
      const coded = skip.checked ? base : NA.jpegLike(base, big, big, +q.value);
      const img = NA.crop(coded, big, big, +cx.value, +cy.value, N, N);
      const bl = NA.blockiness(img, N, N);
      P.paint(a.canvas, img, N, N, 0, 255, 1);
      a.svg.textContent = '';
      box(a.svg, zx, zy, 64, 64);
      P.paint(z.canvas, NA.crop(img, N, N, zx, zy, 64, 64), 64, 64, 0, 255, 4);
      const cols = [], rows = [];
      let ymax = 0.5;
      for (let k = 0; k < 8; k++) {
        cols.push({ x: k - 0.2, y: bl.across.profile[k], cls: 's1', title: 'across, position ' + k + ': ' + fmt(bl.across.profile[k]) });
        cols.push({ x: k + 0.2, y: bl.down.profile[k], cls: 's2', title: 'down, position ' + k + ': ' + fmt(bl.down.profile[k]) });
        rows.push([k, fmt(bl.across.profile[k]), fmt(bl.down.profile[k])]);
        ymax = Math.max(ymax, bl.across.profile[k], bl.down.profile[k]);
      }
      P.chart(c, {
        w: 528, title: 'Mean jump between neighbours by position',
        x: { min: -0.6, max: 7.6, label: 'Position of the pixel pair, modulo 8', ticks: [0, 1, 2, 3, 4, 5, 6, 7], fmt: String },
        y: { min: 0, max: ymax * 1.15, label: 'Mean jump in gray levels' },
        marks: [{ type: 'cols', data: cols, width: 0.34 }],
        legend: [{ cls: 's1', label: 'pairs side by side' }, { cls: 's2', label: 'pairs one above the other' }],
      });
      P.table(c, ['Position', 'Across', 'Down'], rows);
      P.readout(f.readout, [['Grid strength across', Math.round(bl.across.score * 100) + '%'], ['Grid strength down', Math.round(bl.down.score * 100) + '%'],
        ['Tallest bar across / down', bl.across.phase + ' / ' + bl.down.phase],
        ['Crop this implies', (7 - bl.across.phase) + ' columns, ' + (7 - bl.down.phase) + ' rows']]);
      const weak = Math.min(bl.across.score, bl.down.score), strong = Math.max(bl.across.score, bl.down.score);
      const planted = !skip.checked;
      if (weak > 0.15) {
        const right = planted && bl.across.phase === 7 - cx.value && bl.down.phase === 7 - cy.value;
        const cropped = bl.across.phase !== 7 || bl.down.phase !== 7;
        P.verdict(f.verdict, right ? 'good' : 'bad', '<b>Grid found' + (right ? ', correctly' : planted ? ', at the wrong position' : ', wrongly') +
          '.</b> One bar in eight stands ' + Math.round(weak * 100) + '% or more above the rest. ' +
          (cropped ? 'It is not at position 7, so the picture lost ' + (7 - bl.across.phase) + ' columns and ' + (7 - bl.down.phase) + ' rows after it was compressed.'
            : 'It sits at position 7, so the grid starts at the corner and the picture was not cropped.'));
      } else if (strong < 0.05) {
        P.verdict(f.verdict, planted ? 'bad' : 'good', planted
          ? '<b>Missed.</b> The image was compressed, but at this quality the steps are too small for the eight bars to differ by 5%.'
          : '<b>No grid</b>, correctly. All eight bars are level to within 5%.');
      } else {
        P.verdict(f.verdict, 'none', '<b>Weak grid.</b> The tallest bars stand ' + Math.round(bl.across.score * 100) + '% and ' + Math.round(bl.down.score * 100) +
          '% above the rest. That is too little to call on one image.');
      }
    }
    cases(f, [[skip, false], [q, 30], [cx, 0], [cy, 0]], [[skip, false], [q, 97], [cx, 0], [cy, 0]]);
    live(f, update);
  };

  /* ---- 8. a map of local noise ---- */
  demos.local = function (root) {
    const f = frame(root);
    const scene = P.select(f.controls, 'Scene', [['flat', 'Flat gray'], ['shapes', 'Shapes with edges']]);
    const win = P.select(f.controls, 'Window', [['32', '32 px'], ['8', '8 px'], ['16', '16 px'], ['64', '64 px']]);
    const so = P.range(f.controls, '\u03c3 outside', 2, 20, 0.5, 10, 1);
    const si = P.range(f.controls, '\u03c3 inside the square', 2, 20, 0.5, 6, 1);
    const a = P.stack(N, N, 1), b = P.stack(N, N, 1), key = P.h('div');
    const pb = P.panel(b.root, 'Median rule inside each window');
    pb.root.append(key);
    f.panels.append(P.panel(a.root, 'Image. Noise is different inside the dashed square.').root, pb.root);
    const state = reseed(f, update), x0 = 96, x1 = 160;
    function update() {
      const w = +win.value, r = NA.rng(state.seed), clean = NA.scene(scene.value, N, N);
      const img = new Float32Array(N * N);
      for (let y = 0; y < N; y++)
        for (let x = 0; x < N; x++) {
          const inside = x >= x0 && x < x1 && y >= x0 && y < x1;
          img[y * N + x] = clean[y * N + x] + (inside ? +si.value : +so.value) * r.normal();
        }
      const m = NA.localSigmaMap(img, N, N, w);
      let top = 0;
      const ins = [], outs = [];
      for (let my = 0; my < m.h; my++)
        for (let mx = 0; mx < m.w; mx++) {
          const v = m.map[my * m.w + mx], ax = mx * w, ay = my * w;
          if (v > top) top = v;
          if (ax >= x0 && ax + w <= x1 && ay >= x0 && ay + w <= x1) ins.push(v);
          else if (ax + w <= x0 || ax >= x1 || ay + w <= x0 || ay >= x1) outs.push(v);
        }
      P.paint(a.canvas, img, N, N, 0, 255, 1);
      a.svg.textContent = '';
      box(a.svg, x0, x0, x1 - x0, x1 - x0);
      const big = new Float32Array(N * N);
      for (let y = 0; y < N; y++)
        for (let x = 0; x < N; x++) big[y * N + x] = m.map[Math.min(Math.floor(y / w), m.h - 1) * m.w + Math.min(Math.floor(x / w), m.w - 1)];
      P.paint(b.canvas, big, N, N, 0, top, 1, true);
      b.svg.textContent = '';
      box(b.svg, x0, x0, x1 - x0, x1 - x0);
      key.textContent = '';
      key.append(P.rampKey(0, top, 'gray levels'));
      const predicted = 1.166 / Math.sqrt(m.perWindow), mo = NA.mean(outs), mi = ins.length ? NA.mean(ins) : NaN;
      P.readout(f.readout, [['Values per window', m.perWindow], ['Predicted scatter', (predicted * 100).toFixed(1) + '%'],
        ['Measured scatter outside', (100 * NA.std(outs) / mo).toFixed(1) + '%'], ['Mean reading outside', fmt(mo)],
        ['Mean reading inside', ins.length ? fmt(mi) + ' (' + ins.length + ' windows)' : 'no window fits']]);
      if (!ins.length) {
        P.verdict(f.verdict, 'bad', '<b>Window too large.</b> No ' + w + '-pixel window lies wholly inside the 64-pixel square on this grid, so the map smears it into its surroundings.');
      } else {
        const gap = Math.abs(mi - mo) / (predicted * mo);
        const edges = scene.value === 'shapes' ? ' The high-reading cells away from the square are windows that sit on an edge of the scene.' : '';
        P.verdict(f.verdict, gap > 3 ? 'good' : 'bad', (gap > 3
          ? '<b>The square stands out.</b> Inside reads ' + fmt(mi) + ', outside ' + fmt(mo) + ': a gap of ' + fmt(gap) + ' window-to-window scatters.'
          : '<b>The square is lost in the scatter.</b> The gap between inside and outside is only ' + fmt(gap) + ' scatters, so one window cannot be told from its neighbours.') + edges);
      }
    }
    cases(f, [[win, '32'], [so, 10], [si, 6]], [[win, '8'], [so, 10], [si, 8]]);
    live(f, update);
  };

  /* ---- 9. is the noise white? ---- */
  demos.white = function (root) {
    const f = frame(root);
    const mode = P.select(f.controls, 'After the noise was added', [['none', 'Nothing'], ['blur', '3 by 3 blur'],
      ['near', 'Enlarged 2\u00d7 by copying pixels'], ['bilin', 'Enlarged 2\u00d7 with bilinear blending']]);
    const sig = P.range(f.controls, 'Noise \u03c3', 2, 20, 0.5, 10, 1);
    const z = P.stack(64, 64, 4), c = P.h('div');
    f.panels.append(P.panel(z.root, 'A 64 by 64 corner of the noise at four times its size').root, P.panel(c, '', 'chart').root);
    const state = reseed(f, update);
    const expected = { none: '1.00', blur: '0.29', near: '0.00', bilin: 'near 0.08' };
    function update() {
      const s = +sig.value, r = NA.rng(state.seed);
      let img;
      if (mode.value === 'none') img = NA.addGaussian(NA.scene('flat', N, N), s, r);
      else if (mode.value === 'blur') img = NA.blur3(NA.addGaussian(NA.scene('flat', N, N), s, r), N, N);
      else img = NA.upscale2x(NA.addGaussian(NA.scene('flat', N / 2, N / 2), s, r), N / 2, N / 2, mode.value === 'bilin').img;
      const w = NA.whiteness(img, N, N);
      P.paint(z.canvas, NA.crop(img, N, N, 0, 0, 64, 64), 64, 64, 128 - 4 * s, 128 + 4 * s, 4);
      P.chart(c, {
        w: 300, title: 'Median-rule reading at two scales',
        x: { min: 0.4, max: 2.6, label: 'Scale of the HH band', ticks: [1, 2], fmt: function (t) { return t === 1 ? 'finest (2 px)' : 'next (4 px)'; } },
        y: { min: 0, max: Math.max(s, w.s1, w.s2) * 1.2, label: 'Reading in gray levels' },
        marks: [{ type: 'cols', width: 0.6, data: [{ x: 1, y: w.s1, cls: 's1', title: 'finest scale: ' + fmt(w.s1) }, { x: 2, y: w.s2, cls: 's1', title: 'next scale: ' + fmt(w.s2) }] },
          { type: 'hrule', y: s, cls: 'ink', dash: true, label: '\u03c3 that was added' }],
      });
      P.readout(f.readout, [['Finest scale', fmt(w.s1)], ['Next scale', fmt(w.s2)], ['Ratio', fmt(w.ratio)], ['Ratio the math predicts', expected[mode.value]]]);
      const white = w.ratio > 0.85 && w.ratio < 1.15;
      P.verdict(f.verdict, white ? 'good' : 'bad', white
        ? '<b>White.</b> Both scales agree, so the finest-scale reading can be trusted.'
        : '<b>Not white.</b> The finest scale holds ' + Math.round(w.ratio * 100) + '% of what the next scale holds. This noise was smoothed or enlarged after it was made, and the finest-scale reading understates it.');
    }
    cases(f, [[mode, 'none']], [[mode, 'near']]);
    live(f, update);
  };

  /* ---- mount the figures and the page chrome ---- */
  function mount() {
    for (const fig of document.querySelectorAll('figure.demo[data-demo]')) {
      const body = fig.querySelector('.demo-body');
      try {
        body.textContent = '';
        demos[fig.dataset.demo](body);
        fig.dataset.ready = '1';
      } catch (err) {
        fig.dataset.error = err.message;
        body.textContent = 'This figure failed to draw: ' + err.message;
      }
    }
    const redraw = function () { for (const u of updates) u(); };
    const toggle = document.querySelector('.theme-toggle');
    if (toggle) {
      const label = function () { toggle.textContent = P.isDark() ? 'Switch to light' : 'Switch to dark'; };
      toggle.addEventListener('click', function () {
        document.documentElement.dataset.theme = P.isDark() ? 'light' : 'dark';
        label(); redraw();
      });
      label();
    }
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', function () {
      if (toggle) toggle.textContent = P.isDark() ? 'Switch to light' : 'Switch to dark';
      redraw();
    });
    const links = {};
    for (const a of document.querySelectorAll('.toc a')) links[a.getAttribute('href').slice(1)] = a;
    if ('IntersectionObserver' in window) {
      const seen = new IntersectionObserver(function (entries) {
        for (const e of entries) {
          if (!e.isIntersecting) continue;
          for (const id in links) links[id].removeAttribute('aria-current');
          if (links[e.target.id]) links[e.target.id].setAttribute('aria-current', 'true');
        }
      }, { rootMargin: '-10% 0px -80% 0px' });
      for (const id in links) { const sec = document.getElementById(id); if (sec) seen.observe(sec); }
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
