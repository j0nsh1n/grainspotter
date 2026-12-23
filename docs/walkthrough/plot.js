/* Drawing helpers for the walkthrough figures: grayscale and heat-map
   canvases, small SVG charts that take their colours from the page's CSS
   variables, and the controls each figure builds for itself. */
(function () {
  'use strict';

  // One blue ramp, light to dark. On a dark page it runs the other way so
  // that "near zero" always recedes toward the surface.
  const RAMP = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced',
    '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e'].map(function (hex) {
    return [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)];
  });

  function isDark() {
    const t = document.documentElement.dataset.theme;
    return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  }

  function clamp01(t) { return t < 0 ? 0 : t > 1 ? 1 : t; }

  function rampColor(t, dark) {
    const pos = (dark ? 1 - clamp01(t) : clamp01(t)) * (RAMP.length - 1);
    const i = Math.min(Math.floor(pos), RAMP.length - 2), f = pos - i;
    const a = RAMP[i], b = RAMP[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  function h(tag, attrs) {
    const el = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === 'text') el.textContent = attrs[k];
      else if (k === 'html') el.innerHTML = attrs[k];
      else el.setAttribute(k, attrs[k]);
    }
    for (let i = 2; i < arguments.length; i++) if (arguments[i]) el.append(arguments[i]);
    return el;
  }

  function size(canvas, w, hgt, scale) {
    canvas.width = w; canvas.height = hgt;
    canvas.style.width = w * scale + 'px'; canvas.style.height = hgt * scale + 'px';
  }

  function paint(canvas, data, w, hgt, lo, hi, scale, heat) {
    size(canvas, w, hgt, scale || 1);
    const ctx = canvas.getContext('2d'), id = ctx.createImageData(w, hgt);
    const dark = isDark(), span = hi - lo || 1;
    for (let i = 0; i < w * hgt; i++) {
      const t = clamp01((data[i] - lo) / span);
      const c = heat ? rampColor(t, dark) : [t * 255, t * 255, t * 255];
      id.data[4 * i] = c[0]; id.data[4 * i + 1] = c[1]; id.data[4 * i + 2] = c[2]; id.data[4 * i + 3] = 255;
    }
    ctx.putImageData(id, 0, 0);
  }

  // A canvas with an SVG layer on top for rings and boxes, both in image pixels.
  function stack(w, hgt, scale) {
    const canvas = h('canvas');
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 ' + w + ' ' + hgt);
    size(canvas, w, hgt, scale || 1);
    const root = h('div', { class: 'stack' }, canvas, svg);
    root.style.width = w * (scale || 1) + 'px';
    return { root, canvas, svg };
  }

  function panel(node, caption, extraClass) {
    const cap = h('div', { class: 'cap', text: caption || '' });
    return { root: h('div', { class: 'panel' + (extraClass ? ' ' + extraClass : '') }, node, cap), cap };
  }

  function rampKey(lo, hi, unit) {
    const c = h('canvas');
    c.width = 120; c.height = 1;
    const ctx = c.getContext('2d'), dark = isDark();
    for (let x = 0; x < 120; x++) {
      const col = rampColor(x / 119, dark);
      ctx.fillStyle = 'rgb(' + col.map(Math.round).join(',') + ')';
      ctx.fillRect(x, 0, 1, 1);
    }
    const txt = function (v) { return typeof v === 'string' ? v : fmt(v); };
    return h('div', { class: 'rampkey' }, h('span', { text: txt(lo) }), c, h('span', { text: txt(hi) + (unit ? ' ' + unit : '') }));
  }

  function fmt(v, digits) {
    if (!isFinite(v)) return 'n/a';
    if (digits !== undefined) return v.toFixed(digits);
    const a = Math.abs(v);
    if (a >= 1000) return Math.round(v).toLocaleString('en-US');
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 0.1 || a === 0) return v.toFixed(2);
    return v.toPrecision(2);
  }

  function niceTicks(min, max, count) {
    const raw = (max - min) / count, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const n = raw / mag, step = (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-6; v += step) out.push(+v.toPrecision(10));
    return out;
  }

  function logTicks(min, max) {
    const out = [];
    for (let e = Math.ceil(Math.log10(min) - 1e-9); e <= Math.floor(Math.log10(max) + 1e-9); e++) out.push(Math.pow(10, e));
    return out;
  }

  // One precision for a whole axis, so ticks read 0, 50, 100 and not 0.00, 50.0, 100.
  function tickFormat(ticks, log) {
    if (log) return function (v) { return v >= 1 ? v.toLocaleString('en-US') : String(v); };
    let d = 0;
    for (const t of ticks)
      for (let k = 0; k <= 2; k++) {
        if (Math.abs(t - +t.toFixed(k)) < 1e-9 || k === 2) { d = Math.max(d, k); break; }
      }
    return function (v) { return Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en-US') : v.toFixed(d); };
  }

  function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;'); }

  /* chart(el, spec)
     spec.x, spec.y: { min, max, label, ticks?, fmt?, log? (y only) }
     spec.marks: bars {x0,x1,y}, cols {x,y,w}, line [[x,y]], dots {x,y},
                 hrule {y}, vrule {x}; each with cls and optional title/label. */
  function chart(el, spec) {
    const W = spec.w || 360, H = spec.h || 236, m = { l: 48, r: 14, t: 22, b: 40 };
    const iw = W - m.l - m.r, ih = H - m.t - m.b, X = spec.x, Y = spec.y;
    const ty = function (v) { return Y.log ? Math.log10(Math.max(v, 1e-300)) : v; };
    const y0 = ty(Y.min), y1 = ty(Y.max), base = m.t + ih;
    const fx = function (v) { return m.l + (v - X.min) / (X.max - X.min) * iw; };
    const fy = function (v) { return base - clamp01((ty(v) - y0) / (y1 - y0)) * ih; };
    const r1 = function (v) { return Math.round(v * 10) / 10; };
    let s = '';
    const yt = Y.ticks || (Y.log ? logTicks(Y.min, Y.max) : niceTicks(Y.min, Y.max, 4));
    const yf = Y.fmt || tickFormat(yt, Y.log);
    for (const t of yt) {
      s += '<line class="grid" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + r1(fy(t)) + '" y2="' + r1(fy(t)) + '"/>';
      s += '<text x="' + (m.l - 6) + '" y="' + r1(fy(t) + 3.5) + '" text-anchor="end">' + esc(yf(t)) + '</text>';
    }
    const xt = X.ticks || niceTicks(X.min, X.max, 5);
    const xf = X.fmt || tickFormat(xt, false);
    for (const t of xt)
      s += '<text x="' + r1(fx(t)) + '" y="' + (base + 15) + '" text-anchor="middle">' + esc(xf(t)) + '</text>';
    s += '<line class="axis" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + base + '" y2="' + base + '"/>';
    if (X.label) s += '<text x="' + (m.l + iw / 2) + '" y="' + (H - 6) + '" text-anchor="middle">' + esc(X.label) + '</text>';
    if (Y.label) s += '<text x="4" y="12">' + esc(Y.label) + '</text>';

    function column(xa, xb, yv, cls, title, radius) {
      const a = fx(xa), b = fx(xb), top = fy(yv);
      const wd = Math.max(b - a, 1), r = Math.max(Math.min(radius, wd / 2, base - top), 0);
      return '<path class="bar ' + cls + '" d="M' + r1(a) + ',' + base + 'V' + r1(top + r) + 'Q' + r1(a) + ',' + r1(top) + ' ' + r1(a + r) + ',' + r1(top) +
        'H' + r1(a + wd - r) + 'Q' + r1(a + wd) + ',' + r1(top) + ' ' + r1(a + wd) + ',' + r1(top + r) + 'V' + base + 'Z" stroke="none">' +
        (title ? '<title>' + esc(title) + '</title>' : '') + '</path>';
    }
    for (const mk of spec.marks) {
      const cls = mk.cls || 's1';
      if (mk.type === 'bars') {
        const gap = (fx(mk.data[0].x1) - fx(mk.data[0].x0)) > 5 ? 0.5 : 0;
        for (const d of mk.data) {
          if (!(d.y > Y.min)) continue;
          const pad = gap * (X.max - X.min) / iw;
          s += column(d.x0 + pad, d.x1 - pad, d.y, cls, d.title, 1.5);
        }
      } else if (mk.type === 'cols') {
        for (const d of mk.data) s += column(d.x - mk.width / 2, d.x + mk.width / 2, d.y, d.cls || cls, d.title, 4);
      } else if (mk.type === 'line') {
        let p = '';
        for (let i = 0; i < mk.data.length; i++) p += (i ? 'L' : 'M') + r1(fx(mk.data[i][0])) + ',' + r1(fy(mk.data[i][1]));
        s += '<path class="line ' + cls + (mk.dash ? ' dash' : '') + '" d="' + p + '"/>';
      } else if (mk.type === 'dots') {
        for (const d of mk.data)
          s += '<circle class="dot ' + cls + '" cx="' + r1(fx(d.x)) + '" cy="' + r1(fy(d.y)) + '" r="4">' +
            (d.title ? '<title>' + esc(d.title) + '</title>' : '') + '</circle>';
      } else if (mk.type === 'hrule') {
        const yy = r1(fy(mk.y));
        s += '<line class="rule ' + cls + (mk.dash ? ' dash' : '') + '" x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + yy + '" y2="' + yy + '"/>';
        if (mk.label) s += '<text class="lab" x="' + (W - m.r - 2) + '" y="' + (yy - 4) + '" text-anchor="end">' + esc(mk.label) + '</text>';
      } else if (mk.type === 'vrule') {
        const xx = r1(fx(mk.x));
        s += '<line class="rule ' + cls + (mk.dash ? ' dash' : '') + '" x1="' + xx + '" x2="' + xx + '" y1="' + m.t + '" y2="' + base + '"/>';
        if (mk.label) {
          const right = xx < m.l + iw * 0.6;
          s += '<text class="lab" x="' + (xx + (right ? 4 : -4)) + '" y="' + (m.t + 9) + '" text-anchor="' + (right ? 'start' : 'end') + '">' + esc(mk.label) + '</text>';
        }
      }
    }
    el.innerHTML = '<svg class="plot" viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="' +
      esc(spec.title || 'chart') + '">' + s + '</svg>';
    if (spec.legend) {
      const lg = h('div', { class: 'legend' });
      for (const item of spec.legend) lg.append(h('span', {}, h('i', { class: item.cls }), item.label));
      el.append(lg);
    }
  }

  function table(el, columns, rows) {
    const old = el.querySelector('details.data');
    const open = old && old.open;
    if (old) old.remove();
    const head = '<tr>' + columns.map(function (c) { return '<th class="num">' + esc(c) + '</th>'; }).join('') + '</tr>';
    const body = rows.map(function (r) {
      return '<tr>' + r.map(function (c) { return '<td class="num">' + esc(c) + '</td>'; }).join('') + '</tr>';
    }).join('');
    const d = h('details', { class: 'data' }, h('summary', { text: 'Show the numbers' }), h('table', { html: head + body }));
    d.open = !!open;
    el.append(d);
  }

  /* controls */
  function range(box, label, min, max, step, value, digits) {
    const input = h('input', { type: 'range', min: min, max: max, step: step, value: value });
    const out = h('output', { text: (+value).toFixed(digits || 0) });
    box.append(h('label', {}, label, input, out));
    input.addEventListener('input', function () { out.textContent = (+input.value).toFixed(digits || 0); });
    return input;
  }
  function select(box, label, options) {
    const sel = h('select');
    for (const o of options) sel.append(h('option', { value: o[0], text: o[1] }));
    box.append(h('label', {}, label, sel));
    return sel;
  }
  function button(box, label) {
    const b = h('button', { type: 'button', text: label });
    box.append(b);
    return b;
  }
  function check(box, label) {
    const c = h('input', { type: 'checkbox' });
    box.append(h('label', {}, c, label));
    return c;
  }
  function readout(el, items) {
    el.innerHTML = items.map(function (it) {
      return '<div><dt>' + esc(it[0]) + '</dt><dd>' + esc(it[1]) + '</dd></div>';
    }).join('');
  }
  function verdict(el, state, html) {
    el.dataset.state = state;
    el.innerHTML = html;
  }

  window.Plot = { isDark, h, paint, stack, panel, rampKey, fmt, chart, table, range, select, button, check, readout, verdict };
})();
