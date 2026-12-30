// The arithmetic of the picture view, with no window code, so that Node can run it.
// A view is {z, ox, oy}: z device pixels of the monitor for one picture pixel (1 is 100%), and
// the device position of the picture's top left corner. Everything here is in device pixels.
(function (root) {
  "use strict";
  const MIN = 0.1;
  const MAX = 16;
  const STEP = 1.25;

  // 10% is the lowest zoom, except for a picture that needs less to fit in the window.
  function clamp(z, lowest = MIN) {
    return Math.min(MAX, Math.max(lowest, z));
  }

  // The picture centred in the view at zoom z.
  function centred(z, img, size) {
    return { z, ox: (size.w - img.w * z) / 2, oy: (size.h - img.h * z) / 2 };
  }

  function fit(img, size) {
    return centred(Math.min(MAX, size.w / img.w, size.h / img.h), img, size);
  }

  function hundred(img, size) {
    return centred(1, img, size);
  }

  // Zoom to z around the device point (cx, cy): the picture point under it stays under it.
  function zoomAt(view, z, cx, cy) {
    const next = clamp(z, Math.min(MIN, view.z));
    const k = next / view.z;
    return { z: next, ox: cx - (cx - view.ox) * k, oy: cy - (cy - view.oy) * k };
  }

  function wheelZoom(view, deltaY, cx, cy) {
    return zoomAt(view, view.z * Math.exp(-deltaY * 0.0015), cx, cy);
  }

  function stepZoom(view, direction, size) {
    return zoomAt(view, direction > 0 ? view.z * STEP : view.z / STEP, size.w / 2, size.h / 2);
  }

  function pan(view, dx, dy) {
    return { z: view.z, ox: view.ox + dx, oy: view.oy + dy };
  }

  function toScreen(view, x, y) {
    return { x: x * view.z + view.ox, y: y * view.z + view.oy };
  }

  function toPicture(view, x, y) {
    return { x: (x - view.ox) / view.z, y: (y - view.oy) / view.z };
  }

  // The part of the picture in view, in whole picture pixels, and where it lands on the screen.
  // The source corners are whole pixels, so pixels stay square and are never blended; the
  // destination is exact, so a mark at toScreen() and the pixel under it agree.
  function visible(view, img, size) {
    const a = toPicture(view, 0, 0);
    const b = toPicture(view, size.w, size.h);
    const sx = Math.max(0, Math.floor(a.x));
    const sy = Math.max(0, Math.floor(a.y));
    const ex = Math.min(img.w, Math.ceil(b.x));
    const ey = Math.min(img.h, Math.ceil(b.y));
    if (ex <= sx || ey <= sy) return null;
    const d = toScreen(view, sx, sy);
    return { sx, sy, sw: ex - sx, sh: ey - sy, dx: d.x, dy: d.y, dw: (ex - sx) * view.z, dh: (ey - sy) * view.z };
  }

  const api = { MIN, MAX, clamp, fit, hundred, zoomAt, wheelZoom, stepZoom, pan, toScreen, toPicture, visible };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Zoom = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
