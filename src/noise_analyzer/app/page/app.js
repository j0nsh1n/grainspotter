(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas");
  const ctx = canvas.getContext("2d");
  const sizeNow = { w: 1, h: 1 };

  let state = null; // the last snapshot of the session
  let bitmap = null;
  let img = { w: 1, h: 1 };
  let pictureNote = null; // stays with the bitmap, also after a cancel
  let undrawable = false; // the browser could not decode the display copy
  let pictureUrl = null;
  let viewUrl = null;
  let readings = null; // the view of the report: groups of rows
  let selected = null;
  let tf = { z: 1, ox: 0, oy: 0 };
  let fitted = true;
  let dpr = 1;
  let frame = 0;
  let override = null; // a message of the last action, until the next snapshot
  let paintedRun = 0;

  function api() {
    return window.pywebview.api;
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  // ---- the picture ----

  function draw() {
    frame = 0;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!bitmap) return;
    const r = Zoom.visible(tf, img, sizeNow);
    if (r) {
      ctx.imageSmoothingEnabled = tf.z < 1;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(bitmap, r.sx, r.sy, r.sw, r.sh, r.dx, r.dy, r.dw, r.dh);
    }
    const marks = selectedRow() && selectedRow().marks;
    if (marks) drawMarks(marks);
    $("zoom-label").textContent = Math.round(tf.z * 100) + "%";
    if (state && paintedRun !== state.run) {
      const run = state.run;
      paintedRun = run;
      requestAnimationFrame(() => requestAnimationFrame(() => api().painted(run)));
    }
  }

  function inView(x, y, w, h) {
    return x + w >= 0 && y + h >= 0 && x <= sizeNow.w && y <= sizeNow.h;
  }

  function outline(path) {
    ctx.setLineDash([]);
    ctx.lineWidth = 4 * dpr;
    ctx.strokeStyle = css("--casing");
    path();
    ctx.lineWidth = 2 * dpr;
    ctx.strokeStyle = css("--mark");
    path();
  }

  function hatch() {
    const tile = document.createElement("canvas");
    tile.width = tile.height = 8 * dpr;
    const t = tile.getContext("2d");
    t.strokeStyle = "rgb(" + css("--noise") + ")";
    t.lineWidth = dpr;
    t.beginPath();
    t.moveTo(0, tile.height);
    t.lineTo(tile.width, 0);
    t.stroke();
    return ctx.createPattern(tile, "repeat");
  }

  function drawMarks(marks) {
    const z = tf.z;
    if (marks.kind === "squares") {
      for (const s of marks.items) {
        const p = Zoom.toScreen(tf, s.x, s.y);
        if (!inView(p.x, p.y, s.w * z, s.h * z)) continue;
        ctx.fillStyle = "rgba(255, 159, 26, 0.12)";
        ctx.fillRect(p.x, p.y, s.w * z, s.h * z);
        outline(() => {
          ctx.setLineDash([8 * dpr, 6 * dpr]);
          ctx.strokeRect(p.x, p.y, s.w * z, s.h * z);
        });
      }
    } else if (marks.kind === "pixels") {
      const r = Math.max(7 * dpr, 0.75 * z + 3 * dpr);
      for (const m of marks.items) {
        const p = Zoom.toScreen(tf, m.x, m.y);
        if (!inView(p.x - r, p.y - r, 2 * r, 2 * r)) continue;
        outline(() => {
          ctx.beginPath();
          if (m.round) ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
          else ctx.rect(p.x - r, p.y - r, 2 * r, 2 * r);
          ctx.stroke();
        });
      }
    } else if (marks.kind === "lines") {
      for (const l of marks.items) {
        const a = Zoom.toScreen(tf, l.x1, l.y1);
        const b = Zoom.toScreen(tf, l.x2, l.y2);
        if (!inView(Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(a.x - b.x), Math.abs(a.y - b.y))) continue;
        outline(() => {
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        });
      }
    } else if (marks.kind === "map") {
      const pattern = hatch();
      const rgb = css("--noise");
      for (const c of marks.items) {
        const p = Zoom.toScreen(tf, c.x, c.y);
        if (!inView(p.x, p.y, c.w * z, c.h * z)) continue;
        ctx.fillStyle = c.hatched ? pattern : "rgba(" + rgb + ", " + (0.12 + 0.6 * c.level) + ")";
        ctx.fillRect(p.x, p.y, c.w * z, c.h * z);
      }
    }
  }

  function legendLines(marks) {
    if (!marks) return [];
    if (marks.kind === "squares") return [marks.label];
    if (marks.kind === "pixels") {
      return [marks.note, marks.legend].filter(Boolean);
    }
    if (marks.kind === "lines") return [marks.note].filter(Boolean);
    return marks.legend;
  }

  function resize() {
    dpr = window.devicePixelRatio || 1;
    const box = $("stage").getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(box.width * dpr));
    canvas.height = Math.max(1, Math.round(box.height * dpr));
    sizeNow.w = canvas.width;
    sizeNow.h = canvas.height;
    if (bitmap && fitted) tf = Zoom.fit(img, sizeNow);
    schedule();
  }

  function setView(next, isFit) {
    tf = next;
    fitted = isFit === true;
    schedule();
  }

  // ---- the list ----

  function selectedRow() {
    if (!readings || !selected) return null;
    for (const g of readings.groups) for (const r of g.rows) if (r.id === selected) return r;
    return null;
  }

  function renderList() {
    const list = $("list");
    list.replaceChildren();
    if (!readings) return;
    for (const g of readings.groups) {
      if (g.title) {
        const h = document.createElement("h2");
        h.textContent = g.title;
        list.append(h);
      }
      for (const r of g.rows) list.append(rowButton(r));
    }
    renderSelection();
  }

  function rowButton(r) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "row";
    b.dataset.id = r.id;
    b.setAttribute("aria-pressed", "false");
    const title = document.createElement("span");
    title.className = "title";
    title.textContent = r.title;
    const word = document.createElement("span");
    word.className = "word tone-" + r.tone;
    word.textContent = (r.sign ? r.sign + " " : "") + r.word;
    const value = document.createElement("span");
    value.className = "value";
    value.textContent = r.value;
    b.append(title, word, value);
    if (r.warnings.length) {
      const ul = document.createElement("ul");
      ul.className = "warnings";
      for (const w of r.warnings) {
        const li = document.createElement("li");
        li.textContent = (w.kind === "wrong" ? "May be wrong: " : "Could hide something: ") + w.text;
        ul.append(li);
      }
      b.append(ul);
    }
    b.addEventListener("click", () => {
      selected = selected === r.id ? null : r.id;
      renderSelection();
      schedule();
    });
    return b;
  }

  function renderSelection() {
    for (const b of $("list").querySelectorAll(".row")) {
      b.setAttribute("aria-pressed", String(b.dataset.id === selected));
    }
    const row = selectedRow();
    $("sentence").textContent = row ? row.sentence : "";
    const lines = legendLines(row && row.marks);
    const legend = $("legend");
    legend.hidden = lines.length === 0;
    legend.replaceChildren(
      ...lines.map((t) => {
        const p = document.createElement("p");
        p.textContent = t;
        return p;
      })
    );
  }

  function renderState() {
    const s = state;
    const reading = s.state === "reading";
    $("add-true").disabled = s.state === "empty" || !s.name;
    $("save").disabled = s.state !== "done";
    $("aligned").checked = s.aligned;
    $("cancel").hidden = !reading;
    const text = override || (s.state === "done" ? "" : s.message);
    $("status-text").textContent = text;
    $("status").hidden = !text && !reading;
    const names = s.name ? s.name + (s.reference_name ? " against " + s.reference_name : "") : "";
    document.title = names ? names + " - Grainspotter" : "Grainspotter";
    const overlay = $("overlay-text");
    if (bitmap) overlay.textContent = "";
    else if (undrawable) overlay.textContent = "The window cannot draw this picture. It is still measured.";
    else overlay.textContent = reading ? "Opening the picture..." : s.message;
    const notes = [];
    if (pictureNote) notes.push(pictureNote);
    if (readings) notes.push(...readings.notes);
    $("notes").textContent = notes.join(" ");
  }

  // ---- what Python tells ----

  async function loadPicture(run, picture) {
    const options = { imageOrientation: "none", colorSpaceConversion: "none" };
    let decoded = null;
    try {
      decoded = await createImageBitmap(await (await fetch(picture.url)).blob(), options);
    } catch (error) {
      console.error(error);
    }
    if (state.run !== run) {
      if (decoded) decoded.close();
      return;
    }
    if (!decoded) {
      undrawable = true;
      renderState();
      return;
    }
    bitmap = decoded;
    pictureNote = picture.note;
    img = { w: decoded.width, h: decoded.height };
    tf = Zoom.fit(img, sizeNow);
    fitted = true;
    renderState();
    schedule();
  }

  async function loadReadings(run, url) {
    const loaded = await (await fetch(url)).json();
    if (!state || state.run !== run) return;
    readings = loaded;
    renderList();
    renderState();
  }

  async function update(next) {
    if (state && next.step < state.step) return;
    if (!state || next.run !== state.run) {
      if (bitmap) bitmap.close();
      bitmap = readings = selected = pictureUrl = pictureNote = viewUrl = null;
      override = null;
      undrawable = false;
      renderList();
    }
    state = next;
    renderState();
    schedule();
    const jobs = [];
    if (next.picture && next.picture.url !== pictureUrl) {
      pictureUrl = next.picture.url;
      jobs.push(loadPicture(next.run, next.picture));
    }
    if (next.view && next.view !== viewUrl) {
      viewUrl = next.view;
      jobs.push(loadReadings(next.run, next.view));
    }
    await Promise.all(jobs);
  }

  async function act(call) {
    const result = await call();
    if (result && result.message) say(result.message);
  }

  function say(text) {
    override = text;
    renderState();
  }

  // ---- input ----

  function devicePoint(e) {
    const box = canvas.getBoundingClientRect();
    return { x: (e.clientX - box.left) * dpr, y: (e.clientY - box.top) * dpr };
  }

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (!bitmap) return;
      const p = devicePoint(e);
      const delta = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
      setView(Zoom.wheelZoom(tf, delta, p.x, p.y));
    },
    { passive: false }
  );

  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (!bitmap) return;
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add("dragging");
    drag = { x: e.clientX, y: e.clientY };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    setView(Zoom.pan(tf, (e.clientX - drag.x) * dpr, (e.clientY - drag.y) * dpr));
    drag = { x: e.clientX, y: e.clientY };
  });
  const endDrag = () => {
    drag = null;
    canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  document.addEventListener("keydown", (e) => {
    if (!bitmap || e.ctrlKey || e.metaKey || e.altKey || e.target.type === "checkbox") return;
    const move = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (e.key === "+" || e.key === "=") setView(Zoom.stepZoom(tf, 1, sizeNow));
    else if (e.key === "-") setView(Zoom.stepZoom(tf, -1, sizeNow));
    else if (e.key === "0") setView(Zoom.fit(img, sizeNow), true);
    else if (e.key === "1") setView(Zoom.hundred(img, sizeNow));
    else if (move && e.target === canvas) setView(Zoom.pan(tf, move[0] * sizeNow.w * 0.1, move[1] * sizeNow.h * 0.1));
    else return;
    e.preventDefault();
  });

  const stage = $("stage");
  for (const name of ["dragenter", "dragover"]) {
    stage.addEventListener(name, (e) => {
      e.preventDefault();
      stage.classList.add("dropping");
    });
  }
  for (const name of ["dragleave", "drop"]) {
    stage.addEventListener(name, (e) => {
      e.preventDefault();
      stage.classList.remove("dropping");
    });
  }

  $("open").addEventListener("click", () => act(() => api().open_picture()));
  $("add-true").addEventListener("click", () => act(() => api().add_true_picture()));
  $("aligned").addEventListener("change", (e) => api().set_aligned(e.target.checked));
  $("cancel").addEventListener("click", () => api().cancel());
  $("save").addEventListener("click", () => act(() => api().save_report()));
  $("fit").addEventListener("click", () => bitmap && setView(Zoom.fit(img, sizeNow), true));
  $("hundred").addEventListener("click", () => bitmap && setView(Zoom.hundred(img, sizeNow)));

  new ResizeObserver(resize).observe(stage);
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", schedule);
  window.addEventListener("resize", resize);
  window.grainspotter = { update, say };
  window.addEventListener("pywebviewready", async () => update(await api().state()));
  resize();
})();
