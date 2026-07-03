"""Pore-tab frontend assets: the Select/Brush/Erase/Crop tool JS, the toolbar
HTML, the results-table scroll/highlight JS, and the re-segment confirm guard.

These are pore-specific (the particle tab ships its own PART_* equivalents); they
live here only to keep app.py focused on layout + wiring. Moved verbatim from
pore/app.py — no behavior change.
"""

# Client-side: scroll the virtualised Results table to the clicked pore's row and
# tint THAT ACTUAL row yellow (not a floating overlay) — matching the bright-yellow
# pore highlight in the image. Gradio virtualises the table (only ~35 rows live in
# the DOM at once, recycled on scroll), and it exposes no Python API to select a
# row, so we: (1) approx-scroll by row fraction to bring the target into the live
# window, then (2) tint the real `.virtual-row` whose leading "#" cell equals the
# target rank, re-applying on every scroll as rows recycle. The sticky header is a
# <th>, never a `.virtual-row`, so clicking the largest pore can't paint the header.
SCROLL_JS = """
(v) => {
  const findVp = () => Array.from(document.querySelectorAll('.virtual-table-viewport'))
      .sort((a, b) => b.scrollHeight - a.scrollHeight)[0];
  const paint = () => {
    const vp = findVp(); const body = vp && vp.querySelector('.virtual-body');
    if (!body) return;
    const tgt = window.__poreTarget;
    body.querySelectorAll('.virtual-row').forEach(r => {
      const c = r.querySelector('.body-cell');
      const hit = tgt && c && c.innerText.trim() === tgt;
      if (hit) { r.style.background = 'rgba(255,221,0,0.6)'; r.dataset.poreHit = '1'; }
      else if (r.dataset.poreHit) { r.style.background = ''; delete r.dataset.poreHit; }
    });
  };
  window.__porePaint = paint;
  const vp = findVp(); if (!vp) return;
  if (!vp.__poreBound) {                       // one scroll listener per viewport
    vp.addEventListener('scroll', () => window.__porePaint && window.__porePaint(),
                        { passive: true });
    vp.__poreBound = true;
  }
  if (!v) { window.__poreTarget = null; paint(); return; }   // cleared on re-run
  const p = String(v).split('|'); const idx = parseInt(p[0]), total = parseInt(p[1]);
  if (isNaN(idx) || isNaN(total) || total <= 0) return;
  // p[2] = the pore's PERMANENT number (its "#" cell). Tint by that — NOT idx+1 — so the
  // highlight tracks the pore by identity and survives any re-sort of the table.
  window.__poreTarget = (p[2] !== undefined && p[2] !== '') ? String(p[2]) : String(idx + 1);
  const range = vp.scrollHeight - vp.clientHeight;
  vp.scrollTop = Math.max(0, Math.min(range,
      (idx + 0.5) / total * vp.scrollHeight - vp.clientHeight / 2));
  // Paint now and again after the virtualiser re-renders the post-scroll window.
  paint(); requestAnimationFrame(paint);
  setTimeout(paint, 60); setTimeout(paint, 180);
}
"""

# Unified working-image tools. A single transparent <canvas> is overlaid on the FIRST
# image (#result_view) and a tool toggle (Select / Brush / Erase / Crop) decides what the
# pointer does there — replacing the separate brush canvas and crop accordion:
#   Select  canvas ignores the pointer (pointer-events:none) so clicks pass through to the
#           Gradio image → highlight/select a pore. The canvas only draws pending green.
#   Brush   paint a missed pore into the green add-layer (source-over).
#   Erase   subtract from the green add-layer (destination-out) — wipes paint, no new colour.
#   Crop    canvas shows the WHOLE frame (from the hidden #crop_src) and a drag-box; on
#           release the box → full-frame px → #crop_coords + #crop_btn bridge (do_crop).
# The green add-layer is committed to the ROI manager via ✓ Add (the #brush_add /
# #brush_commit_btn bridge → do_add). The server signals the canvas after each event:
# refreshBg(true) on a re-segment (resize+wipe green), afterCommit() after ✓ Add (clear
# green). Highlight/select redraws #result_view underneath the transparent canvas, so the
# canvas needs no sync for it. Undo/redo operate on the green layer only.
TOOLS_JS = r"""
() => {
  if (window.__toolsInit) return; window.__toolsInit = true;
  const ed = window.brush = { tool: 'select', size: 24, cur: { x: -1, y: -1, on: false },
    w: 1, h: 1, cv: null, ctx: null, add: null, era: null, undoStack: [], redoStack: [], cap: 30,
    painting: false, drag: null, clip: null, scratch: null, lastPt: null,   // clip = selected-pore erase stencil
    z: 1, ox: 0, oy: 0, panning: false, panLast: null, space: false, editing: false };  // in-place zoom/pan
  ed.add = document.createElement('canvas');                 // the green add-layer (its own res)
  ed.era = document.createElement('canvas');                 // the red erase-layer (carve mask)
  const rvImg = () => document.querySelector('#result_view img');
  const cropImg = () => document.querySelector('#crop_src img');
  // ---- in-place zoom + pan: ONE transform applied to BOTH the <img> and the overlay canvas
  // so they move as one. cc() maps the pointer via the canvas's live bounding rect, so the
  // brush/select/crop pixel math needs no zoom awareness — the transformed rect is read directly.
  function viewRect() { const img = rvImg(); const p = img && img.parentElement;
    return p ? p.getBoundingClientRect() : null; }   // the stable (un-transformed) viewport box
  function applyTransform() { const t = 'translate(' + ed.ox + 'px,' + ed.oy + 'px) scale(' + ed.z + ')';
    const img = rvImg(); if (img) { img.style.transformOrigin = '0 0'; img.style.transform = t; }
    if (ed.cv) { ed.cv.style.transformOrigin = '0 0'; ed.cv.style.transform = t; } }
  function clampPan() { const r = viewRect(); if (!r) return;
    ed.ox = Math.min(0, Math.max(r.width * (1 - ed.z), ed.ox));     // keep the image covering the frame
    ed.oy = Math.min(0, Math.max(r.height * (1 - ed.z), ed.oy)); }
  function zoomAt(factor, cx, cy) { const r = viewRect(); if (!r) return;
    const nz = Math.min(8, Math.max(1, ed.z * factor)); if (nz === ed.z) return;
    const u = cx - r.left, v = cy - r.top;                          // cursor in viewport space
    const ax = (u - ed.ox) / ed.z, ay = (v - ed.oy) / ed.z;         // content point under the cursor
    ed.ox = u - ax * nz; ed.oy = v - ay * nz; ed.z = nz;            // keep that point fixed
    clampPan(); applyTransform(); }
  ed.resetZoom = () => { ed.z = 1; ed.ox = 0; ed.oy = 0; applyTransform(); };
  function bindZoom(parent) { if (parent.__zoomBound) return; parent.__zoomBound = true;
    parent.style.overflow = 'hidden';                              // clip the zoomed image
    parent.addEventListener('wheel', (e) => { if (!rvImg()) return; e.preventDefault();
      zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY); }, { passive: false, capture: true });
    // Pan = middle-drag OR Space+left-drag. Capture-phase so it pre-empts the canvas paint
    // handlers (which stopPropagation in non-Select tools); stopPropagation here keeps a
    // Space+left-drag from painting.
    parent.addEventListener('mousedown', (e) => {
      if (!(e.button === 1 || (e.button === 0 && ed.space)) || !rvImg()) return;
      e.preventDefault(); e.stopPropagation(); ed.panning = true; ed.lastPt = null; ed.panLast = { x: e.clientX, y: e.clientY }; }, true);
    parent.addEventListener('dblclick', (e) => { e.preventDefault(); ed.resetZoom(); }, true);
    // Clicking Gradio's fullscreen button resizes the frame; reset zoom so fullscreen opens at fit.
    parent.addEventListener('click', (e) => { const b = e.target.closest && e.target.closest('button');
      if (b && /full[\s-]*screen/i.test(b.getAttribute('aria-label') || '')) setTimeout(ed.resetZoom, 0); }, true);
    if (window.ResizeObserver) new ResizeObserver(() => { clampPan(); applyTransform(); }).observe(parent);
  }
  // Keep one transparent canvas overlaid on the result image, tracking its box via 100%/100%.
  function ensureCanvas() {
    const img = rvImg(); if (!img) return false;
    if (!ed.cv) { ed.cv = document.createElement('canvas');
      ed.cv.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;'
        + 'pointer-events:none;cursor:none;z-index:5;'; ed.ctx = ed.cv.getContext('2d');
      bindCanvas(); }
    const parent = img.parentElement;
    if (parent && ed.cv.parentElement !== parent) { parent.style.position = 'relative'; parent.appendChild(ed.cv); bindZoom(parent); }
    applyTransform();                          // a re-rendered <img> loses its style → re-apply
    return true;
  }
  function layerSize() { const img = rvImg();        // the segmentation frame natural size
    return img && img.naturalWidth ? [img.naturalWidth, img.naturalHeight] : [ed.w, ed.h]; }
  function setCanvasRes() { if (!ed.cv) return;      // crop shows the whole frame; else the seg frame
    if (ed.tool === 'crop') { const ci = cropImg();
      if (ci && ci.naturalWidth) { ed.cv.width = ci.naturalWidth; ed.cv.height = ci.naturalHeight; } }
    else { ed.cv.width = ed.w; ed.cv.height = ed.h; } }
  function syncSize(wipe) { const sz = layerSize(), nw = sz[0], nh = sz[1];
    if (nw !== ed.w || nh !== ed.h) { ed.w = nw; ed.h = nh; ed.add.width = nw; ed.add.height = nh;
      ed.era.width = nw; ed.era.height = nh; wipe = true; }
    if (wipe) { ed.add.getContext('2d').clearRect(0, 0, ed.w, ed.h);
      ed.era.getContext('2d').clearRect(0, 0, ed.w, ed.h); ed.undoStack.length = 0; ed.redoStack.length = 0; }
    setCanvasRes(); }
  function tint(src, css) { const t = document.createElement('canvas'); t.width = src.width; t.height = src.height;
    const tc = t.getContext('2d'); tc.drawImage(src, 0, 0); tc.globalCompositeOperation = 'source-in';
    tc.fillStyle = css; tc.fillRect(0, 0, t.width, t.height); return t; }
  function draw() {
    if (!ed.cv) return; const cv = ed.cv, ctx = ed.ctx; ctx.clearRect(0, 0, cv.width, cv.height);
    if (ed.tool === 'crop') {
      const ci = cropImg(); if (ci && ci.naturalWidth) ctx.drawImage(ci, 0, 0, cv.width, cv.height);
      if (ed.drag) { const d = ed.drag, x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1),
          w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
        ctx.fillStyle = 'rgba(60,160,255,0.18)'; ctx.fillRect(x, y, w, h);
        ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.strokeStyle = '#39f';
        ctx.strokeRect(x, y, w, h); ctx.setLineDash([]); }
    } else {                                       // result shows underneath; green = add, cyan = carve
      ctx.drawImage(tint(ed.add, 'rgba(40,235,90,0.55)'), 0, 0, cv.width, cv.height);
      ctx.drawImage(tint(ed.era, 'rgba(0,200,255,0.60)'), 0, 0, cv.width, cv.height);
    }
    if (ed.cur.on && (ed.tool === 'brush' || ed.tool === 'erase')) {
      const col = ed.tool === 'erase' ? 'rgba(255,45,45,1)' : 'rgba(40,235,90,1)';
      ctx.beginPath(); ctx.arc(ed.cur.x, ed.cur.y, ed.size, 0, 6.283);
      ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(0,0,0,0.8)'; ctx.stroke();
      ctx.lineWidth = 1.5; ctx.strokeStyle = col; ctx.stroke(); }
  }
  ed.draw = draw;
  const cc = (e) => { const cv = ed.cv, r = cv.getBoundingClientRect();
    return [(e.clientX - r.left) * (cv.width / r.width), (e.clientY - r.top) * (cv.height / r.height)]; };
  // ---- per-stroke undo/redo over BOTH layers (green add + red erase), compact PNG data-URLs ----
  function snap() { return [ed.add.toDataURL('image/png'), ed.era.toDataURL('image/png')]; }
  function pushUndo() { ed.undoStack.push(snap()); if (ed.undoStack.length > ed.cap) ed.undoStack.shift(); }
  function loadLayer(canvas, url, cb) { const c = canvas.getContext('2d');
    c.clearRect(0, 0, canvas.width, canvas.height);
    if (!url) { cb(); return; } const im = new Image(); im.onload = () => { c.drawImage(im, 0, 0); cb(); }; im.src = url; }
  function loadSnap(s, cb) { loadLayer(ed.add, s[0], () => loadLayer(ed.era, s[1], cb)); }
  function layerPainted(cv) { const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
    for (let i = 3; i < d.length; i += 4) { if (d[i]) return true; } return false; }
  function painted() { return layerPainted(ed.add) || layerPainted(ed.era); }
  function updateButtons() {
    const u = document.getElementById('brush_undo'), r = document.getElementById('brush_redo');
    if (u) { u.disabled = !ed.undoStack.length; u.style.opacity = ed.undoStack.length ? 1 : 0.5; }
    if (r) { r.disabled = !ed.redoStack.length; r.style.opacity = ed.redoStack.length ? 1 : 0.5; }
    // elem_id sits on the <button> itself in this Gradio build, so '#add_btn button'
    // (a descendant) finds nothing and the Add button would never un-disable after a
    // brush. Fall back to the id directly, mirroring clickBtn()'s defensive lookup.
    const ab = document.querySelector('#add_btn button') || document.getElementById('add_btn');
    if (ab) ab.disabled = !painted();
  }
  ed.undo = () => { if (!ed.undoStack.length) return; ed.redoStack.push(snap());
    loadSnap(ed.undoStack.pop(), () => { draw(); updateButtons(); }); };
  ed.redo = () => { if (!ed.redoStack.length) return; ed.undoStack.push(snap());
    loadSnap(ed.redoStack.pop(), () => { draw(); updateButtons(); }); };
  function beginStroke() { ed.painting = true; ed.redoStack.length = 0; pushUndo(); updateButtons(); }
  function eraseLimitOn() { const c = document.querySelector('#erase_limit input[type="checkbox"]');
    return !!(c && c.checked); }
  // One dab PLUS a round-capped segment back to the previous sample, so a fast drag (whose
  // mousemove events are spaced apart) lays down a continuous band instead of disconnected
  // dots that miss small targets. Honours the ctx's current fillStyle + compositeOperation,
  // so it works identically for the add-layer, the erase-layer and the destination-out wipe.
  function stamp(ctx, x, y) {
    if (ed.lastPt) { ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.lineWidth = ed.size * 2;
      ctx.strokeStyle = ctx.fillStyle; ctx.beginPath();
      ctx.moveTo(ed.lastPt[0], ed.lastPt[1]); ctx.lineTo(x, y); ctx.stroke(); }
    ctx.beginPath(); ctx.arc(x, y, ed.size, 0, 6.283); ctx.fill();
  }
  function paint(x, y) { if (ed.tool !== 'brush' && ed.tool !== 'erase') return;
    if (ed.space || ed.panning) return;                        // Space/middle = pan, not paint
    const limited = ed.tool === 'erase' && eraseLimitOn();
    if (limited && !ed.clip) return;                           // limit on but no pore selected → nothing to carve
    if (!ed.painting) { beginStroke(); ed.lastPt = null; }    // first paint of a drag → snapshot for undo
    // Brush MARKS the green add-layer; Erase MARKS the red erase-layer (a carve mask that
    // shrinks/splits committed pores on ✓ Apply) AND wipes any pending green underneath it.
    if (ed.tool === 'brush') {
      const a = ed.add.getContext('2d'); a.globalCompositeOperation = 'source-over';
      a.fillStyle = '#fff'; stamp(a, x, y);
    } else {
      const e = ed.era.getContext('2d');
      if (limited) {                                           // clip the dab to the selected pore's footprint
        const t = ed.scratch || (ed.scratch = document.createElement('canvas'));
        if (t.width !== ed.era.width || t.height !== ed.era.height) { t.width = ed.era.width; t.height = ed.era.height; }
        const tc = t.getContext('2d'); tc.clearRect(0, 0, t.width, t.height);
        tc.globalCompositeOperation = 'source-over'; tc.fillStyle = '#fff'; stamp(tc, x, y);
        tc.globalCompositeOperation = 'destination-in'; tc.drawImage(ed.clip, 0, 0, t.width, t.height);
        e.globalCompositeOperation = 'source-over'; e.drawImage(t, 0, 0);
      } else {
        e.globalCompositeOperation = 'source-over'; e.fillStyle = '#fff'; stamp(e, x, y);
      }
      const g = ed.add.getContext('2d'); g.globalCompositeOperation = 'destination-out';
      stamp(g, x, y); g.globalCompositeOperation = 'source-over';
    }
    ed.lastPt = [x, y];
    draw(); updateButtons(); }
  ed.clearStrokes = () => { if (!painted()) return; pushUndo(); ed.redoStack.length = 0;
    ed.add.getContext('2d').clearRect(0, 0, ed.add.width, ed.add.height);
    ed.era.getContext('2d').clearRect(0, 0, ed.era.width, ed.era.height); draw(); updateButtons(); };
  function bindCanvas() { const cv = ed.cv;
    // In Brush/Erase/Crop the canvas is the pointer target (pointer-events:auto), but the
    // click still BUBBLES to Gradio's image container, whose .select fires pick/highlight —
    // so a brush stroke also highlighted a pore. Swallow the bubbling for every tool except
    // Select (where the canvas is pointer-events:none and clicks pass through by design).
    ['click', 'mousedown', 'mouseup', 'pointerdown', 'pointerup'].forEach((t) =>
      cv.addEventListener(t, (e) => { if (ed.tool !== 'select') e.stopPropagation(); }));
    cv.addEventListener('mousemove', (e) => { if (ed.panning || ed.space) return;   // panning, not painting
      const p = cc(e); ed.cur.x = p[0]; ed.cur.y = p[1]; ed.cur.on = true;
      if (ed.tool === 'crop') { if (ed.drag) { ed.drag.x1 = p[0]; ed.drag.y1 = p[1]; } draw(); }
      else if ((e.buttons & 1) && (ed.tool === 'brush' || ed.tool === 'erase')) paint(p[0], p[1]); else draw(); });
    cv.addEventListener('mousedown', (e) => { if (e.button !== 0) return; const p = cc(e);
      if (ed.tool === 'crop') { ed.drag = { x0: p[0], y0: p[1], x1: p[0], y1: p[1] }; }
      else if (ed.tool === 'brush' || ed.tool === 'erase') paint(p[0], p[1]); });
    cv.addEventListener('mouseup', () => { if (ed.tool !== 'crop' || !ed.drag) return;
      const d = ed.drag; ed.drag = null; draw();
      const x0 = Math.round(Math.min(d.x0, d.x1)), y0 = Math.round(Math.min(d.y0, d.y1)),
            x1 = Math.round(Math.max(d.x0, d.x1)), y1 = Math.round(Math.max(d.y0, d.y1));
      if (x1 - x0 < 8 || y1 - y0 < 8) return;
      const ta = document.querySelector('#crop_coords textarea');
      if (ta) { ta.value = x0 + ',' + y0 + ',' + x1 + ',' + y1; ta.dispatchEvent(new Event('input', { bubbles: true })); }
      const b = document.querySelector('#crop_btn button') || document.querySelector('#crop_btn'); if (b) b.click(); });
    cv.addEventListener('mouseenter', () => { ed.cur.on = true; });
    cv.addEventListener('mouseleave', () => { ed.cur.on = false; ed.drag = null; ed.lastPt = null; draw(); });
    // Wheel-zoom + pan are bound on the image's parent (bindZoom), not here, so they work in
    // every tool regardless of the canvas's pointer-events. Brush size is keyboard-only ([ / ]).
  }
  // Brush size is adjusted only via the [ / ] keys (and shown in the toolbar readout).
  function setSize(s) { ed.size = Math.max(2, Math.min(150, s));
    const sl = document.getElementById('brush_size'); if (sl && +sl.value !== ed.size) sl.value = ed.size;
    const v = document.getElementById('brush_size_val'); if (v) v.textContent = ed.size; draw(); }
  ed.setSize = setSize;
  // ---- tool switching ----
  ed.setTool = (t) => { ed.tool = t;
    if (ed.cv) { ed.cv.style.pointerEvents = (t === 'select') ? 'none' : 'auto';
      ed.cv.style.cursor = (t === 'crop') ? 'crosshair' : 'none'; }
    for (const id of ['tool_select', 'tool_brush', 'tool_erase', 'tool_crop']) {
      const b = document.getElementById(id); if (b) b.classList.toggle('tool-on', id === 'tool_' + t); }
    setCanvasRes(); draw(); };
  const typing = () => { const t = document.activeElement; return t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA'); };
  window.addEventListener('keydown', (e) => { if (typing()) return; const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); e.shiftKey ? ed.redo() : ed.undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === 'y') { e.preventDefault(); ed.redo(); return; }
    if (k === ' ' || e.code === 'Space') { ed.space = true; e.preventDefault(); return; }  // hold = pan
    if (k === 'escape' || k === 'v' || k === 's') { ed.setTool('select'); }
    else if (k === 'b') { ed.setTool('brush'); } else if (k === 'e') { ed.setTool('erase'); }
    else if (k === 'c') { ed.setTool('crop'); }
    else if (k === '0') { ed.resetZoom(); }                  // reset the in-place zoom to fit
    else if (k === '[') { setSize(ed.size - 3); }
    else if (k === ']') { setSize(ed.size + 3); }
    else if (k === 'enter') { ed.commit(); } });
  window.addEventListener('keyup', (e) => { if (e.key === ' ' || e.code === 'Space') ed.space = false; });
  // Space-hold arms panning; the keyup that disarms it is delivered to `window`. If focus leaves
  // the window mid-pan (alt-tab, a native drag, devtools, dragging the cursor out of the window),
  // that keyup never arrives and pan mode would stick "on" forever. Clear the pan/key state on
  // any focus loss so a stuck Space self-heals.
  const releasePan = () => { ed.space = false; ed.panning = false; ed.panLast = null; };
  window.addEventListener('blur', releasePan);
  document.addEventListener('visibilitychange', () => { if (document.hidden) releasePan(); });
  window.addEventListener('mousemove', (e) => { if (!ed.panning) return;   // drag-pan tracking
    ed.ox += e.clientX - ed.panLast.x; ed.oy += e.clientY - ed.panLast.y;
    ed.panLast = { x: e.clientX, y: e.clientY }; clampPan(); applyTransform(); });
  // Capture phase: in Brush/Erase/Crop the canvas stops mouseup from bubbling (so a stroke
  // doesn't also pick a pore), which would strand ed.panning=true and leave the view stuck
  // panning after a Space-drag. Capturing runs before the canvas can swallow the event.
  window.addEventListener('mouseup', () => { ed.painting = false; ed.panning = false; ed.lastPt = null; }, true);
  // ---- bridges to the server ----
  const setTb = (id, v) => { const ta = document.querySelector('#' + id + ' textarea');
    if (ta) { ta.value = v; ta.dispatchEvent(new Event('input', { bubbles: true })); } };
  const clickBtn = (id) => { const b = document.querySelector('#' + id + ' button') || document.querySelector('#' + id); if (b) b.click(); };
  ed._doCommit = () => {                                       // ✓ Apply: push BOTH layers, one round-trip
    setTb('brush_add', ed.add.toDataURL('image/png'));
    setTb('brush_erase', ed.era.toDataURL('image/png')); clickBtn('brush_commit_btn'); };
  // Edits freeze into pins/kills the instant they're applied and detection controls never lock,
  // so a commit just pushes the layers — no first-edit prompt, no "start editing" gate.
  ed.commit = () => { if (!painted()) return; ed._doCommit(); };
  ed.fullFrame = () => clickBtn('crop_reset_btn');   // reset crop via the hidden bridge button
  // The selected pore's footprint mask → the erase clip stencil (empty url clears it).
  ed.setClip = (url) => { if (!url) { ed.clip = null; return; }
    const im = new Image(); im.onload = () => { const c = document.createElement('canvas');
      c.width = im.naturalWidth || ed.w; c.height = im.naturalHeight || ed.h;
      c.getContext('2d').drawImage(im, 0, 0); ed.clip = c; }; im.src = url; };
  ed.afterCommit = () => { ed.add.getContext('2d').clearRect(0, 0, ed.add.width, ed.add.height);
    ed.era.getContext('2d').clearRect(0, 0, ed.era.width, ed.era.height);
    ed.undoStack.length = 0; ed.redoStack.length = 0; draw(); updateButtons(); };
  ed.refreshBg = (wipe) => { if (!ensureCanvas()) return; const img = rvImg();
    const apply = () => { syncSize(!!wipe); if (wipe) { ed.resetZoom(); ed.clip = null; } draw(); updateButtons(); };
    if (img && img.complete && img.naturalWidth) apply();
    else if (img) img.addEventListener('load', apply, { once: true }); else apply(); };
  setSize(ed.size);                                  // seed the toolbar size readout
  ensureCanvas(); syncSize(false); ed.setTool('select');
  // Gradio re-renders the result <img> on every value change; re-attach the overlay to it.
  new MutationObserver(() => { ensureCanvas(); }).observe(document.body, { childList: true, subtree: true });
}
"""

# Toolbar over the working image: the Select / Brush / Erase / Crop tool toggle plus
# undo/redo and the brush-size slider. Tool buttons are pure client-side (window.brush);
# the green add-layer and red erase-layer are committed together via the ✓ Apply edits button.
TOOLBAR_HTML = """
<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:2px 0 6px">
  <div style="display:flex;gap:4px">
    <button type="button" id="tool_select" class="tool-btn tool-on"
      onclick="window.brush&&window.brush.setTool('select')">▣ Select</button>
    <button type="button" id="tool_brush" class="tool-btn"
      onclick="window.brush&&window.brush.setTool('brush')">🖌 Brush</button>
    <button type="button" id="tool_erase" class="tool-btn"
      onclick="window.brush&&window.brush.setTool('erase')">🩹 Erase</button>
    <button type="button" id="tool_crop" class="tool-btn"
      onclick="window.brush&&window.brush.setTool('crop')">⛶ Crop</button>
  </div>
  <button type="button" class="tbar-btn" onclick="window.brush&&window.brush.fullFrame()"
    style="padding:5px 10px">⤢ Full frame</button>
  <span style="width:1px;height:22px;background:var(--border-color-primary,#ccc);margin:0 4px"></span>
  <button type="button" class="tbar-btn" id="brush_undo" onclick="window.brush&&window.brush.undo()"
    style="padding:5px 10px;font-weight:600" disabled>↩ Undo</button>
  <button type="button" class="tbar-btn" id="brush_redo" onclick="window.brush&&window.brush.redo()"
    style="padding:5px 10px;font-weight:600" disabled>↪ Redo</button>
  <button type="button" class="tbar-btn" onclick="window.brush&&window.brush.clearStrokes()"
    style="padding:5px 10px">✕ Clear</button>
  <label style="margin-left:6px">Brush size
    <input type="range" id="brush_size" min="2" max="150" value="24"
      oninput="window.brush&&window.brush.setSize(parseInt(this.value)||24)"
      style="vertical-align:middle"></label>
  <b id="brush_size_val">24</b> px
</div>
<div style="opacity:.72;font-size:12.5px;margin-bottom:6px">
  <b>Select</b> click a pore · <b>Brush</b> paint a missed pore (extends a pore it overlaps) ·
  <b>Erase</b> carve a pore's edge / split it (cyan = will be removed; tick
  <i>Limit erase to the selected pore</i> to refine just one) ·
  <b>Crop</b> drag a box (whole frame), <b>⤢ Full frame</b> resets · then <b>✓ Apply edits</b>.
  Zoom: scroll to zoom, drag with middle-mouse or Space to pan, double-click or <b>0</b> to reset.
  Keys: B / E / C / S · drag the slider or <b>[</b> / <b>]</b> = brush size · Ctrl+Z undo.
</div>
"""


# Gradio's Slider commits its number box on BLUR, not Enter — so typing a precise value and
# pressing Enter did nothing, while clicking away "reloaded" unexpectedly. This makes Enter
# blur the field, which triggers Gradio's own commit → the slider's release → preview_run/run
# chain. Scoped to slider number boxes (aria-label "number input for …"), so gr.Number fields
# (Known Distance, × multiplier) keep their own Enter/submit behaviour.
ENTER_COMMIT_JS = r"""
() => {
  if (window.__enterCommit) return; window.__enterCommit = true;
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter') return;
    const t = e.target;
    if (t && t.matches && t.matches('input[aria-label^="number input for"]')) {
      e.preventDefault();
      t.blur();                       // Gradio commits on blur → fires the slider's release
    }
  }, true);
}
"""
