"""Particle-tab frontend assets: scroll/highlight JS, the unified tool-overlay JS,
and the toolbar HTML. Particle-specific (pore ships its own); here to keep app.py
focused on layout + wiring. Moved verbatim from particle/app.py."""

# Scroll the (virtualised) per-particle table to the clicked particle's row and tint it.
# Own globals (__part*) so it never clashes with the pore tab's identical scroll helper.
PART_SCROLL_JS = """
(v) => {
  const findVp = () => Array.from(document.querySelectorAll('.virtual-table-viewport'))
      .sort((a, b) => b.scrollHeight - a.scrollHeight)[0];
  const paint = () => {
    const vp = findVp(); const body = vp && vp.querySelector('.virtual-body');
    if (!body) return;
    const tgt = window.__partTarget;
    body.querySelectorAll('.virtual-row').forEach(r => {
      const c = r.querySelector('.body-cell');
      const hit = tgt && c && c.innerText.trim() === tgt;
      if (hit) { r.style.background = 'rgba(255,221,0,0.6)'; r.dataset.partHit = '1'; }
      else if (r.dataset.partHit) { r.style.background = ''; delete r.dataset.partHit; }
    });
  };
  window.__partPaint = paint;
  const vp = findVp(); if (!vp) return;
  if (!vp.__partBound) {
    vp.addEventListener('scroll', () => window.__partPaint && window.__partPaint(), { passive: true });
    vp.__partBound = true;
  }
  if (!v) { window.__partTarget = null; paint(); return; }
  const p = String(v).split('|'); const idx = parseInt(p[0]), total = parseInt(p[1]);
  if (isNaN(idx) || isNaN(total) || total <= 0) return;
  window.__partTarget = String(idx + 1);
  const range = vp.scrollHeight - vp.clientHeight;
  vp.scrollTop = Math.max(0, Math.min(range, (idx + 0.5) / total * vp.scrollHeight - vp.clientHeight / 2));
  setTimeout(paint, 60); setTimeout(paint, 200);
}
"""

PART_TOOLS_JS = r"""
() => {
  if (window.__partToolsInit) return; window.__partToolsInit = true;
  const ed = window.partBrush = { tool: 'select', size: 24, cur: { x: -1, y: -1, on: false },
    w: 1, h: 1, cv: null, ctx: null, add: null, undoStack: [], redoStack: [], cap: 30,
    painting: false, drag: null, lastPt: null };
  ed.add = document.createElement('canvas');                 // the green add-layer (its own res)
  ed.era = document.createElement('canvas');                 // the red erase-layer (its own res)
  const rvImg = () => document.querySelector('#part_result_view img');
  const cropImg = () => document.querySelector('#part_crop_src img');
  // Keep one transparent canvas overlaid on the result image, tracking its box via 100%/100%.
  function ensureCanvas() {
    const img = rvImg(); if (!img) return false;
    if (!ed.cv) { ed.cv = document.createElement('canvas');
      ed.cv.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;'
        + 'pointer-events:none;cursor:none;z-index:5;'; ed.ctx = ed.cv.getContext('2d');
      bindCanvas(); }
    const parent = img.parentElement;
    if (parent && ed.cv.parentElement !== parent) { parent.style.position = 'relative'; parent.appendChild(ed.cv); }
    return true;
  }
  function layerSize() { const img = rvImg();        // the segmentation frame natural size
    return img && img.naturalWidth ? [img.naturalWidth, img.naturalHeight] : [ed.w, ed.h]; }
  function setCanvasRes() { if (!ed.cv) return;      // crop shows the whole frame; else the seg frame
    if (ed.tool === 'crop') { const ci = cropImg();
      if (ci && ci.naturalWidth) { ed.cv.width = ci.naturalWidth; ed.cv.height = ci.naturalHeight; } }
    else { ed.cv.width = ed.w; ed.cv.height = ed.h; } }
  function syncSize(wipe) { const sz = layerSize(), nw = sz[0], nh = sz[1];
    if (nw !== ed.w || nh !== ed.h) { ed.w = nw; ed.h = nh;
      ed.add.width = nw; ed.add.height = nh; ed.era.width = nw; ed.era.height = nh; wipe = true; }
    if (wipe) { ed.add.getContext('2d').clearRect(0, 0, ed.w, ed.h);
      ed.era.getContext('2d').clearRect(0, 0, ed.w, ed.h); ed.undoStack.length = 0; ed.redoStack.length = 0; }
    setCanvasRes(); }
  function tintOf(layer, css) { const t = document.createElement('canvas'); t.width = layer.width; t.height = layer.height;
    const tc = t.getContext('2d'); tc.drawImage(layer, 0, 0); tc.globalCompositeOperation = 'source-in';
    tc.fillStyle = css; tc.fillRect(0, 0, t.width, t.height); return t; }
  function tint(css) { return tintOf(ed.add, css); }
  function draw() {
    if (!ed.cv) return; const cv = ed.cv, ctx = ed.ctx; ctx.clearRect(0, 0, cv.width, cv.height);
    if (ed.tool === 'crop') {
      const ci = cropImg(); if (ci && ci.naturalWidth) ctx.drawImage(ci, 0, 0, cv.width, cv.height);
      if (ed.drag) { const d = ed.drag, x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1),
          w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
        ctx.fillStyle = 'rgba(60,160,255,0.18)'; ctx.fillRect(x, y, w, h);
        ctx.lineWidth = 2; ctx.setLineDash([6, 4]); ctx.strokeStyle = '#39f';
        ctx.strokeRect(x, y, w, h); ctx.setLineDash([]); }
    } else {
      ctx.drawImage(tintOf(ed.add, 'rgba(40,235,90,0.55)'), 0, 0, cv.width, cv.height);   // green = add
      ctx.drawImage(tintOf(ed.era, 'rgba(255,45,45,0.55)'), 0, 0, cv.width, cv.height);   // red = erase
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
  // ---- per-stroke undo/redo on the green add-layer (compact PNG data-URLs) ----
  function snap() { return ed.add.toDataURL('image/png'); }
  function pushUndo() { ed.undoStack.push(snap()); if (ed.undoStack.length > ed.cap) ed.undoStack.shift(); }
  function loadAdd(url, cb) { const c = ed.add.getContext('2d'); c.clearRect(0, 0, ed.add.width, ed.add.height);
    if (!url) { cb(); return; } const im = new Image(); im.onload = () => { c.drawImage(im, 0, 0); cb(); }; im.src = url; }
  function painted() { const d = ed.add.getContext('2d').getImageData(0, 0, ed.add.width, ed.add.height).data;
    for (let i = 3; i < d.length; i += 4) { if (d[i]) return true; } return false; }
  function erased() { const d = ed.era.getContext('2d').getImageData(0, 0, ed.era.width, ed.era.height).data;
    for (let i = 3; i < d.length; i += 4) { if (d[i]) return true; } return false; }
  function updateButtons() {
    const u = document.getElementById('part_brush_undo'), r = document.getElementById('part_brush_redo');
    if (u) { u.disabled = !ed.undoStack.length; u.style.opacity = ed.undoStack.length ? 1 : 0.5; }
    if (r) { r.disabled = !ed.redoStack.length; r.style.opacity = ed.redoStack.length ? 1 : 0.5; }
    // elem_id sits on the <button> itself in this Gradio build, so '#part_apply_btn button'
    // (a descendant) finds nothing and the Apply button would never un-disable after a
    // brush. Fall back to the id directly, mirroring clickBtn()'s defensive lookup. One
    // ✓ Apply edits button commits BOTH layers, so enable it whenever EITHER is painted.
    const ap = document.querySelector('#part_apply_btn button') || document.getElementById('part_apply_btn');
    if (ap) ap.disabled = !(painted() || erased());
  }
  ed.undo = () => { if (!ed.undoStack.length) return; ed.redoStack.push(snap());
    loadAdd(ed.undoStack.pop(), () => { draw(); updateButtons(); }); };
  ed.redo = () => { if (!ed.redoStack.length) return; ed.undoStack.push(snap());
    loadAdd(ed.redoStack.pop(), () => { draw(); updateButtons(); }); };
  function beginStroke() { ed.painting = true; ed.redoStack.length = 0; pushUndo(); updateButtons(); }
  function paint(x, y) { if (ed.tool !== 'brush' && ed.tool !== 'erase') return;
    if (!ed.painting) { beginStroke(); ed.lastPt = null; }    // first paint of a drag → snapshot for undo
    const layer = (ed.tool === 'erase') ? ed.era : ed.add;    // erase paints its own red layer
    const a = layer.getContext('2d');
    a.fillStyle = '#fff'; a.strokeStyle = '#fff';
    if (ed.lastPt) {                                          // bridge consecutive pointer samples so a fast drag
      a.lineWidth = ed.size * 2; a.lineCap = 'round'; a.lineJoin = 'round';   // leaves no gaps between the dabs
      a.beginPath(); a.moveTo(ed.lastPt[0], ed.lastPt[1]); a.lineTo(x, y); a.stroke(); }
    a.beginPath(); a.arc(x, y, ed.size, 0, 6.283); a.fill();
    ed.lastPt = [x, y];
    draw(); updateButtons(); }
  ed.clearStrokes = () => { if (!painted() && !erased()) return; pushUndo(); ed.redoStack.length = 0;
    ed.add.getContext('2d').clearRect(0, 0, ed.add.width, ed.add.height);
    ed.era.getContext('2d').clearRect(0, 0, ed.era.width, ed.era.height); draw(); updateButtons(); };
  function bindCanvas() { const cv = ed.cv;
    // In Brush/Erase/Crop the canvas is the pointer target (pointer-events:auto), but the
    // click still BUBBLES to Gradio's image container, whose .select fires pick/highlight —
    // so a brush stroke also highlighted a particle. Swallow the bubbling for every tool except
    // Select (where the canvas is pointer-events:none and clicks pass through by design).
    ['click', 'mousedown', 'mouseup', 'pointerdown', 'pointerup'].forEach((t) =>
      cv.addEventListener(t, (e) => { if (ed.tool !== 'select') e.stopPropagation(); }));
    cv.addEventListener('mousemove', (e) => { const p = cc(e); ed.cur.x = p[0]; ed.cur.y = p[1]; ed.cur.on = true;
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
      const ta = document.querySelector('#part_crop_coords textarea');
      if (ta) { ta.value = x0 + ',' + y0 + ',' + x1 + ',' + y1; ta.dispatchEvent(new Event('input', { bubbles: true })); }
      const b = document.querySelector('#part_crop_btn button') || document.querySelector('#part_crop_btn'); if (b) b.click(); });
    cv.addEventListener('mouseenter', () => { ed.cur.on = true; });
    cv.addEventListener('mouseleave', () => { ed.cur.on = false; ed.drag = null; ed.lastPt = null; draw(); });
    // No wheel handler: the wheel is left to the browser so Ctrl+scroll zoom and page
    // scrolling always work over the image. Brush size is keyboard-only ([ / ]).
  }
  // Brush size is adjusted only via the [ / ] keys (and shown in the toolbar readout).
  function setSize(s) { ed.size = Math.max(2, Math.min(150, s));
    const sl = document.getElementById('part_brush_size'); if (sl && +sl.value !== ed.size) sl.value = ed.size;
    const v = document.getElementById('part_brush_size_val'); if (v) v.textContent = ed.size; draw(); }
  ed.setSize = setSize;
  // ---- tool switching ----
  ed.setTool = (t) => { ed.tool = t;
    if (ed.cv) { ed.cv.style.pointerEvents = (t === 'brush' || t === 'erase' || t === 'crop') ? 'auto' : 'none';
      ed.cv.style.cursor = (t === 'crop') ? 'crosshair' : 'none'; }
    for (const id of ['part_tool_select', 'part_tool_brush', 'part_tool_erase', 'part_tool_crop']) {
      const b = document.getElementById(id); if (b) b.classList.toggle('tool-on', id === 'part_tool_' + t); }
    setCanvasRes(); draw(); };
  // A focused TEXT field captures typing, but the brush-size range slider (type=range) is NOT
  // typing — excluding it lets [ / ] keep adjusting the size after the user touches the slider.
  const typing = () => { const t = document.activeElement;
    return t && (t.tagName === 'TEXTAREA' || (t.tagName === 'INPUT' && t.type !== 'range')); };
  document.addEventListener('keydown', (e) => { if (typing()) return; const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); e.shiftKey ? ed.redo() : ed.undo(); return; }
    if ((e.ctrlKey || e.metaKey) && k === 'y') { e.preventDefault(); ed.redo(); return; }
    if (k === '[') { e.preventDefault(); setSize(ed.size - 3); }
    else if (k === ']') { e.preventDefault(); setSize(ed.size + 3); }
    else if (k === 'enter') { ed._doCommit(); } }, true);
  window.addEventListener('mouseup', () => { ed.painting = false; ed.lastPt = null; });
  // ---- bridges to the server ----
  const setTb = (id, v) => { const ta = document.querySelector('#' + id + ' textarea');
    if (ta) { ta.value = v; ta.dispatchEvent(new Event('input', { bubbles: true })); } };
  const clickBtn = (id) => { const b = document.querySelector('#' + id + ' button') || document.querySelector('#' + id); if (b) b.click(); };
  ed._doCommit = () => {                                     // ✓ Apply: push BOTH layers, one round-trip
    if (!(painted() || erased())) return;
    setTb('part_brush_add', ed.add.toDataURL('image/png'));
    setTb('part_brush_erase', ed.era.toDataURL('image/png'));
    clickBtn('part_brush_commit_btn'); };
  ed.fullFrame = () => clickBtn('part_crop_reset_btn');   // reset crop via the hidden bridge button
  ed.afterApply = () => {                                    // clear both committed layers after apply
    ed.add.getContext('2d').clearRect(0, 0, ed.add.width, ed.add.height);
    ed.era.getContext('2d').clearRect(0, 0, ed.era.width, ed.era.height);
    ed.undoStack.length = 0; ed.redoStack.length = 0; draw(); updateButtons(); };
  ed.refreshBg = (wipe) => { if (!ensureCanvas()) return; const img = rvImg();
    const apply = () => { syncSize(!!wipe); draw(); updateButtons(); };
    if (img && img.complete && img.naturalWidth) apply();
    else if (img) img.addEventListener('load', apply, { once: true }); else apply(); };
  setSize(ed.size);                                  // seed the toolbar size readout
  ensureCanvas(); syncSize(false); ed.setTool('select');
  // Gradio re-renders the result <img> on every value change; re-attach the overlay to it.
  new MutationObserver(() => { ensureCanvas(); }).observe(document.body, { childList: true, subtree: true });
}
"""

# Toolbar over the particle working image: utilities only (the tool itself is the
# Click-tool radio). Full frame / undo / redo / clear + brush-size slider.
PART_TOOLBAR_HTML = """
<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:2px 0 6px">
  <button type="button" class="tbar-btn" onclick="window.partBrush&&window.partBrush.fullFrame()"
    style="padding:5px 10px">⤢ Full frame</button>
  <span style="width:1px;height:22px;background:var(--border-color-primary,#ccc);margin:0 4px"></span>
  <button type="button" class="tbar-btn" id="part_brush_undo" onclick="window.partBrush&&window.partBrush.undo()"
    style="padding:5px 10px;font-weight:600" disabled>↩ Undo</button>
  <button type="button" class="tbar-btn" id="part_brush_redo" onclick="window.partBrush&&window.partBrush.redo()"
    style="padding:5px 10px;font-weight:600" disabled>↪ Redo</button>
  <button type="button" class="tbar-btn" onclick="window.partBrush&&window.partBrush.clearStrokes()"
    style="padding:5px 10px">✕ Clear</button>
  <label style="margin-left:6px">Brush size
    <input type="range" id="part_brush_size" min="2" max="150" value="24"
      oninput="window.partBrush&&window.partBrush.setSize(parseInt(this.value)||24)"
      style="vertical-align:middle"></label>
  <b id="part_brush_size_val">24</b> px
</div>
<div style="opacity:.72;font-size:12.5px;margin-bottom:6px">
  Pick the tool from <b>Click tool</b> above. <b>Brush</b> paint a particle (overlap to extend / bridge two to merge),
  <b>Erase</b> carve a grain (shrink / split), then <b>✓ Apply edits</b> commits both at once ·
  <b>Crop</b> drag a box (whole frame), <b>⤢ Full frame</b> restores it (full-frame edits are kept; edits made inside a crop are not).
  <b>[</b> / <b>]</b> = brush size · Ctrl+Z undo.
</div>
"""
