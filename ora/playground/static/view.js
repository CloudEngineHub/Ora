// The station's 3D view: frames the station draws on its own GPU (MuJoCo's Filament renderer) and sends as JPEG, shown on a 2D canvas,
// so any browser shows it, with or without a GPU (no WebGL). The page steers the station's free camera
// {lookat, distance, azimuth (deg), elevation (deg)}: drag orbits, right / shift drag pans, the wheel or a pinch
// zooms, a double click returns to the robot's viewpoint. One camera message per animation frame at most; the
// station draws the newest state and a slow link drops stale frames, so the view never lags behind.
const ORBIT = 0.3, ZOOM = 0.0015, DPR_MAX = 2, MAX = [2560, 1600];  // deg / px, per wheel unit, px ratio, frame px
const wheelZoom = e => Math.exp(e.deltaY * (e.deltaMode ? 40 : 1) * ZOOM);  // a wheel event's zoom factor (its pixels, or Firefox's lines)
const reach = d => Math.max(0.2, Math.min(20, d));  // the camera distance's limits, m
// The browser's own view draws its shadows with a reversed depth buffer where WebGL has EXT_clip_control, and their bias
// then acts the other way: the station is told, so its frames carry the shadows this browser would draw.
let reversed;
const depthReversed = () => reversed ??= (() => {
  try { const gl = document.createElement('canvas').getContext('webgl2'), r = !!gl?.getExtension('EXT_clip_control'); gl?.getExtension('WEBGL_lose_context')?.loseContext(); return r; } catch { return false; }
})();

export class StageView {
  constructor(canvas, { onFrame } = {}) {
    Object.assign(this, { canvas, ctx: canvas.getContext('2d'), onFrame, station: null, cam: null, home: null, fovy: 75, max: MAX, queued: false, pointers: new Map() });
    canvas.addEventListener('pointerdown', e => this.down(e));
    canvas.addEventListener('pointermove', e => this.move(e));
    for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, e => this.pointers.delete(e.pointerId));
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoom(wheelZoom(e)); }, { passive: false });
    canvas.addEventListener('dblclick', () => this.goHome());
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    // the canvas' own device pixels (exact at any zoom / fractional density), so a frame is drawn 1:1, never rescaled
    const ro = new ResizeObserver(es => { const b = es[0].devicePixelContentBoxSize?.[0]; this.px = b ? [b.inlineSize, b.blockSize] : null; this.sendSize(); });
    try { ro.observe(canvas, { box: 'device-pixel-content-box' }); } catch { ro.observe(canvas); }
  }
  // the station whose frames show here (a session switch / its hello): its viewpoint, limits and our size
  attach(station) {
    if (this.station && this.station !== station) this.station.onViewFrame = null;
    this.station = station; station.onViewFrame = (bm, m) => this.draw(bm, m);
    this.sync(station.info?.view); this.sendSize(true); station.grant?.(2);  // frames held back while unattached
  }
  // the station's view description (hello / reset reply): a new robot viewpoint re-aims the view
  sync(v) {
    if (!v) return;
    this.fovy = v.fovy || 75; this.max = v.max || MAX;
    if (JSON.stringify(v.camera) !== JSON.stringify(this.home)) { this.home = v.camera; this.cam = v.camera && structuredClone(v.camera); }
  }
  size() {
    const r = this.canvas.getBoundingClientRect(), k = Math.min(devicePixelRatio || 1, DPR_MAX);
    let [w, h] = this.px && (devicePixelRatio || 1) <= DPR_MAX ? this.px : [Math.round(r.width * k), Math.round(r.height * k)]; const s = Math.min(1, MAX[0] / w, MAX[1] / h, this.max[0] / w, this.max[1] / h);
    return w && h ? [Math.round(w * s), Math.round(h * s)] : null;
  }
  sendSize(force = false) {
    const sz = this.size(); if (!sz || !this.station?.steer) return;
    if (force || String(sz) !== String(this.sent)) { this.sent = sz; this.station.steer({ size: sz, reversed: depthReversed() }); }
  }
  draw(bm, m) {
    if (!bm) return this.onFrame?.(null, m);  // the station has no view to show (m.error)
    const c = this.canvas; if (c.width !== bm.width || c.height !== bm.height) { c.width = bm.width; c.height = bm.height; }
    this.ctx.drawImage(bm, 0, 0); bm.close();
    if (m?.camera && !this.pointers.size) this.cam = structuredClone(m.camera);  // the browser's own view (viser) moved the shared camera
    this.onFrame?.(c, m);
  }
  // camera ------------------------------------------------------------------------------------------------------
  push() {  // one camera message per animation frame
    if (this.queued || !this.cam) return; this.queued = true;
    requestAnimationFrame(() => { this.queued = false; this.station?.steer?.({ camera: this.cam }); });
  }
  goHome() { if (!this.home) return; this.cam = structuredClone(this.home); this.station?.steer?.({ camera: null }); }
  down(e) {
    if (!this.cam) return; this.canvas.setPointerCapture(e.pointerId);
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 });
  }
  move(e) {
    const p = this.pointers.get(e.pointerId); if (!p || !this.cam) return;
    const dx = e.clientX - p.x, dy = e.clientY - p.y;
    if (this.pointers.size === 2) {  // pinch: zoom by the fingers' spread, pan by their midpoint
      const [a, b] = [...this.pointers.values()], o = b === p ? a : b, d0 = Math.hypot(p.x - o.x, p.y - o.y), d1 = Math.hypot(e.clientX - o.x, e.clientY - o.y);
      if (d0 > 0 && d1 > 0) this.zoom(d0 / d1, false); this.pan(dx / 2, dy / 2);
    } else if (p.pan) this.pan(dx, dy);
    else { const c = this.cam; c.azimuth = (c.azimuth - dx * ORBIT) % 360; c.elevation = Math.max(-89, Math.min(89, c.elevation - dy * ORBIT)); }
    p.x = e.clientX; p.y = e.clientY; this.push();
  }
  pan(dx, dy) {  // the point under the cursor follows it: world units per css px at the look-at distance
    const c = this.cam, az = c.azimuth * Math.PI / 180, el = c.elevation * Math.PI / 180, h = this.canvas.getBoundingClientRect().height || 1;
    const k = 2 * c.distance * Math.tan(this.fovy * Math.PI / 360) / h, f = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
    const r = [Math.sin(az), -Math.cos(az), 0], u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    c.lookat = c.lookat.map((v, i) => v - r[i] * dx * k + u[i] * dy * k);
  }
  zoom(s, push = true) { if (!this.cam) return; this.cam.distance = reach(this.cam.distance * s); if (push) this.push(); }
  // The browser's own view (viser, in a same-origin frame, window w) takes its input itself. Its wheel gets the zoom of the frames:
  // viser's is tuned for a Mac trackpad (a notch is 5% in Chrome on Linux / Windows and 1.6% in Firefox, against 16-20% here).
  // A double click returns to the robot's viewpoint there too.
  adopt(w) {
    let at = 0, to = 0;  // quick notches build on the distance asked for, not on where the eased camera has got to
    w.addEventListener('wheel', e => {
      const c = w.__viserMutable?.cameraControl; if (!c) return;  // viser's camera-controls, as its client exposes it
      e.preventDefault(); e.stopImmediatePropagation();
      to = reach((e.timeStamp - at < 300 ? to : c.distance) * wheelZoom(e)); at = e.timeStamp; c.dollyTo(to, true);
    }, { capture: true, passive: false });
    w.addEventListener('dblclick', () => this.goHome(), true);
  }
}
