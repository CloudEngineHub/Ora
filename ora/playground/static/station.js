// Station adapters: cameras, proprio state, chunk execution, robot controls.
//
// The station interface (RemoteStation: anything served by station_server.py: ABC sim or the real
// robot). There is no in-browser stand-in: a page without a served station shows no robot.
//   remote, name, q (Float64Array(14) canonical joints, gripper 1 = closed), telemetry {}
//   cameraShapes(hello)              -> [[h, w, 3] x 3] wire shapes for start_episode / observations
//   capture(shapes, options, jpeg)   -> frame {wire, urls, shapes, jpeg, at, q, state?}  (state = chunk anchor)
//   state(dim)                       -> Float32Array proprio when the frame carries none
//   execute(actions, ms, anchor, speed) -> Promise, resolves when the station is ready for the next capture
//   reset({seed, task, variant})     -> Promise (new scene variation / task / hardware variant)
//   home({speed, ifAway})            -> Promise (both arms to the home pose, grippers open; ifAway: only when they are not there)
//   zero({speed})                    -> Promise (Zero Joint: all 14 joints to 0, grippers open)
//   info {name, task, prompt, seed, gripper, variant, catalog, variants, arms, view?, camera_pipeline?, camera_presets?}
//   (remote) steer({camera?, size?, reversed?, pause?}), sendView({chunk: false}) hides the chunk dots / onViewFrame(bitmap | null, msg) / waitView(scene): the station-drawn 3D view (view.js);
//   onScene(): a reset / background reply changed info.view.scene; info.view_port: the same view as a viser scene (app.js)
//   tick(now) -> bool (q changed)    draw(i, ctx, w, h) (live feed)    setOverride(i, img)
import { encode, decode, ndarray } from './msgpack.js';
import { RelayLink } from './link.js';
import { learn } from './catalog.js';
export const CAMERAS = [
  { key: 'base_0_rgb', label: 'Top', w: 960, h: 540, mj: 'top' },
  { key: 'left_wrist_0_rgb', label: 'Left wrist', w: 640, h: 360, mj: 'left' },
  { key: 'right_wrist_0_rgb', label: 'Right wrist', w: 640, h: 360, mj: 'right' },
];
// Grounding coordinate space, shared by model boxes and user-drawn boxes. Verified against live output
// (2026-12-09): bbox_2d is Qwen-style normalized 0..1000 per camera. Set NORM = null for native pixels.
// PIXELS is display space only (the active station's camera sizes); NORM is the one wire constant.
export const GROUNDING = { NORM: 1000, PIXELS: { base_0_rgb: [960, 540], left_wrist_0_rgb: [640, 360], right_wrist_0_rgb: [640, 360] } };
export function setCameraPixels(shapes) { CAMERAS.forEach((c, i) => { const s = shapes?.[i]; GROUNDING.PIXELS[c.key] = s ? [s[1], s[0]] : [c.w, c.h]; }); }
export const toPixels = (b, cam) => { const [W, H] = GROUNDING.PIXELS[cam], n = GROUNDING.NORM; return n ? [b[0] * W / n, b[1] * H / n, b[2] * W / n, b[3] * H / n] : b; };
export const toWire = (b, cam) => { const [W, H] = GROUNDING.PIXELS[cam], n = GROUNDING.NORM; return (n ? [b[0] * n / W, b[1] * n / H, b[2] * n / W, b[3] * n / H] : b).map(v => Math.min(n || Infinity, Math.max(0, Math.round(v)))); };
const HOME = [0, 0.9, 0.95, -0.35, 0, 0, 0, 0, 0.9, 0.95, -0.35, 0, 0, 0];

// A station served by station_server.py, relayed by the UI proxy (/station?url=).
// Wire (MsgPack): station_hello; capture -> frame (JPEG images, 20D state, q14); execute -> preview* (q, JPEGs,
// metrics while stepping) then reply; reset -> reply; view_frame (the 3D view, drawn by the station) whenever it
// changed; -> view {camera?, size?, reversed?}. Live previews and view frames keep only the newest.
export class RemoteStation {
  constructor(url) {
    Object.assign(this, { url, remote: true, name: url, q: Float64Array.from(HOME), qDirty: false, overrides: {}, bitmaps: [], calls: new Map(), nextId: 1, showGen: 0, metrics: null });
    this.telemetry = { link: `station adapter ${url}`, hardware: 'connecting', gravity: false, recording: false, folder: '', file: 'episode', playbackSpeed: 1, chunks: 0 };
  }
  async connect() {
    let failHello;
    const hello = new Promise((res, rej) => { this.onHello = res; failHello = rej; });
    const drop = why => { for (const c of this.calls.values()) c.rej(new Error(why)); this.calls.clear(); };
    this.link = new RelayLink(`${location.origin.replace(/^http/, 'ws')}/station?url=${encodeURIComponent(this.url)}&tab=${window.TAB || ''}`, {
      onMessage: d => this.receive(decode(d)),
      onAttach: (resumed, first) => { if (!first && !resumed) { drop('station reconnected'); this.resteer(); } if (!first) this.onReattach?.(); },  // a new upstream: its replies are gone
      onClose: e => { this.telemetry.hardware = `disconnected (${e.code}) ${e.reason || ''}`; drop('station disconnected'); failHello(new Error(`station closed (${e.code}) ${e.reason}`)); },
    });
    this.resteer();  // the page's view size goes with the first message (queued until the link opens)
    await this.link.connect().catch(e => { throw new Error(`cannot reach station ${this.url}: ${e.message}`); });
    await hello;
    return this;
  }
  receive(m) {
    if (m.type === 'station_hello') { this.info = m; learn(m.catalog); this.recordingOn = !!m.recording; this.name = m.name; this.telemetry.hardware = m.name; this.telemetry.task = m.task; this.applyQ(m.q); if (m.images) this.show(m.images); return this.onHello(m); }
    if (m.type === 'fault') { this.fault = m; return this.onFault?.(m); }  // real station: pushed on every change
    if (m.type === 'recording') return this.onRecording?.(m);  // episode MCAP state (record.js)
    if (m.type === 'demo') return this.onDemo?.(m);  // top-camera demo video state (record.js)
    if (m.type === 'progress') return this.onProgress?.(m.phase);  // a scene change's phase (the UI's wait box)
    if (m.type === 'view_frame') return this.viewFrame(m);
    if (m.type === 'preview') { this.applyQ(m.q); if (m.images) this.show(m.images); if (m.metrics) this.metrics = m.metrics; return; }
    if ((m.type === 'reply' || m.type === 'capture') && m.pilot) return this.pilotReply(m);
    if (m.type === 'reply' && m.live) return this.liveReply(m);
    if (m.type === 'reply' && m.id === 'context-limit-home') { this.applyQ(m.q); if (m.metrics) this.metrics = m.metrics; return this.onAutoHome?.(m); }  // the pod's Home after a full context
    if (m.type === 'reply') { const c = this.calls.get(m.id); if (!c) return; this.calls.delete(m.id); return m.error ? c.rej(new Error(m.error)) : c.res(m); }
  }
  call(type, payload = {}) {
    if (!this.link || this.link.closed) return Promise.reject(new Error('station is not connected'));
    const id = this.nextId++; if (type !== 'task_preview') this.nextCapture = null;  // any other command invalidates the post-chunk capture
    return new Promise((res, rej) => { this.calls.set(id, { res, rej }); this.link.send(encode({ type, id, ...payload })); });  // queued across a reconnect
  }
  applyQ(q) { if (q) { this.q = Float64Array.from(q); this.qDirty = true; } }
  // The 3D view. Flow: the station sends a frame only against a grant (view {grant}); the shown session grants the
  // window on attach and one per frame it drew, so frames never queue on a slow link and a hidden session gets none
  // (the station still sends one a second). The newest frame wins the decode.
  async viewFrame(m) {
    if (m.error) { this.viewError = m.error; this.onViewFrame?.(null, m); return this.wakeView(); }
    this.viewError = null; const gen = this.viewGen = (this.viewGen || 0) + 1;
    if (!this.onViewFrame) { this.viewScene = m.scene; return this.wakeView(); }
    const bm = await createImageBitmap(new Blob([m.jpeg], { type: 'image/jpeg' })).catch(() => null);
    if (gen !== this.viewGen || !this.onViewFrame) { bm?.close(); return this.grant(1); }  // a newer frame is decoding
    this.viewScene = m.scene; if (bm) this.onViewFrame(bm, m); this.grant(1); this.wakeView();
  }
  grant(n) { if (this.onViewFrame) this.sendView({ grant: n }); }
  sendView(v) { if (this.link && !this.link.closed) this.link.send(encode({ type: 'view', ...v })); }
  steer(v) { this.viewState = { ...this.viewState, ...v }; this.sendView(v); }
  resteer() { if (this.viewState) this.sendView(this.viewState); if (this.onViewFrame) this.sendView({ grant: 2 }); }  // a new upstream: no frames in flight
  wakeView() { for (const w of [...(this.viewWaits ?? [])]) w(); }
  // resolves once a frame of scene >= n (a reset's view.scene) arrived, or the view failed, or after ms
  waitView(n, ms = 5000) {
    if (n == null || this.viewScene >= n || this.viewError) return Promise.resolve();
    const ws = (this.viewWaits ??= new Set());
    return new Promise(res => {
      const done = () => { clearTimeout(t); ws.delete(w); res(); }, w = () => { if (this.viewScene >= n || this.viewError) done(); }, t = setTimeout(done, ms);
      ws.add(w);
    });
  }
  async show(images) {  // newest-only decode: a frame that arrives while an older one decodes wins
    const gen = ++this.showGen, bms = await Promise.all(images.map(b => createImageBitmap(new Blob([b], { type: 'image/jpeg' }))));
    if (gen !== this.showGen) return bms.forEach(b => b.close());
    this.bitmaps.forEach(b => b.close()); this.bitmaps = bms;
  }
  cameraShapes() { return this.info.cameras.map(c => c.shape); }
  async capture(shapes, options = {}, jpeg = true) {
    const quality = jpeg ? Math.round(options.jpegQuality ?? 85) : 95;  // raw wire: decode a near-lossless capture
    // execute() already brought back the post-chunk capture: no second round trip
    const r = this.nextCapture?.quality === quality && performance.now() - this.nextCapture.at < 1000 ? this.nextCapture : await this.call('capture', { quality }); this.nextCapture = null;
    return this.frameOf(r, shapes, jpeg);
  }
  frameOf(r, shapes, jpeg = true) {
    r.shapes.forEach((sh, i) => { if (shapes && (sh[0] !== shapes[i][0] || sh[1] !== shapes[i][1])) throw new Error(`station camera ${i} is ${sh} but the episode expects ${shapes[i]}`); });
    this.applyQ(r.q); this.show(r.images); if (r.metrics) this.metrics = r.metrics;
    const images = r.images;  // the station applies the camera pipeline (render -> crop -> zoom)
    const urls = images.map(b => URL.createObjectURL(new Blob([b], { type: 'image/jpeg' })));
    const wire = jpeg ? images : Promise.all(images.map(async (b, i) => rawRgb(await createImageBitmap(new Blob([b], { type: 'image/jpeg' })), r.shapes[i])));
    if (!jpeg) return wire.then(w => ({ wire: w, urls, shapes: r.shapes, jpeg, at: Date.now(), q: Float64Array.from(this.q), state: r.state, metrics: r.metrics, prompt: r.prompt }));
    // ref: the relay keeps these JPEGs, so the model observation can cite them instead of re-uploading
    return { wire, urls, shapes: r.shapes, jpeg, at: Date.now(), q: Float64Array.from(this.q), state: r.state, metrics: r.metrics, prompt: r.prompt, ref: jpeg ? r.frame_ref : undefined };
  }
  // The server-side loop (server.py Pilot) executed a chunk and sent its capture to the model itself; the session
  // picks the frame up by ref when pilot_observation arrives (either socket may be first).
  pilotReply(m) {
    if (m.type === 'reply') { this.telemetry.chunks++; this.applyQ(m.q); if (m.metrics) this.metrics = m.metrics; if (!m.images) return; }
    if (m.error) return;
    this.pilotFrames ??= new Map(); this.pilotFrames.set(m.frame_ref, this.frameOf(m, null, true));
    for (const k of this.pilotFrames.keys()) if (k < m.frame_ref - 8) this.pilotFrames.delete(k);  // turns keep their own frames
    this.pilotWait?.(m.frame_ref);
  }
  // An observation sent as images_ref "live": the relay captures pod-local and forwards the capture here; the
  // placeholder frame (already on the turn, chatFrame, lastFrame) is filled in place, oldest first.
  liveFrame() { const f = { pending: true, jpeg: true }; (this.liveQueue ??= []).push(f); return f; }
  liveReply(m) {
    const f = this.liveQueue?.shift(); if (!f) return;
    if (m.error || !m.images) { f.pending = false; f.error = m.error || 'no capture'; return; }
    Object.assign(f, this.frameOf(m, null, true), { pending: false }); this.onLiveFrame?.(f);
  }
  async pilotFrame(ref, timeout = 3000) {
    const t0 = performance.now();
    while (!this.pilotFrames?.has(ref)) { if (performance.now() - t0 > timeout) return null; await new Promise(r => { this.pilotWait = r; setTimeout(r, 100); }); }
    return this.pilotFrames.get(ref);
  }
  state(dim) { return new Float32Array(dim); }
  // capture = JPEG quality: the reply also carries the capture taken right after the chunk (one round trip, not two)
  async execute(actions, ms, anchor, speed = 1, capture = null) {
    this.telemetry.chunks++;
    const r = await this.call('execute', { actions: ndarray(actions, actions.shape), speed, ...(anchor ? { anchor: ndarray(Float32Array.from(anchor)) } : {}), ...(capture != null ? { capture } : {}) });
    if (capture != null && r.images) this.nextCapture = { ...r, quality: capture, at: performance.now() };
    this.applyQ(r.q); if (r.metrics) this.metrics = r.metrics; return r;
  }
  // A top-camera shot of a task (seed 0), as an object URL; one request per task, kept for the session.
  taskPreview(task) {
    this.shots ||= new Map();
    if (!this.shots.has(task)) this.shots.set(task, this.call('task_preview', { task }).then(r => URL.createObjectURL(new Blob([r.jpeg], { type: 'image/jpeg' }))).catch(() => { this.shots.delete(task); return null; }));
    return this.shots.get(task);
  }
  async reset(options = {}) {
    const r = await this.call('reset', Object.fromEntries(Object.entries(options).filter(([, v]) => v != null)));
    this.applyQ(r.q); if (r.images) this.show(r.images); this.telemetry.task = r.task ?? this.telemetry.task;
    for (const k of ['task', 'prompt', 'seed', 'spare_seed', 'gripper', 'variant', 'variants', 'hardware', 'view', 'view_port', 'cameras', 'name', 'room', 'table', 'camera_pipeline', 'camera_presets', 'preset', 'sim_clock']) if (r[k] != null) this.info[k] = r[k];
    if (r.name) this.name = r.name; this.onScene?.(); return r;
  }
  async cameras({ preset, cameras } = {}) {  // the camera pipeline (render -> crop -> zoom) or a preset
    const r = await this.call('cameras', { ...(preset ? { preset } : {}), ...(cameras ? { cameras } : {}) });
    this.applyQ(r.q); if (r.images) this.show(r.images);
    for (const k of ['cameras', 'camera_pipeline', 'camera_presets', 'task', 'prompt', 'seed']) if (r[k] != null) this.info[k] = r[k];
    return r;
  }
  async preset(name, sim_clock) {  // a playground preset (presets.py): its cameras now, its sim clock from the next reset
    const r = await this.call('preset', { name, ...(sim_clock ? { sim_clock } : {}) });
    this.applyQ(r.q); if (r.images) this.show(r.images);
    for (const k of ['cameras', 'camera_pipeline', 'camera_presets', 'preset', 'sim_clock']) if (r[k] != null) this.info[k] = r[k];
    return r;
  }
  async hw(type, payload = {}) {  // real station: gravity / gripper_mode / gripper_velocity / hardware -> hardware_status
    const r = await this.call(type, payload); this.info.hardware_status = r.hardware_status; return r.hardware_status;
  }
  async record(on, dir) { return (await this.call("record", dir ? { on, dir } : { on })).recording; }  // episode MCAPs on / off, into a folder on the station machine (record.js)
  async demo(on, dir) { return (await this.call("demo", dir ? { on, dir } : { on })).demo; }  // top-camera demo video on / off
  async reveal(path) { return (await this.call("reveal", { path })).opened; }  // that machine's file manager at a recording
  async frames() { const r = await this.call('frames', { quality: 90 }); return r.images.map(b => URL.createObjectURL(new Blob([b], { type: 'image/jpeg' }))); }
  async background({ room, table } = {}) {  // room / table appearance (visual only); the station keeps it across resets
    const r = await this.call('background', Object.fromEntries(Object.entries({ room, table }).filter(([, v]) => v != null)));
    this.applyQ(r.q); if (r.images) this.show(r.images); Object.assign(this.info, { room: r.room, table: r.table }, r.view ? { view: r.view } : {}); this.onScene?.(); return r;
  }
  async resume() { const r = await this.call('resume'); this.fault = { type: 'fault', ...r.fault }; this.onFault?.(this.fault); return r.fault; }
  async home({ speed = 1, relax = false, ifAway = false } = {}, type = 'home') { const r = await this.call(type, { speed, ...(relax ? { relax } : {}), ...(ifAway ? { if_away: true } : {}) }); this.applyQ(r.q); if (r.metrics) this.metrics = r.metrics; return r; }
  get zero() { return this.info?.motions?.includes('zero') ? o => this.home(o, 'zero') : null; }
  tick() { const d = this.qDirty; this.qDirty = false; return d; }
  setOverride(i, img) { if (img) this.overrides[i] = img; else delete this.overrides[i]; }
  draw(i, ctx, w, h) {
    const src = this.overrides[i] || this.bitmaps[i];
    if (src) ctx.drawImage(src, 0, 0, w, h); else { ctx.fillStyle = '#e9dfc2'; ctx.fillRect(0, 0, w, h); }
  }
  close() { this.link?.close(); }
}
function rawRgb(bitmap, [h, w]) {
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h; const ctx = cv.getContext('2d'); ctx.drawImage(bitmap, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data, rgb = new Uint8Array(w * h * 3);
  for (let p = 0, k = 0; p < px.length; p += 4) { rgb[k++] = px[p]; rgb[k++] = px[p + 1]; rgb[k++] = px[p + 2]; }
  return { __ndarray__: true, data: rgb, dtype: '|u1', shape: [h, w, 3] };
}
