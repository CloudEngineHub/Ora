// Video attachments: clip metadata in the browser (MP4 boxes, no decode), the model server's /video-estimate for
// the chosen caps (relayed by the UI proxy), and a filmstrip of the frames the model will see.
export const FPS_CHOICES = { Auto: null, ...Object.fromEntries([0.5, 1, 2, 3, 5, 10, 15, 30].map(v => [String(v), v])) };
export const SIZE_CHOICES = { Auto: null, ...Object.fromEntries([[160, 120], [320, 240], [480, 360], [600, 450], [640, 480], [1280, 720], [1920, 1080]].map(([w, h]) => [`${w}×${h}`, [w, h]])) };

// Frame rate from the video track's mdhd timescale and stts sample deltas (MP4/MOV); null if not found.
export function mp4Fps(b) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), str = (p, n = 4) => String.fromCharCode(...b.subarray(p, p + n));
  const boxes = (start, end) => {
    const out = [];
    for (let p = start; p + 8 <= end;) {
      let size = dv.getUint32(p), hdr = 8;
      if (size === 1) { size = Number(dv.getBigUint64(p + 8)); hdr = 16; } else if (size === 0) size = end - p;
      if (size < hdr || p + size > end) break;
      out.push({ type: str(p + 4), start: p + hdr, end: p + size }); p += size;
    }
    return out;
  };
  const find = (list, t) => list.find(x => x.type === t);
  const moov = find(boxes(0, b.length), 'moov'); if (!moov) return null;
  for (const trak of boxes(moov.start, moov.end).filter(x => x.type === 'trak')) {
    const mdia = find(boxes(trak.start, trak.end), 'mdia'); if (!mdia) continue;
    const kids = boxes(mdia.start, mdia.end), hdlr = find(kids, 'hdlr'), mdhd = find(kids, 'mdhd'), minf = find(kids, 'minf');
    if (!hdlr || !mdhd || !minf || str(hdlr.start + 8) !== 'vide') continue;
    const timescale = dv.getUint32(mdhd.start + (b[mdhd.start] === 1 ? 20 : 12));
    const stbl = find(boxes(minf.start, minf.end), 'stbl'), stts = stbl && find(boxes(stbl.start, stbl.end), 'stts'); if (!stts) continue;
    let n = 0, dur = 0;
    for (let i = 0, cnt = dv.getUint32(stts.start + 4); i < cnt; i++) { const c = dv.getUint32(stts.start + 8 + i * 8); n += c; dur += c * dv.getUint32(stts.start + 12 + i * 8); }
    if (dur > 0) return { fps: (n * timescale) / dur, frames: n };
  }
  return null;
}
async function measureFps(v) {  // fallback: frame callbacks over a short muted playback
  if (!v.requestVideoFrameCallback) return 30;
  const times = [];
  await new Promise(res => { const cb = (_, m) => { times.push(m.mediaTime); if (times.length < 12) v.requestVideoFrameCallback(cb); else res(); }; v.requestVideoFrameCallback(cb); v.play().catch(res); setTimeout(res, 1500); });
  v.pause(); const d = times.slice(1).map((t, i) => t - times[i]).filter(x => x > 0).sort((a, b) => a - b);
  return d.length ? 1 / d[Math.floor(d.length / 2)] : 30;
}
export async function attachVideoMeta(a) {
  const v = document.createElement('video'); v.muted = true; v.preload = 'auto'; v.playsInline = true; v.src = a.url;
  await new Promise((res, rej) => { v.onloadedmetadata = res; v.onerror = () => rej(new Error('the browser cannot read this video')); });
  const mp4 = mp4Fps(a.data), fps = mp4?.fps ?? (await measureFps(v));
  if (!(v.duration > 0) || !isFinite(v.duration)) throw new Error('this file has no usable duration');
  a.meta = { width: v.videoWidth, height: v.videoHeight, duration: v.duration, source_fps: +fps.toFixed(4), stream_start: 0 };
  a.video = v; return a.meta;
}
// GET <model>/video-estimate through the proxy: clip headers only, never the bytes or the conversation.
export async function videoEstimate(modelUrl, meta, maxFps, maxRes) {
  const q = new URLSearchParams({ model: modelUrl, width: meta.width, height: meta.height, duration: meta.duration, source_fps: meta.source_fps, stream_start: meta.stream_start });
  if (maxFps) q.set('max_fps', maxFps);
  if (maxRes) { q.set('max_width', maxRes[0]); q.set('max_height', maxRes[1]); }
  const r = await fetch(`/api/video-estimate?${q}`);
  if (r.status === 400) throw new Error('this clip cannot be estimated with these settings');
  if (!r.ok) throw new Error(r.status === 404 ? 'this model server does not provide a video estimate' : `estimate failed (${r.status})`);
  const e = await r.json();
  for (const k of ['frames', 'padded_frames', 'width', 'height', 'tokens']) if (!Number.isFinite(e[k])) throw new Error('malformed estimate');
  return e;
}
// Up to 12 evenly spaced frames (of the estimate's count) drawn at the model's aspect.
export async function videoFilmstrip(a, est, max = 12) {
  const v = a.video, n = Math.min(est.frames, max), th = 54, tw = Math.round((th * est.width) / est.height), out = [];
  for (let i = 0; i < n; i++) {
    const k = n === est.frames ? i : Math.round((i * (est.frames - 1)) / Math.max(1, n - 1)), t = ((k + 0.5) * a.meta.duration) / est.frames;
    await new Promise(res => { v.onseeked = res; v.currentTime = Math.min(t, a.meta.duration - 1e-3); setTimeout(res, 800); });
    const c = document.createElement('canvas'); c.width = tw; c.height = th; c.getContext('2d').drawImage(v, 0, 0, tw, th);
    c.title = `frame ${k + 1}/${est.frames} · t=${t.toFixed(2)} s`; out.push(c);
  }
  if (est.frames > n) { const more = document.createElement('span'); more.className = 'more'; more.textContent = `+${est.frames - n}`; out.push(more); }
  return out;
}
