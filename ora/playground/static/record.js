// Record button (under Robot / Scene): episode MCAPs of the station (station_server record, recording.py).
// The station writes the files itself, on the machine it runs on (the robot's computer, or the sim host): one .mcap per
// episode (a reset starts the next), named <task>[-seed<NNN>]-<UTC time>-<4 hex>.mcap (the seed: sim only) so no two collide. Before the
// first recording the operator confirms the folder, as a full path on that machine (any system's form: /home/me/x,
// /Users/me/x, C:\Users\me\x); the station creates it, proves it writable, and the page remembers it. A finished file
// shows a card with its full path; Open Location opens that folder in that machine's file manager. A browser cannot
// write to a path or learn where its downloads go, so the page only offers a download as an extra copy.
//
// A double click on the Video upload button: a video of the top camera for in-context learning (station demo, demo_video.py:
// recorder, 960 x 540 center crop, 30 fps H.264 MP4, at most 120 s), recorded while the robot is not running, saved in
// the same folder. Its card adds Use as demo: the clip is attached with the robot observation included.
import { icon } from './icons.js';

const btn = document.getElementById('rec-btn'), demoBtn = document.getElementById('video-btn'), imageBtn = document.getElementById('image-btn'), KEY = 'ora.record-dir';
let station = null, folder = '', busy = false, demoOn = false, say = () => {}, attach = null;

export function initRecord(hint, attachDemo) { say = hint; attach = attachDemo; btn.addEventListener('click', toggle); }
export const demoActive = () => demoOn;

export function syncRecord(st) {  // the active session's station (app.js applyStation)
  if (station && station !== st) station.onRecording = station.onDemo = null;
  station = st; btn.hidden = !(st?.remote && st.info?.record); tips();
  if (st?.remote) { st.onRecording = onRecording; st.onDemo = onDemo; }
  render(!!st?.recordingOn);
}

function render(on) {
  btn.classList.toggle('rec', on); btn.dataset.tip = on ? 'Stop recording' : 'Record episodes (MCAP)';
  btn.replaceChildren(icon(on ? 'recOn' : 'rec'));
}

async function toggle() {
  if (busy || !station?.remote) return;
  busy = true;
  try {
    const on = !station.recordingOn;
    if (on && !folder) { folder = await ask(); if (!folder) return; }
    try { await station.record(on, on ? folder : undefined); }  // a stopped file arrives as a push (recording {saved})
    catch (e) { if (on) folder = ''; throw e; }                 // a refused folder is asked again
    if (on) localStorage.setItem(KEY, folder);
    station.recordingOn = on; render(on);
  } catch (e) { say(e.message, true); } finally { busy = false; }
}

function onRecording(m) {
  station.recordingOn = !!m.active; render(station.recordingOn);
  if (m.saved) m.saved.error ? say(`Recording ${m.saved.name}: ${m.saved.error}`, true) : saved(m.saved);
  else if (m.active) say(`Recording · ${m.file}`);
}

function tips() {  // the upload buttons say what a double click does on a station with a top camera to record
  const cam = !!(station?.remote && station.info?.demo);
  imageBtn.dataset.tip = cam ? 'Image · double-click: snapshot from the top camera' : 'Image';
  demoBtn.dataset.tip = demoOn ? 'Recording the top camera · click to stop' : cam ? 'Video · double-click: record from the top camera' : 'Video';
}

export async function toggleDemo() {
  if (busy || !station?.remote) return;
  busy = true;
  try {
    if (!demoOn && !folder) { folder = await ask('Record a top-camera demo', 'A video of the top camera (960 x 540, 30 fps, at most 120 s) to show the robot what to do. Click the red video button to stop.', demoBtn); if (!folder) return; }
    try { await station.demo(!demoOn, demoOn ? undefined : folder); }
    catch (e) { if (!demoOn) folder = ''; throw e; }
    if (!demoOn) { localStorage.setItem(KEY, folder); demoOn = true; demoBtn.classList.add('rec'); tips(); say('Recording the top camera… click the red video button to stop.'); }
  } catch (e) { say(e.message, true); } finally { busy = false; }
}

function onDemo(m) {
  demoOn = !!m.active; demoBtn.classList.toggle('rec', demoOn); tips();
  if (m.saved) m.saved.error ? say(`Demo video: ${m.saved.error}`, true) : saved(m.saved, true);
  else if (m.active && m.seconds != null) say(`Recording the top camera · ${m.seconds.toFixed(0)} s · ${m.frames} frames · click the red video button to stop`);
}

const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };

// A finished file: a floating card with its full path on the station machine, Open Location and a close cross.
function saved(f, demo = false) {
  document.querySelector('.rec-saved')?.remove();
  const lost = Object.values(f.dropped || {}).reduce((a, b) => a + b, 0), st = station;
  const note = el('p', { className: 'note' }), row = (k, v) => el('div', {}, el('b', { textContent: k }), ' ', v);
  const x = el('button', { type: 'button', className: 'ib rec-x', title: 'Close' }, icon('close'));
  const open = el('button', { type: 'button', className: 'btn primary', textContent: 'Open Location' });
  const copy = el('button', { type: 'button', className: 'btn', textContent: 'Copy path' });
  const get = el('a', { className: 'btn', textContent: 'Download a copy', href: `/api/recording?name=${encodeURIComponent(f.name)}&tab=${window.TAB || ''}`, download: f.name });
  const use = el('button', { type: 'button', className: 'btn primary', textContent: 'Use as demo', hidden: !demo });
  if (demo) open.className = 'btn';
  use.onclick = async () => {
    try { const r = await fetch(get.href); if (!r.ok) throw new Error(`HTTP ${r.status}`); await attach(new File([await r.blob()], f.name, { type: 'video/mp4' })); pop.remove(); }
    catch (e) { note.textContent = `Could not attach: ${e.message}`; }
  };
  const pop = el('div', { className: 'panel rec-saved' }, x, el('h4', { textContent: demo ? 'Demo video saved' : 'Recording saved' }),
    row('Path', el('code', { className: 'rec-path', textContent: f.path })), row('Size', `${(f.bytes / 1e6).toFixed(1)} MB${lost ? ` · ${lost} records dropped` : ''}${demo ? ` · ${f.seconds} s · ${f.frames} frames · ${f.size.join(' x ')}` : ''}`),
    el('div', { className: 'row' }, use, open, copy, get), note);
  pop.setAttribute('role', 'status'); x.setAttribute('aria-label', 'Close'); x.onclick = () => pop.remove();
  open.onclick = async () => { try { note.textContent = `Opened ${await st.reveal(f.path)}`; } catch (e) { note.textContent = e.message; } };
  copy.onclick = async () => { try { await navigator.clipboard.writeText(f.path); note.textContent = 'Path copied.'; } catch { note.textContent = f.path; } };
  document.body.append(pop);
}

// The folder, asked before the first recording of this page: the remembered one, else the station's own.
function ask(title = 'Record episodes', what = null, anchor = btn) {
  return new Promise(done => {
    const r = anchor.getBoundingClientRect(), input = el('input', { type: 'text', className: 'rec-dir', spellcheck: false, value: localStorage.getItem(KEY) || station.info?.record_dir || '' });
    const ok = el('button', { className: 'btn primary', textContent: 'Start recording' }), no = el('button', { className: 'btn', textContent: 'Cancel' });
    const pop = el('div', { className: 'panel pop rec-pop' }, el('h4', { textContent: title }),
      el('p', {}, ...(what ? [what] : ['One ', el('b', { textContent: '.mcap' }), ' per episode (a reset starts the next), each with its own time-stamped name.']), ' Folder on the computer running the station, as a full path (created if missing):'),
      input, el('div', { className: 'row' }, ok, no));
    Object.assign(pop.style, r.top > innerHeight / 2 ? { bottom: `${innerHeight - r.top + 8}px`, left: `${Math.max(8, r.left)}px`, top: 'auto', right: 'auto' }  // a button low on the page: open upward
      : { top: `${r.bottom + 8}px`, right: `${innerWidth - r.right}px` });
    const end = v => { pop.remove(); done(v); };
    ok.onclick = () => input.value.trim() && end(input.value.trim()); no.onclick = () => end('');
    input.onkeydown = e => { if (e.key === 'Enter') ok.click(); if (e.key === 'Escape') end(''); };
    document.body.append(pop); input.focus(); input.select();
  });
}
