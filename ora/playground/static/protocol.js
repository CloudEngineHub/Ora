// Thin adapter: streaming protocol v6 (ora/robot/protocol.py) <-> UI turn model.
// ModelSession speaks the real wire format over /ws (proxied).
// Add protocol features here only; app.js consumes the normalized turn/state events.
import { encode, decode, F64 } from './msgpack.js';
import { RelayLink } from './link.js';

export const PROTOCOL_VERSION = 6;
const CHUNK = 1024 * 1024;
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)).replace(/-/g, '');
const nowNs = () => BigInt(Date.now()) * 1000000n;

class SessionBase extends EventTarget {
  constructor({ modelUrl, robotId, station, options }) {
    super();
    Object.assign(this, { modelUrl, robotId, station, options });
    this.sessionId = uid();
    this.state = 'idle';          // idle | connecting | ready | running | paused | closed | error
    this.hello = null; this.turns = []; this.byTurn = new Map(); this.debug = {}; this.sent = new Map(); this.lastSampling = null;
    this.seq = 0; this.inflight = null; this.lastFrame = null; this.stats = { act: [], think: [] };
    this.tok = { in: null, out: 0, live: 0 };  // session tokens: engine-exact at each sync, + tokens streamed since
    this.prompt = '';
  }
  emit(type, detail) { this.dispatchEvent(new CustomEvent(type, { detail })); }
  // Exact session totals from the engine (serve.py tokens.* debug fields, sent with each action chunk): in = tokens fed
  // to the model (vision + state + text; the resident session prefix is not re-fed), out = generated tokens (action
  // codes + reasoning / reply text). Tokens streamed after the last sync count live until the next one replaces them.
  syncTokens(f) { this.tok = { in: f['tokens.in'], out: f['tokens.out'], live: 0 }; }
  setState(s) { this.state = s; this.emit('state', s); }
  addTurn(t) { t.localId = t.localId || uid(); this.turns.push(t); if (t.id !== undefined) this.byTurn.set(t.id, t); this.emit('turn', t); return t; }
  touch(t) { this.emit('turn', t); }
  get running() { return this.state === 'running'; }
  get caps() {
    const h = this.hello || {};
    return {
      chat: h.chat_supported ?? true, attachments: !!h.chat_attachments, attachObs: !!h.chat_attachments_with_observation,
      noThink: !!h.chat_reasoning_override, prefill: !!h.assistant_prefill, decode: !!h.decode_options_override,
      jpeg: !!h.jpeg_observations, turnOverride: !!h.action_turn_override, proprio: !!h.proprioception_options,
      videoSampling: !!h.chat_video_sampling, chunks: !!h.chat_attachment_chunks, actionTempMax: h.action_temperature_max ?? null,
      textTopKMax: h.text_top_k_max ?? null,
    };
  }
  // Execution time of one chunk on the robot before the next observation (replan_stride rows at 30 Hz).
  get execMs() { return ((this.hello?.replan_stride || 5) / 30) * 1000; }
  start() { if (['ready', 'paused'].includes(this.state)) { this.setState('running'); this.autoAdvance(true); this.pilot(true); this.pump(); } }
  pause() { if (this.state === 'running') { this.setState('paused'); this.autoAdvance(false); this.pilot(false); } }
  // Server-side robot loop (server.py Pilot): chunk -> execute -> capture -> observation without a browser round trip.
  get pilotable() { return !!this.station.remote && this.caps.jpeg && this.options.jpeg !== false && this.options.pilot !== false; }
  pilot(on) { if (this.handshook && this.ws && (this.pilotable || !on)) this.send('pilot', { on, speed: new F64(this.options.playbackSpeed ?? 1), capture: Math.round(this.options.jpegQuality ?? 85), ...this.decodeFields() }); }
  step() { if (['ready', 'paused'].includes(this.state) && !this.inflight) this.observe({ manual: true }); }
  pump() { if (this.running && !this.inflight && !this.chatPending && !this.executing) this.observe({ manual: false }); }
  // No turn in flight on our side: the server accepts assistant_prefill / reset_episode only at an idle boundary.
  async waitIdle(timeout = 20000) {
    const t0 = performance.now();
    while (this.inflight || this.chatPending || this.prefillPending) { if (performance.now() - t0 > timeout) throw new Error('model is still busy'); await sleep(40); }
  }
  // Station execution: resolves when the station is ready to capture.
  async executeChunk(turn) {
    this.executing = true;
    const speed = this.options.playbackSpeed ?? 1;
    const jpeg = this.caps?.jpeg && this.options.jpeg !== false, cap = this.running && this.station.remote ? (jpeg ? Math.round(this.options.jpegQuality ?? 85) : 95) : null;
    try { await this.station.execute(turn.actions, this.execMs / speed, turn.frame?.state, speed, cap); }
    catch (err) { this.addTurn({ kind: 'error', text: `station: ${err.message || err}`, done: true, t0: performance.now() }); this.pause(); }
    finally { this.executing = false; }
    if (this.running) setTimeout(() => this.pump(), this.station.remote ? 0 : this.execMs / speed);
  }
  // A conversation that has not acted yet acts from the home pose: arms elsewhere (after Zero Joint) go there first.
  // Pause / continue never does: a run goes on from where it stopped.
  async homeFirst() {
    const st = this.station; if (this.homing || !st.remote || !st.home || this.turns.some(t => t.kind === 'act')) return;
    this.homing = 'home'; const late = setTimeout(() => this.emit('homing', true), 250);  // already home: back in a moment, nothing shown
    try { await st.home({ speed: this.options.playbackSpeed ?? 1, ifAway: true }); } finally { clearTimeout(late); this.homing = false; this.emit('homing', false); }
  }
  async instruct(text, opts = {}) {
    await this.homeFirst();
    // Existing "Start/Enter": a new instruction is a grounded chat, then actions resume.
    if (this.state === 'idle' || this.state === 'closed' || this.state === 'error') { await this.connect(text); return this.start(); }
    this.resumeAfterChat = true; this.pause(); this.state = 'paused';
    return this.chat(text, opts);
  }
  // Scene, task or robot change: close this episode; the next instruction opens a new one (new session id).
  async endEpisode() {
    if (this.handshook) { this.pause(); try { await this.waitIdle(5000); } catch { } this.close(); await sleep(350); }
    this.sessionId = uid(); this.turns = []; this.byTurn.clear(); this.seq = 0; this.inflight = this.chatPending = this.prefillPending = null;
    this.lastFrame = this.chatFrame = null; this.uploadGrounded = false; this.handshook = false; this.prompt = '';
    this.emit('reset'); this.setState('idle');
  }
  recordTiming(t) {
    const ms = t.tDone - t.t0; if (!(ms > 0)) return;
    const arr = this.stats[t.kind === 'act' ? 'act' : 'think']; arr.push(ms); if (arr.length > 200) arr.shift();
  }
}

export class ModelSession extends SessionBase {
  async connect(prompt) {
    this.prompt = prompt; this.setState('connecting');
    try { await this.station.ready; } catch (err) { this.fail(String(err.message || err)); throw err; }
    try { await (this.linkReady ??= this.openLink()); } catch (err) {
      this.linkReady = null; const alt = await this.fallback?.().catch(() => null);  // its engine is down: the next ready one
      if (!alt) { this.fail(err.message); throw err; }
      this.modelUrl = alt; this.emit('hello', null);
      try { await (this.linkReady = this.openLink()); } catch (e) { this.linkReady = null; this.fail(e.message); throw e; }
    }
    await this.handshake(prompt);
    this.addTurn({ kind: 'user', text: prompt, instruction: true, done: true, t0: performance.now() });
    this.setState('ready');
  }
  openLink() {
    const inbox = []; let waiter = null, dead = null;  // dead: the link ended; nothing waits on it again
    const next = this.next = () => new Promise((res, rej) => { if (inbox.length) return res(inbox.shift()); if (dead) return rej(dead); waiter = { res, rej }; });
    // Survives the proxy's socket cuts: the host keeps the engine socket and replays (link.js / server.py Link).
    const link = new RelayLink(`${location.origin.replace(/^http/, 'ws')}/ws?model=${encodeURIComponent(this.modelUrl)}&tab=${window.TAB || ''}`, {
      onMessage: d => { if (link !== this.ws) return; const m = decode(d); if (this.handshook) return this.receive(m); if (waiter) { const w = waiter; waiter = null; w.res(m); } else inbox.push(m); },
      onAttach: (resumed, first) => { if (!first && !resumed && this.handshook) this.rehandshake(); },
      // an ended link is never reused: the next instruction opens a new one (a kept one left that Send waiting forever)
      onClose: e => { dead = new Error(e.reason || 'socket closed'); if (waiter) waiter.rej(dead); if (this.ws === link) { this.linkReady = null; if (this.state !== 'closed') this.fail(`Disconnected (${e.code}) ${e.reason || ''}`); } },
    });
    this.ws = link;
    return link.connect().catch(() => { throw new Error('cannot reach UI proxy'); });
  }
  // server_hello -> start_episode -> episode_started, on a fresh engine socket. The socket opens at the first instruction,
  // not with the page: an engine that serves one session at a time admits it (and sends the hello) only when free, so
  // an idle tab must not hold it; a hello that takes long means another session holds it (the 'queued' notice).
  async handshake(prompt) {
    const next = this.next, slow = setTimeout(() => this.emit('queued', true), 1500);
    let hello; try { hello = await next(); } finally { clearTimeout(slow); this.emit('queued', false); }
    if (hello.type !== 'server_hello') throw new Error('first server message must be server_hello');
    this.hello = hello; this.emit('hello', hello);
    if (!this.caps.decode) {  // never run on the engine's own defaults behind the operator's back
      const msg = 'This model server does not accept sampling overrides (decode_options_override is false): it would ignore the temperature / top-k set here, so the session will not start.';
      this.fail(msg); throw new Error(msg);
    }
    const cams = this.station.cameraShapes(hello);
    this.send('start_episode', {
      prompt, robot_id: this.robotId, action_space_id: hello.action_space_id,
      ...(hello.max_image_tokens ? { camera_shapes: cams } : {}), ...(hello.debug_fields ? { debug_fields: true } : {}),
    });
    const started = await next();
    if (started.type === 'error') { this.fail(`${started.code}: ${started.message}`); throw new Error(started.message); }
    // A fresh episode reuses turn IDs. Keep the transcript, but route replies only to this episode.
    // A resumed relay keeps the same engine socket and skips this handshake.
    this.byTurn.clear();
    this.handshook = true; this.wireShapes = hello.max_image_tokens ? cams : hello.camera_shapes;
  }
  // The host's engine socket was gone (offline longer than its grace): same session, new engine episode, carry on.
  async rehandshake() {
    this.settle('disconnected');  // the old engine can no longer finish its open turns
    this.handshook = false; this.inflight = this.chatPending = this.prefillPending = null;
    try { await this.handshake(this.prompt); } catch (err) { return this.fail(`reconnect: ${err.message || err}`); }
    this.addTurn({ kind: 'system', text: 'Reconnected to the model (new episode context).', done: true, t0: performance.now() });
    if (this.running) { this.autoAdvance(true); this.pilot(true); this.pump(); }
  }
  send(type, payload = {}) {
    const bytes = encode({ protocol_version: PROTOCOL_VERSION, type, session_id: this.sessionId, ...payload });
    if (type === 'user_chat' && payload.attachment && bytes.length > CHUNK) {
      if (!this.hello.chat_attachment_chunks) throw new Error('server must support chunked attachments above 1 MiB');
      for (let off = 0; off < bytes.length; off += CHUNK)
        this.ws.send(encode({ protocol_version: PROTOCOL_VERSION, type: 'user_chat_part', session_id: this.sessionId, offset: off, total_bytes: bytes.length, data: bytes.subarray(off, off + CHUNK) }));
    } else this.ws.send(bytes);
  }
  autoAdvance(enabled) { if (this.handshook) this.send('set_auto_advance', { enabled }); }
  // Sampling rides on EVERY observation / sensor-free chat, all four values (the UI's current ones; playground defaults
  // 0.1/10/0.6/25), so the engine never falls back to its own --sampling. Action T is clamped to action_temperature_max
  // and text top-k to text_top_k_max: the server's limits apply to what is sent, also to values chosen before its hello.
  decodeValues() {
    const o = this.options, m = this.caps.actionTempMax, k = this.caps.textTopKMax;
    return { text_temperature: +o.textTemperature, text_top_k: k != null ? Math.min(Math.round(o.textTopK), k) : Math.round(o.textTopK), action_temperature: m != null ? Math.min(+o.actionTemperature, m) : +o.actionTemperature, action_top_k: Math.round(o.actionTopK) };
  }
  decodeFields(textOnly = false) {
    const v = this.decodeValues(), out = { text_temperature: new F64(v.text_temperature), text_top_k: v.text_top_k };
    return textOnly ? out : { ...out, action_temperature: new F64(v.action_temperature), action_top_k: v.action_top_k };
  }
  // A slider change reaches the very next observation: the browser builds its own from options, and the server-side
  // pilot (robot loop, reasoning repeats) gets its template updated now, not at the next browser observation.
  pushSampling() { if (this.handshook && this.ws) this.send('pilot_sampling', this.decodeFields()); }
  noteSent(seq, v) {
    if (seq == null || !v) return; this.sent.set(seq, { tT: +v.text_temperature, tK: +v.text_top_k, aT: +v.action_temperature, aK: +v.action_top_k });
    if (this.sent.size > 256) this.sent.delete(this.sent.keys().next().value);
  }
  // The engine's applied values (debug fields) against what went out with that observation. With adaptive action
  // temperature (+0.1 after a repeated chunk up to 1.0, -0.1 otherwise down to the sent base) action T is anywhere
  // from the sent base to 1.0: after the cap it steps down off the base's 0.1 grid. Outside that is a mismatch.
  checkSampling(seq, f) {
    const ap = { tT: f['sampling.text_temperature'], tK: f['sampling.text_top_k'], aT: f['sampling.action_temperature'], aK: f['sampling.action_top_k'] };
    const sent = this.sent.get(seq), eq = (a, b) => Math.abs(a - b) < 1e-6, bad = [], rb = f['sampling.action_temperature_base'];
    if (!sent) return { seq, ap, sent: null, base: rb ?? null, adapt: null, bad: [`no record of what observation ${seq} carried`] };
    if (!eq(ap.tT, sent.tT)) bad.push(`text T ${ap.tT} ≠ sent ${sent.tT}`);
    if (ap.tK !== sent.tK) bad.push(`text top-k ${ap.tK} ≠ sent ${sent.tK}`);
    if (ap.aK !== sent.aK) bad.push(`action top-k ${ap.aK} ≠ sent ${sent.aK}`);
    const base = rb ?? sent.aT, d = ap.aT - base, adaptive = f['sampling.adaptive_action_temperature'] ?? true;
    if (rb != null && !eq(rb, sent.aT)) bad.push(`action T base ${rb} ≠ sent ${sent.aT}`);
    if (!(eq(d, 0) || (adaptive && d > 0 && ap.aT <= 1 + 1e-6))) bad.push(adaptive ? `action T ${ap.aT} is outside ${sent.aT}–1.0` : `action T ${ap.aT} ≠ sent ${sent.aT}`);
    return { seq, ap, sent, base, adapt: eq(d, 0) ? 0 : d, bad, reported: rb != null };
  }
  attachmentWire(a) {
    const out = { kind: a.kind, name: a.name, data: a.data }, sampled = a.kind === 'video' && (a.maxFps || a.maxRes);
    if (sampled && !this.caps.videoSampling) throw new Error('This server has no video sampling controls. Choose Auto.');
    if (sampled && a.maxFps) out.max_fps = new F64(a.maxFps);
    if (sampled && a.maxRes) out.max_resolution = a.maxRes.map(Math.round);
    return out;
  }
  async observationMessage({ manual, reuse, frame: given }) {
    const jpeg = this.caps.jpeg && this.options.jpeg !== false, cached = given || (reuse && this.lastFrame);
    // remote JPEG station: the relay captures pod-local (images_ref "live"), so no capture round trip first
    const live = !cached && this.station.remote && jpeg && this.options.pilot !== false;
    const frame = cached || (live ? this.station.liveFrame() : await this.station.capture(this.wireShapes, this.options, jpeg));
    if (live) this.station.onLiveFrame = f => this.turns.forEach(t => { if (t.frame === f) this.touch(t); });
    if (!frame.pending) frame.state ??= this.station.state(this.hello.state_dim);
    this.lastFrame = frame;  // frame.state is the chunk's anchor
    const seq = this.seq++; this.noteSent(seq, this.decodeValues());
    return {
      frame, seq, msg: {
        protocol_version: PROTOCOL_VERSION, type: 'observation', session_id: this.sessionId,
        observation_seq: seq, capture_time_ns: nowNs(), deadline_budget_ms: new F64(this.options.deadlineMs),
        ...(frame.pending ? { images_ref: 'live' } : frame.ref != null ? { images_ref: frame.ref } : { images: frame.wire }), ...(frame.jpeg ? { image_encoding: 'jpeg', jpeg_quality: Math.round(this.options.jpegQuality ?? 85) } : {}), ...(frame.pending ? {} : { state: frame.state }),
        manual, ...(this.options.minActionTurns && this.caps.turnOverride ? { minimum_action_turns: this.options.minActionTurns } : {}),
        ...this.decodeFields(), ...(this.caps.proprio ? { proprioception_enabled: this.options.proprio, proprioception_noise: this.options.proprio && this.options.proprioNoise } : {}),
      },
    };
  }
  async observe({ manual, reuse = false }) {
    if (!this.handshook) return;
    // repeat_reasoning_observation: the first action observation after a grounded chat is its frame
    const replay = this.options.repeatReasoning && !this.uploadGrounded ? this.chatFrame : null;
    this.chatFrame = null; this.uploadGrounded = false;  // an action observation opens a new dialogue boundary
    const { frame, seq, msg } = await this.observationMessage({ manual, reuse, frame: replay || undefined });
    // When the simulator changes a task prompt, pause for a user chat grounded on this frame. The next action reuses it.
    const p = frame.prompt;
    if (p && this.taskPrompt == null) this.taskPrompt = p;
    else if (p && p !== this.taskPrompt && this.running) {
      this.taskPrompt = p; this.pause(); this.resumeAfterChat = true; this.chatFrame = frame; msg.manual = true;
      this.chatPending = { text: p, frame, thinking: true, t0: performance.now() };
      this.addTurn({ kind: 'user', text: p, task: true, done: true, t0: performance.now(), frame });
      return this.send('user_chat', { text: p, observation: msg });
    }
    this.inflight = { seq, frame, t0: performance.now() };
    this.ws.send(encode(msg));
  }
  // Operator chat / VQA / ICL demo (user_chat), with grounded user messages:
  // a paused dialogue has one visual/proprio grounding, so text follow-ups reuse its frame; an upload without
  // the observation is sensor-free and keeps later follow-ups sensor-free until the robot acts again; an upload
  // with the observation (robot VQA, ICL demo) captures a fresh one. Text sampling rides on the observation,
  // or on the chat when sensor-free. The server pauses auto-advance; callers resume explicitly.
  async chat(text, { attachment, includeObservation = false, enableThinking = true } = {}) {
    if (!this.handshook) await this.connect(text);
    const c = this.caps;
    if (!enableThinking && !c.noThink) throw new Error('This server cannot disable reasoning for a reply.');
    if (attachment && !c.attachments) throw new Error('This server does not accept chat attachments.');
    if (includeObservation && !attachment) includeObservation = false;
    if (attachment && includeObservation && !c.attachObs) throw new Error('This server does not accept uploads with a robot observation.');
    const payload = { text }, sensorFree = (!!attachment || this.uploadGrounded) && !includeObservation;
    let frame = null;
    if (!sensorFree) {
      const reuse = this.chatFrame && !includeObservation ? this.chatFrame : null;
      const o = await this.observationMessage({ manual: true, frame: reuse });
      payload.observation = o.msg; frame = this.chatFrame = o.frame;
    } else Object.assign(payload, this.decodeFields(true));
    if (attachment) { this.uploadGrounded = true; this.chatFrame = null; }
    if (!enableThinking) payload.enable_thinking = false;
    if (attachment) payload.attachment = this.attachmentWire(attachment);
    this.chatPending = { text, frame, attachment, thinking: enableThinking, t0: performance.now() };
    this.addTurn({ kind: 'user', text, attachment: attachment && { kind: attachment.kind, name: attachment.name, url: attachment.url }, done: true, t0: performance.now(), frame });
    this.send('user_chat', payload);
  }
  async prefill(reasoning, author = 'operator') {
    // In-context learning: append an authored assistant turn grounded on the current observation.
    if (!this.caps.prefill) throw new Error('server does not advertise assistant_prefill');
    const resume = this.running; this.pause(); await this.waitIdle();
    const o = await this.observationMessage({ manual: true });
    this.chatFrame = o.frame; this.uploadGrounded = false;
    const requestId = uid().slice(0, 16);
    this.prefillPending = { requestId, resume };
    this.addTurn({ kind: 'prefill', text: reasoning, author, requestId, frame: o.frame, done: false, t0: performance.now() });
    this.send('assistant_prefill', { request_id: requestId, reasoning, author, observation: o.msg });
  }
  async reset(opts = {}) { if (!this.handshook) return this.station.reset?.(opts); this.pause(); await this.waitIdle(); await this.station.reset?.(opts); this.send('reset_episode'); }
  close() { const ws = this.ws; if (this.handshook) { try { this.send('close_episode'); } catch { } } this.handshook = false; this.setState('closed'); this.ws = null; this.linkReady = null; setTimeout(() => ws?.close(), 300); }
  // What ends an episode can come while a turn is open (the model declares the task done inside a reasoning turn, an
  // error, a lost connection): its text_done or chunk will not follow. The turn keeps what it showed and is closed as
  // cut, with the reason and without the reply or chunk event: it is not spoken, timed or acted on.
  settle(reason, t = performance.now()) { for (const turn of this.turns) if (!turn.done) { Object.assign(turn, { done: true, cut: reason, tDone: t }); this.touch(turn); } }
  fail(message) { this.inflight = null; this.handshook = false; this.chatPending = null; this.prefillPending = null; this.settle('disconnected'); this.addTurn({ kind: 'error', text: message, done: true, t0: performance.now() }); this.setState('error'); }

  receive(m) {
    const t = performance.now();
    switch (m.type) {
      case 'debug': {
        Object.assign(this.debug, m.fields); const turn = this.byTurn.get(m.turn_id);
        if ('tokens.in' in m.fields) this.syncTokens(m.fields);
        if (turn && 'sampling.action_temperature' in m.fields) this.lastSampling = turn.sampling = { ...this.checkSampling(turn.obsSeq, m.fields), turn: m.fields['server.turn'] };
        if (turn) { turn.debug = { ...(turn.debug || {}), ...m.fields }; this.touch(turn); }
        return this.emit('debug', m);
      }
      case 'auto_advance_state': return this.emit('auto', m.enabled);
      case 'observation_status':
        if (['rejected', 'stale'].includes(m.status) && this.inflight?.seq === m.observation_seq) {
          // Expected when our own pause / chat discards the pending automatic observation; else worth a note.
          if (this.running && !this.chatPending) this.addTurn({ kind: 'system', text: `Observation ${m.observation_seq} ${m.status}`, done: true, t0: t });
          this.inflight = null; setTimeout(() => this.pump(), 200);
        }
        return;
      case 'chat_started': {
        const c = this.chatPending || {};
        this.addTurn({ id: m.turn_id, kind: 'chat', obsSeq: m.observation_seq, text: '', done: false, t0: c.t0 || t, frame: c.frame, thinking: c.thinking !== false, attachment: c.attachment?.name, attachmentUrl: c.attachment?.url, attachmentKind: c.attachment?.kind });
        return;
      }
      case 'prefill_applied': {
        const p = this.turns.find(x => x.requestId === m.request_id);
        if (p) { p.done = true; p.id = m.turn_id; p.tokens = m.token_ids.length; p.tDone = t; this.touch(p); }
        const resume = this.prefillPending?.resume; this.prefillPending = null; if (resume) this.start();
        return;
      }
      case 'route': {
        let turn = this.byTurn.get(m.turn_id);
        if (!turn) {
          const f = this.inflight || {};
          turn = this.addTurn({ id: m.turn_id, kind: m.route === 'action' ? 'act' : 'think', obsSeq: m.observation_seq, text: '', done: false, t0: f.t0 || t, frame: f.frame });
        }
        turn.tRoute = t; this.touch(turn); return;
      }
      case 'text_delta': {
        const turn = this.byTurn.get(m.turn_id); if (!turn) return;
        turn.tFirst ??= t; turn.text += m.text; turn.tokens = (turn.tokens || 0) + m.token_ids.length; this.tok.live += m.token_ids.length; this.touch(turn); return;
      }
      case 'text_done': {
        const turn = this.byTurn.get(m.turn_id); if (!turn) return;
        turn.done = true; turn.cut = null; turn.tDone = t; this.recordTiming(turn); this.touch(turn); this.emit('reply', turn);
        if (turn.kind === 'chat') {
          this.chatPending = null;
          if (this.resumeAfterChat) { this.resumeAfterChat = false; this.start(); }
        } else { this.inflight = null; if (this.running && !m.piloted) this.observe({ manual: false, reuse: true }); }  // reasoning -> act on same frame
        return;
      }
      case 'action_chunk': {
        if (m.link) { this.link = m.link; this.emit('link', m.link); }
        const turn = this.byTurn.get(m.turn_id); if (!turn) return;
        Object.assign(turn, { done: true, cut: null, tDone: t, actions: m.actions, timing: m.timing, tokens: m.token_ids?.length });
        this.tok.live += m.token_ids?.length || 0;
        this.recordTiming(turn); this.touch(turn); this.emit('chunk', turn);
        this.inflight = null;
        if (m.piloted) { turn.piloted = true; return; }  // the server is executing it
        this.executeChunk(turn); return;
      }
      case 'pilot_observation': {
        this.seq = Math.max(this.seq, m.observation_seq + 1); this.inflight = { seq: m.observation_seq, frame: null, t0: t }; this.noteSent(m.observation_seq, m.sampling);
        (m.frame_ref == null ? Promise.resolve(this.lastFrame) : this.station.pilotFrame(m.frame_ref)).then(frame => {
          if (!frame) return; frame.state ??= this.station.state(this.hello.state_dim); this.lastFrame = frame;
          if (this.inflight?.seq === m.observation_seq) this.inflight.frame = frame;
          const turn = this.turns.find(x => x.obsSeq === m.observation_seq && !x.frame); if (turn) { turn.frame = frame; this.touch(turn); }
        });
        return;
      }
      case 'task_prompt':  // the pod-side loop relayed the simulator's new task prompt as a grounded chat
        this.taskPrompt = m.text;
        this.addTurn({ kind: 'user', text: m.text, task: true, done: true, t0: t, obsSeq: m.observation_seq, frame: this.lastFrame });
        return;
      case 'pilot_sampling_applied':  // the pod-side loop took the change: every observation from this seq carries it
        this.samplingFrom = { seq: m.from_observation_seq, v: m.sampling }; return this.emit('debug', { fields: {} });
      case 'pilot_stopped':
        this.inflight = null; if (m.link) this.emit('link-held', m.link);
        this.addTurn({ kind: 'error', text: `station: ${m.reason}`, done: true, t0: t }); this.pause(); return;
      case 'episode_started':
        this.taskPrompt = null;  // the episode's first capture sets its starting task prompt
        if (m.reset) { this.tok = { in: this.tok.in == null ? null : 0, out: 0, live: 0 }; this.turns = []; this.byTurn.clear(); this.seq = 0; this.sent.clear(); this.lastSampling = this.samplingFrom = null; this.lastFrame = this.chatFrame = null; this.uploadGrounded = false; this.inflight = null; this.chatPending = null; this.emit('reset'); this.addTurn({ kind: 'system', text: 'Episode reset. Conversation cleared.', done: true, t0: t }); this.setState('ready'); }
        return;
      case 'episode_closed':
        this.chatPending = null; this.resumeAfterChat = false; this.inflight = null; this.prefillPending = null;
        this.settle(m.reason === 'task_done' ? 'task_done' : 'closed', t);
        this.addTurn({ kind: 'system', text: m.reason === 'task_done' ? 'Model declared the task done.' : 'Episode closed.', done: true, t0: t });
        this.handshook = false; this.setState('closed'); return;
      case 'error':
        // Turn-level errors keep the session; a protocol error is followed by a socket close (-> fail).
        this.chatPending = null; this.resumeAfterChat = false; this.inflight = null; this.prefillPending = null;
        this.settle('error', t);  // (a turn that does finish after an error the session survives is whole again)
        this.addTurn({ kind: 'error', text: `${m.code}: ${m.message}`, done: true, t0: t });
        const running = this.running;
        if (this.running) this.pause();
        if (m.context_limit) this.emit('context_limit', { message: m.message, homing: !!m.pilot_homing, running });  // tagged by server.py
        return;
    }
  }
}

const sleep = ms => new Promise(r => setTimeout(r, ms));
