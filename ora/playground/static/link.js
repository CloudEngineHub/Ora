// A WebSocket to the UI host that survives network blips: any close the host did not announce is transient. The
// link reconnects at once with the same id (backoff after that) and the host re-attaches it to the same upstream,
// replaying what arrived meanwhile (server.py Link): the model episode and the robot loop never notice. Sends queue
// while down.
// Text frames are host control: {relay_link: {resumed}} on every attach, {relay_closed: {code, reason}} before a
// real close (upstream ended). onMessage gets binary frames; onAttach(resumed, first); onClose({code, reason}).
const BACKOFF = [0, 150, 400, 1000, 2000, 4000];
export class RelayLink {
  constructor(url, { onMessage, onAttach, onClose, giveUpMs = 90000 }) {
    Object.assign(this, { url, onMessage, onAttach, onClose, giveUpMs });
    this.id = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)).replace(/-/g, '').slice(0, 24);
    this.queue = []; this.ws = null; this.tries = 0; this.closed = false; this.attached = 0; this.downSince = null;
  }
  get open() { return this.ws?.readyState === 1; }
  // Resolves on the first attach; rejects if the host is unreachable.
  connect() { return new Promise((res, rej) => { this.first = { res, rej }; this.dial(); }); }
  dial() {
    const ws = new WebSocket(`${this.url}${this.url.includes('?') ? '&' : '?'}link=${this.id}`); ws.binaryType = 'arraybuffer';
    ws.onmessage = e => {
      if (typeof e.data !== 'string') return this.closed || this.onMessage(e.data);  // a replaced socket's last frames count too
      const c = JSON.parse(e.data);
      if (c.relay_link) return this.attach(ws, c.relay_link.resumed);
      if (c.relay_closed) ws.relayClosed = c.relay_closed;
    };
    ws.onclose = e => this.lost(ws, e);
    this.ws = ws;
  }
  attach(ws, resumed) {
    this.ws = ws; this.tries = 0; this.downSince = null;
    for (const b of this.queue.splice(0)) ws.send(b);
    const first = this.attached++ === 0; this.onAttach?.(resumed, first);
    if (first) this.first?.res();
  }
  lost(ws, e) {
    if (ws !== this.ws || this.closed) return;
    const real = ws.relayClosed || (e.code === 1008 || e.code === 4001 ? { code: e.code, reason: e.reason } : null);
    if (real || (!this.attached && this.tries >= 2)) {
      this.closed = true;
      if (!this.attached) return this.first?.rej(new Error(real?.reason || 'cannot reach the UI host'));
      return this.onClose?.(real || { code: e.code, reason: e.reason });
    }
    this.downSince ??= performance.now();
    if (performance.now() - this.downSince > this.giveUpMs) { this.closed = true; return this.onClose?.({ code: e.code, reason: e.reason || 'connection lost' }); }
    setTimeout(() => !this.closed && this.dial(), BACKOFF[Math.min(this.tries++, BACKOFF.length - 1)]);
  }
  send(bytes) { if (this.open && this.attached) this.ws.send(bytes); else this.queue.push(bytes); }
  close() { this.closed = true; try { this.ws?.close(); } catch { } }
}
