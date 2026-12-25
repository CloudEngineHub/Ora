"""Replay consecutive playground episodes with a local relay and no model server."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.cpu
@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js to run the playground client")
def test_turn_ids_restart_with_the_episode_but_survive_relay_resume(tmp_path):
    static = Path(__file__).resolve().parents[2] / "playground/static"
    (tmp_path / "package.json").write_text('{"type":"module"}')
    for name in ("protocol.js", "link.js", "msgpack.js"):
        shutil.copy(static / name, tmp_path / name)
    script = """
import assert from 'node:assert/strict';
import { webcrypto } from 'node:crypto';
import { RelayLink } from './link.js';
import { encode } from './msgpack.js';
import { ModelSession } from './protocol.js';

globalThis.crypto ??= webcrypto;
globalThis.location = { origin: 'http://localhost' };
globalThis.window = {};
const socket = { readyState: 1, send() {} };
function hello(link) {
  link.onMessage(encode({ type: 'server_hello', decode_options_override: true }));
  link.onMessage(encode({ type: 'episode_started' }));
}
RelayLink.prototype.connect = async function () { this.attach(socket, false); hello(this); };
const s = new ModelSession({ options: { pilot: false }, station: { cameraShapes: () => [] } });
s.emit = () => {};
let observations = 0;
s.observe = () => { s.inflight = { seq: observations++ }; };
const route = () => s.receive({ type: 'route', turn_id: 0, route: 'text', observation_seq: s.inflight.seq });
const delta = text => s.receive({ type: 'text_delta', turn_id: 0, text, token_ids: [7] });
const replies = () => s.turns.filter(t => t.kind === 'think').map(t => t.text);

await s.instruct('one');
route();
delta('first ');
s.receive({ type: 'episode_closed', reason: 'task_done' });
s.ws.onClose({ code: 1000 });
await s.instruct('two');
assert.equal(observations, 2);
route();
delta('sec');
s.ws.attach(socket, true);  // same engine episode, more text for the current turn
delta('ond');
assert.deepEqual(replies(), ['first ', 'second']);

// If the relay lost the upstream socket, the replacement episode also starts at turn 0.
const reconnect = s.rehandshake();
hello(s.ws);
await reconnect;
route();
delta('third');
assert.deepEqual(replies(), ['first ', 'second', 'third']);
assert.equal(s.turns.filter(t => !t.done).length, 1);
"""
    subprocess.run(["node", "--input-type=module"], input=script, cwd=tmp_path, text=True, timeout=15, check=True)
