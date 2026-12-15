"""Voice for the playground: one process keeps a speech recognizer (Whisper, faster-whisper) and a neural voice (Kokoro)
loaded on one GPU and serves every browser session over a loopback websocket. Many clients share both models:
recordings waiting at the same moment are recognized as one batch, replies are spoken one sentence per client in turn.

  python ora/playground/voice_worker.py --port 8779 [--stt large-v3-turbo] [--voice af_heart] [--device cuda]
  (about 2.5 GB of GPU memory in all, the same for one client or ten)
  ... --stt-url http://127.0.0.1:8000/v1   recognize on an OpenAI-compatible /audio/transcriptions server instead

Weights come from the Hugging Face cache (HF_HOME). A part that cannot load is reported off in the hello.

Protocol (JSON text frames, audio in binary frames; ids are the client's, unique per socket):
  hello      <- {"type":"hello","transcribe":bool,"speak":bool,"stt":name,"tts":name,"voices":[..],"voice":name,"rate":24000}
  dictation  -> {"op":"audio","id":ID,"final":bool} then ONE binary frame: the next piece of the recording, in order
                (MediaRecorder's webm/opus timeslices as they come, or anything ffmpeg reads; may be empty on final)
             <- {"type":"text","id":ID,"final":bool,"text":str,"seconds":heard,"level":peak dB of full scale,"ms":server time}
                A partial is the text of the whole recording so far. While the recognizer is busy only the newest
                state of a recording waits (older partials are skipped); the final is always recognized.
  speech     -> {"op":"speak","id":ID,"text":str,"voice":name?,"speed":1.0?}
             <- {"type":"speech","id":ID,"seq":n,"text":sentence,"ms":server time} then ONE binary frame: that
                sentence as a WAV file (PCM16 mono 24 kHz); after the last one {"type":"done","id":ID}
             -> {"op":"cancel","id":ID}   drops the sentences not spoken yet (-> done)
  errors     <- {"type":"error","id":ID,"message":str}
  stats      -> {"op":"stats"}  <- {"type":"stats",...}   batches / recordings / skipped partials / sentences so far
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import ctypes
import glob
import io
import json
import math
import os
import re
import site
import time
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

RATE_IN, RATE_OUT, MAX_SECONDS, PAD = 16000, 24000, 30, 3200  # recognizer / voice Hz, one Whisper window, 0.2 s around speech
VOICES = ("af_heart", "af_bella", "am_michael", "am_fenrir", "bf_emma", "bm_george")
SENTENCE = re.compile(r"(?<=[.!?;:])\s+|\n+")
WORDS = "gripper, bin, drawer, mug, mug rack, dish rack, plate, bowl, bottle, block, tower, cube, lid, left arm, right arm"


def cuda_libs() -> None:
    """CTranslate2 wants cuBLAS / cuDNN on the loader path; the pip wheels (nvidia-*-cu12) are not, so load them here."""
    for root in site.getsitepackages():
        for name in ("cublas/lib/libcublasLt.so.*", "cublas/lib/libcublas.so.*", "cudnn/lib/libcudnn*.so.*"):
            for lib in sorted(glob.glob(os.path.join(root, "nvidia", name))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def decode(blob: bytes, whole: bool = False) -> np.ndarray:
    """Any container PyAV reads -> 16 kHz mono float32. A recording still being written ends mid-packet: what decoded
    until there is kept (nothing readable in a short piece: silence so far). ``whole``: the recording is complete, so
    audio that cannot be read at all is an error, never silence."""
    import av

    out = []
    try:
        with av.open(io.BytesIO(blob), mode="r") as box:
            rs = av.AudioResampler(format="s16", layout="mono", rate=RATE_IN)
            for frame in box.decode(audio=0):
                out += [f.to_ndarray().reshape(-1) for f in rs.resample(frame)]
            out += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
    except Exception:  # noqa: BLE001 - the truncated tail
        if not out and (whole or len(blob) > 1 << 15):
            raise
    a = np.concatenate(out) if out else np.zeros(0, np.int16)
    return a[: MAX_SECONDS * RATE_IN].astype(np.float32) / 32768.0


def level(a: np.ndarray) -> float:
    """Peak level in dB of full scale (-100: digital silence): what the microphone delivered."""
    return round(20 * math.log10(max(float(np.abs(a).max(initial=0.0)), 1e-5)), 1)


def wav(pcm: np.ndarray, rate: int) -> bytes:
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
    return f.getvalue()


class Whisper:
    """faster-whisper (CTranslate2). prepare() is the CPU part of one recording (any thread): decode, cut to the voiced
    span (silence makes Whisper invent text), log-mel features. recognize() is the GPU part of a whole round: the
    recordings go through the encoder and the decoder as one batch."""

    def __init__(self, name: str, device: str, compute: str, language: str, words: str, beam: int, window: int):
        from faster_whisper import WhisperModel
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        if device == "cuda":
            cuda_libs()
        self.name, self.model, self.pad = name, WhisperModel(name, device=device, compute_type=compute if device == "cuda" else "int8"), pad_or_trim
        tok = Tokenizer(self.model.hf_tokenizer, self.model.model.is_multilingual, task="transcribe", language=language)
        self.prompt = self.model.get_prompt(tok, [], without_timestamps=True, hotwords=words or None)
        self.options = dict(beam_size=beam, suppress_blank=True, suppress_tokens=get_suppressed_tokens(tok, [-1]), return_scores=True, return_no_speech_prob=True)
        self.text, self.spans = lambda ids: tok.decode(ids).strip(), lambda a: get_speech_timestamps(a, VadOptions(min_silence_duration_ms=400))
        # Whisper hears 30 s windows (3000 frames); speech that fits a shorter one is encoded in that (3x less GPU at 15 s)
        self.short = min(3000, max(500, window * 100))
        self.prepare(wav(_tone(), RATE_IN)), self.recognize([self.features(_tone())] * 2)  # load the VAD, warm the GPU (the first call takes seconds)

    def features(self, a: np.ndarray) -> np.ndarray:
        return self.pad(self.model.feature_extractor(a)[..., :-1], self.short if len(a) <= (self.short - 200) * 160 else 3000)

    def prepare(self, blob: bytes, whole: bool = False):
        a = decode(blob, whole and bool(blob))
        spans = self.spans(a) if len(a) >= RATE_IN // 5 else []
        return len(a) / RATE_IN, self.features(a[max(0, spans[0]["start"] - PAD) : spans[-1]["end"] + PAD]) if spans else None, level(a)

    def recognize(self, items: list) -> list[str]:
        texts = [""] * len(items)
        for frames in {f.shape[-1] for f in items}:  # one batch per window length
            ids = [i for i, f in enumerate(items) if f.shape[-1] == frames]
            limit = len(self.prompt) + frames // 12  # tokens: far over any speech of that length, short of a runaway
            for i, r in zip(ids, self.model.model.generate(self.model.encode(np.stack([items[i] for i in ids])), [self.prompt] * len(ids), max_length=limit, **self.options)):
                quiet = r.no_speech_prob > 0.6 and r.scores[0] < -1.0  # the model itself says: no speech
                texts[i] = "" if quiet else self.text(r.sequences_ids[0])
        return texts


class Remote:
    """An OpenAI-compatible speech server (POST {url}/audio/transcriptions, e.g. vLLM serving a Whisper model): one
    request per recording, a round's requests sent together (that server batches them)."""

    def __init__(self, url: str, name: str, language: str, words: str):
        self.url, self.name, self.language, self.words, self.pool = url.rstrip("/"), name, language, words, ThreadPoolExecutor(32)

    def prepare(self, blob: bytes, whole: bool = False):
        a = decode(blob, whole and bool(blob))
        return len(a) / RATE_IN, a if len(a) >= RATE_IN // 5 else None, level(a)

    def one(self, a: np.ndarray) -> str:
        mark, fields = uuid.uuid4().hex, {"model": self.name, "language": self.language, "response_format": "json", "temperature": "0"}
        if self.words:
            fields["prompt"] = self.words
        body = b"".join(f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
        body += f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav(a, RATE_IN) + f"\r\n--{mark}--\r\n".encode()
        req = urllib.request.Request(f"{self.url}/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={mark}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r).get("text", "").strip()

    def recognize(self, items: list) -> list[str]:
        return list(self.pool.map(self.one, items))


class Kokoro:
    """Kokoro-82M: one sentence -> PCM at 24 kHz. A voice's first letter is its accent (a: American, b: British)."""

    name = "kokoro-82m"

    def __init__(self, device: str, voice: str):
        from kokoro import KModel, KPipeline

        self.model, self.pipes, self.device, self.KPipeline = KModel(repo_id="hexgrad/Kokoro-82M").to(device).eval(), {}, device, KPipeline
        self.voices = [v for v in dict.fromkeys((voice, *VOICES)) if self._load(v)]
        if voice not in self.voices:
            raise RuntimeError(f"voice {voice} did not load")
        self("Ready.", voice, 1.0)

    def _pipe(self, voice: str):
        if voice[0] not in self.pipes:
            self.pipes[voice[0]] = self.KPipeline(lang_code=voice[0], repo_id="hexgrad/Kokoro-82M", model=self.model)
        return self.pipes[voice[0]]

    def _load(self, voice: str) -> bool:
        try:
            self._pipe(voice).load_voice(voice)
            return True
        except Exception:  # noqa: BLE001 - that voice is not offered
            return False

    def __call__(self, text: str, voice: str, speed: float) -> np.ndarray:
        parts = [r.audio.detach().float().cpu().numpy() for r in self._pipe(voice)(text, voice=voice, speed=speed, split_pattern=None) if r.audio is not None]
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def _tone() -> np.ndarray:
    t = np.arange(RATE_IN) / RATE_IN
    return (0.2 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 3 * t)).astype(np.float32)


def sentences(text: str, limit: int = 240) -> list[str]:
    out = []
    for s in filter(None, (x.strip() for x in SENTENCE.split(text))):
        while len(s) > limit:  # a very long sentence: cut at a comma or a space
            k = max(s.rfind(", ", 0, limit), s.rfind(" ", 0, limit))
            k = k + 1 if k > 0 else limit
            out.append(s[:k].strip())
            s = s[k:].strip()
        if s:
            out.append(s)
    return out


class Voice:
    def __init__(self, stt, tts, voice: str, batch: int):
        self.stt, self.tts, self.voice, self.batch = stt, tts, voice, batch
        self.streams: dict = {}  # (socket, id) -> recording: data so far, dirty (unheard audio), final, since
        self.replies: collections.OrderedDict = collections.OrderedDict()  # socket -> its sentences; one per socket per round
        self.heard, self.said, self.dropped = asyncio.Event(), asyncio.Event(), set()  # dropped: cancelled (socket, id)
        self.cpu, self.ear, self.mouth = ThreadPoolExecutor(8, "voice-decode"), ThreadPoolExecutor(1, "voice-stt"), ThreadPoolExecutor(1, "voice-tts")
        self.count = dict(batches=0, recordings=0, skipped=0, sentences=0, largest=0)
        self.hello = {"type": "hello", "transcribe": stt is not None, "speak": tts is not None, "stt": getattr(stt, "name", None),
                      "tts": getattr(tts, "name", None), "voices": getattr(tts, "voices", []), "voice": voice, "rate": RATE_OUT}  # fmt: skip

    @staticmethod
    async def send(ws, head: dict, data: bytes | None = None) -> None:
        try:
            await ws.send(json.dumps(head))
            if data is not None:
                await ws.send(data)
        except Exception:  # noqa: BLE001 - that client left
            pass

    async def listen(self) -> None:
        """Recognizer rounds: every recording with unheard audio (finals first, then the longest waiting), newest state only."""
        loop = asyncio.get_running_loop()
        while True:
            await self.heard.wait()
            self.heard.clear()
            while due := sorted((s for s in self.streams.values() if s["dirty"]), key=lambda s: (not s["final"], s["since"]))[: self.batch]:
                t0, jobs = time.perf_counter(), [(s, bytes(s["data"]), s["final"]) for s in due]
                for s in due:
                    s["dirty"] = False
                ready = await asyncio.gather(*(loop.run_in_executor(self.cpu, self.stt.prepare, blob, final) for _, blob, final in jobs), return_exceptions=True)
                texts = [r if isinstance(r, Exception) else "" for r in ready]  # unreadable audio fails that recording only
                good = [k for k, r in enumerate(ready) if not isinstance(r, Exception) and r[1] is not None]  # the rest: no speech yet
                try:
                    for k, text in zip(good, await loop.run_in_executor(self.ear, self.stt.recognize, [ready[k][1] for k in good]) if good else ()):
                        texts[k] = text
                except Exception as exc:  # noqa: BLE001 - the recognizer failed: reported to the round
                    texts = [exc] * len(jobs)
                self.count.update(batches=self.count["batches"] + 1, recordings=self.count["recordings"] + len(jobs), largest=max(self.count["largest"], len(jobs)))
                ms = round((time.perf_counter() - t0) * 1e3, 1)
                for k, (s, _, final) in enumerate(jobs):
                    if final:
                        self.streams.pop(s["key"], None)
                    if isinstance(texts[k], Exception):
                        await self.send(s["ws"], {"type": "error", "id": s["id"], "message": f"{type(texts[k]).__name__}: {texts[k]}"[:300]})
                    else:
                        seconds, _, peak = ready[k]
                        await self.send(s["ws"], {"type": "text", "id": s["id"], "final": final, "text": texts[k], "seconds": round(seconds, 2), "level": peak, "ms": ms})
                    if final:  # one line per recording, never its words
                        r = texts[k]
                        print(f"[voice] dictation: {type(r).__name__}: {r}"[:200] if isinstance(r, Exception) else f"[voice] dictation: {ready[k][0]:.1f} s, peak {ready[k][2]:.0f} dB, {len(r)} chars, {ms:.0f} ms", flush=True)

    async def talk(self) -> None:
        """Voice rounds: one sentence for each client with a reply waiting, in turn (a long reply cannot hold back another's first sentence)."""
        loop = asyncio.get_running_loop()
        while True:
            await self.said.wait()
            self.said.clear()
            while self.replies:
                ws, q = next(iter(self.replies.items()))
                job = q.popleft()
                self.replies.move_to_end(ws)
                if not q:
                    del self.replies[ws]
                t0 = time.perf_counter()
                try:
                    pcm = await loop.run_in_executor(self.mouth, self.tts, job["text"], job["voice"], job["speed"])
                    self.count["sentences"] += 1
                    if (ws, job["id"]) in self.dropped:  # cancelled while it was being spoken
                        continue
                    await self.send(ws, {"type": "speech", "id": job["id"], "seq": job["seq"], "text": job["text"], "ms": round((time.perf_counter() - t0) * 1e3, 1)}, wav(pcm, RATE_OUT))
                except Exception as exc:  # noqa: BLE001
                    await self.send(ws, {"type": "error", "id": job["id"], "message": f"{type(exc).__name__}: {exc}"[:300]})
                if job["last"]:
                    await self.send(ws, {"type": "done", "id": job["id"]})

    def piece(self, ws, head: dict, data: bytes) -> None:
        key = (ws, head.get("id"))
        s = self.streams.setdefault(key, {"key": key, "ws": ws, "id": head.get("id"), "data": bytearray(), "dirty": False, "final": False, "since": 0.0})
        s["data"] += data
        self.count["skipped"] += s["dirty"]
        if not s["dirty"]:
            s["since"] = time.perf_counter()
        s["dirty"], s["final"] = True, s["final"] or bool(head.get("final"))
        self.heard.set()

    def speak(self, ws, m: dict) -> bool:
        parts, voice = sentences(str(m.get("text", ""))), m.get("voice") if m.get("voice") in self.tts.voices else self.voice
        q = self.replies.setdefault(ws, collections.deque())
        q.extend({"id": m.get("id"), "seq": i, "text": s, "voice": voice, "speed": float(m.get("speed") or 1.0), "last": i == len(parts) - 1} for i, s in enumerate(parts))
        if not q:
            del self.replies[ws]
        self.said.set()
        return bool(parts)

    async def serve(self, ws) -> None:
        await self.send(ws, self.hello)
        head = None
        try:
            async for m in ws:
                if isinstance(m, (bytes, bytearray)):
                    if head is not None:
                        self.piece(ws, head, m)
                    head = None
                    continue
                m = json.loads(m)
                op, off = m.get("op"), {"type": "error", "id": m.get("id"), "message": "not available on this host"}
                if op == "audio":
                    head = m if self.stt is not None else await self.send(ws, off)
                elif op == "speak":
                    if self.tts is None:
                        await self.send(ws, off)
                    elif not self.speak(ws, m):
                        await self.send(ws, {"type": "done", "id": m.get("id")})
                elif op == "cancel":
                    q = self.replies.get(ws)
                    self.dropped.add((ws, m.get("id")))
                    if q is not None:
                        self.replies[ws] = collections.deque(j for j in q if j["id"] != m.get("id"))
                        if not self.replies[ws]:
                            del self.replies[ws]
                    await self.send(ws, {"type": "done", "id": m.get("id")})
                elif op == "stats":
                    await self.send(ws, {"type": "stats", **self.count, "open": len(self.streams)})
        finally:
            self.replies.pop(ws, None)
            self.dropped = {k for k in self.dropped if k[0] is not ws}
            for key in [k for k in self.streams if k[0] is ws]:
                del self.streams[key]


def load(what: str, make):
    try:
        t0, part = time.perf_counter(), make()
        print(f"[voice] {what}: {getattr(part, 'name', '')} ready in {time.perf_counter() - t0:.1f}s", flush=True)
        return part
    except Exception as exc:  # noqa: BLE001 - that part is off, the other still serves
        print(f"[voice] {what} unavailable: {type(exc).__name__}: {exc}"[:400], flush=True)
        return None


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8779)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--stt", default="large-v3-turbo", help="faster-whisper model (or its name on --stt-url); 'none' turns dictation off")
    p.add_argument("--stt-url", help="OpenAI-compatible base URL (.../v1) to recognize on instead of this process")
    p.add_argument("--compute", default="int8_float16", help="CTranslate2 type on the GPU: int8 weights + float16 math (least memory, same text) or float16")
    p.add_argument("--language", default="en")
    p.add_argument("--words", default=WORDS, help="vocabulary the recognizer is biased to ('' for none)")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--batch", type=int, default=16, help="most recordings in one recognizer round")
    p.add_argument("--window", type=int, default=15, help="seconds the recognizer encodes for speech that fits (30: always Whisper's full window)")
    p.add_argument("--tts", default="kokoro", choices=("kokoro", "none"))
    p.add_argument("--voice", default="af_heart")
    a = p.parse_args()
    import websockets

    stt = None if a.stt == "none" else load("dictation", lambda: Remote(a.stt_url, a.stt, a.language, a.words) if a.stt_url else Whisper(a.stt, a.device, a.compute, a.language, a.words, a.beam, a.window))
    tts = None if a.tts == "none" else load("speech", lambda: Kokoro(a.device, a.voice))
    voice = Voice(stt, tts, a.voice, a.batch)
    async with websockets.serve(voice.serve, a.host, a.port, max_size=32 << 20, compression=None):
        print(f"VOICE_READY ws://{a.host}:{a.port} dictation={voice.hello['stt']} speech={voice.hello['tts']} voices={voice.hello['voices']}", flush=True)
        await asyncio.gather(voice.listen(), voice.talk())


if __name__ == "__main__":
    asyncio.run(main())
