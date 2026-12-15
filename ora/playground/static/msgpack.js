// Minimal MsgPack codec for the streaming wire format (ora/robot/protocol.py) (ndarrays travel as {__ndarray__, data, dtype, shape}).
// Integers stay integers (BigInt -> 64-bit), other numbers are float64, Uint8Array is bin.
export class F64 { constructor(v) { this.v = v; } }  // force a float for an integral value

export function encode(value) {
  const out = []; let buf = new Uint8Array(1 << 16), n = 0;
  const grow = k => { if (n + k > buf.length) { const b = new Uint8Array(Math.max(buf.length * 2, n + k)); b.set(buf); buf = b; } };
  const u8 = (...xs) => { grow(xs.length); for (const x of xs) buf[n++] = x; };
  const dv = k => { grow(k); const v = new DataView(buf.buffer, n, k); n += k; return v; };
  const bytes = b => { grow(b.length); buf.set(b, n); n += b.length; };
  const str = s => {
    const b = new TextEncoder().encode(s), l = b.length;
    if (l < 32) u8(0xa0 | l); else if (l < 256) u8(0xd9, l); else if (l < 65536) { u8(0xda); dv(2).setUint16(0, l); } else { u8(0xdb); dv(4).setUint32(0, l); }
    bytes(b);
  };
  const enc = v => {
    if (v === null || v === undefined) return u8(0xc0);
    if (v === true) return u8(0xc3);
    if (v === false) return u8(0xc2);
    if (v instanceof F64) { u8(0xcb); return dv(8).setFloat64(0, v.v); }
    if (typeof v === 'bigint') { if (v >= 0n) { u8(0xcf); dv(8).setBigUint64(0, v); } else { u8(0xd3); dv(8).setBigInt64(0, v); } return; }
    if (typeof v === 'number') {
      if (Number.isInteger(v) && Math.abs(v) <= Number.MAX_SAFE_INTEGER) {
        if (v >= 0 && v < 128) return u8(v);
        if (v < 0 && v >= -32) return u8(v & 0xff);
        if (v >= 0 && v < 2 ** 32) { u8(0xce); return dv(4).setUint32(0, v); }
        if (v < 0 && v >= -(2 ** 31)) { u8(0xd2); return dv(4).setInt32(0, v); }
        u8(0xd3); return dv(8).setBigInt64(0, BigInt(v));
      }
      u8(0xcb); return dv(8).setFloat64(0, v);
    }
    if (typeof v === 'string') return str(v);
    if (v instanceof Uint8Array) { const l = v.length; if (l < 256) u8(0xc4, l); else if (l < 65536) { u8(0xc5); dv(2).setUint16(0, l); } else { u8(0xc6); dv(4).setUint32(0, l); } return bytes(v); }
    if (ArrayBuffer.isView(v)) return enc(ndarray(v));
    if (Array.isArray(v)) { const l = v.length; if (l < 16) u8(0x90 | l); else if (l < 65536) { u8(0xdc); dv(2).setUint16(0, l); } else { u8(0xdd); dv(4).setUint32(0, l); } return v.forEach(enc); }
    const keys = Object.keys(v).filter(k => v[k] !== undefined), l = keys.length;
    if (l < 16) u8(0x80 | l); else { u8(0xde); dv(2).setUint16(0, l); }
    for (const k of keys) { str(k); enc(v[k]); }
  };
  enc(value); out.push(buf.subarray(0, n));
  return out[0];
}

const DTYPES = { '<f4': Float32Array, '<f8': Float64Array, '<i4': Int32Array, '<i8': BigInt64Array, '|u1': Uint8Array, '<u2': Uint16Array, '<i2': Int16Array };
export function ndarray(typed, shape = [typed.length]) {
  const dtype = Object.keys(DTYPES).find(k => typed instanceof DTYPES[k]);
  return { __ndarray__: true, data: new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength).slice(), dtype, shape };
}

export function decode(input) {
  const b = input instanceof Uint8Array ? input : new Uint8Array(input);
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength); let p = 0;
  const td = new TextDecoder();
  const s = l => { const r = td.decode(b.subarray(p, p + l)); p += l; return r; };
  const bin = l => { const r = b.slice(p, p + l); p += l; return r; };
  const arr = l => { const r = new Array(l); for (let i = 0; i < l; i++) r[i] = d(); return r; };
  const map = l => { const r = {}; for (let i = 0; i < l; i++) { const k = d(); r[k] = d(); } return r; };
  const big = x => (x <= BigInt(Number.MAX_SAFE_INTEGER) && x >= -BigInt(Number.MAX_SAFE_INTEGER) ? Number(x) : x);
  const d = () => {
    const t = b[p++];
    if (t < 0x80) return t;
    if (t >= 0xe0) return t - 256;
    if ((t & 0xf0) === 0x80) return map(t & 0x0f);
    if ((t & 0xf0) === 0x90) return arr(t & 0x0f);
    if ((t & 0xe0) === 0xa0) return s(t & 0x1f);
    let r;
    switch (t) {
      case 0xc0: return null; case 0xc2: return false; case 0xc3: return true;
      case 0xc4: return bin(b[p++]); case 0xc5: r = v.getUint16(p); p += 2; return bin(r); case 0xc6: r = v.getUint32(p); p += 4; return bin(r);
      case 0xca: r = v.getFloat32(p); p += 4; return r; case 0xcb: r = v.getFloat64(p); p += 8; return r;
      case 0xcc: return b[p++]; case 0xcd: r = v.getUint16(p); p += 2; return r; case 0xce: r = v.getUint32(p); p += 4; return r;
      case 0xcf: r = big(v.getBigUint64(p)); p += 8; return r;
      case 0xd0: r = v.getInt8(p); p += 1; return r; case 0xd1: r = v.getInt16(p); p += 2; return r; case 0xd2: r = v.getInt32(p); p += 4; return r;
      case 0xd3: r = big(v.getBigInt64(p)); p += 8; return r;
      case 0xd9: return s(b[p++]); case 0xda: r = v.getUint16(p); p += 2; return s(r); case 0xdb: r = v.getUint32(p); p += 4; return s(r);
      case 0xdc: r = v.getUint16(p); p += 2; return arr(r); case 0xdd: r = v.getUint32(p); p += 4; return arr(r);
      case 0xde: r = v.getUint16(p); p += 2; return map(r); case 0xdf: r = v.getUint32(p); p += 4; return map(r);
    }
    throw new Error('msgpack: unsupported type 0x' + t.toString(16));
  };
  return unwrap(d());
}

function unwrap(x) {
  if (Array.isArray(x)) return x.map(unwrap);
  if (x && typeof x === 'object' && !(x instanceof Uint8Array)) {
    if (x.__ndarray__ === true) {
      const T = DTYPES[x.dtype] || Uint8Array, raw = x.data;
      const a = new T(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
      a.shape = x.shape; return a;
    }
    for (const k in x) x[k] = unwrap(x[k]);
  }
  return x;
}
