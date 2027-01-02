/**
 * Reader for .lmnb bundle files, mirroring src/limence/io.py field for field.
 *
 * The payload is 8-byte aligned by the writer, so every field becomes a typed
 * array view over the existing buffer: no copy, no parse, no JSON.
 *
 *   import { readLmnb } from "./limence-io.js";
 *   const { meta, fields } = readLmnb(await (await fetch("bundle.lmnb")).arrayBuffer());
 *   fields.x        // Float64Array, length 3 * meta.nrows
 */

export const MAGIC = "LMNB";
export const VERSION = 1;
const HEAD_SIZE = 24;
const ENTRY_SIZE = 32;

const DTYPES = {
  "<f8": Float64Array,
  "<f4": Float32Array,
  "<i8": BigInt64Array,
  "<i4": Int32Array,
  "<i2": Int16Array,
  "<i1": Int8Array,
  "<u8": BigUint64Array,
  "<u4": Uint32Array,
  "<u2": Uint16Array,
  "<u1": Uint8Array,
};

export function readMeta(buffer) {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(
    view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== MAGIC) throw new Error(`not a .lmnb file (magic ${JSON.stringify(magic)})`);
  const version = view.getUint16(4, true);
  if (version !== VERSION) throw new Error(`format version ${version}, this reader is ${VERSION}`);
  const flags = view.getUint16(6, true);
  const nfields = view.getUint32(8, true);
  const nrows = Number(view.getBigUint64(12, true));

  const fields = [];
  const decoder = new TextDecoder();
  for (let i = 0; i < nfields; i++) {
    const at = HEAD_SIZE + i * ENTRY_SIZE;
    let end = at;
    while (view.getUint8(end) !== 0 && end < at + 16) end++;
    const name = decoder.decode(new Uint8Array(buffer, at, end - at));
    // numpy writes "|i1" for one-byte types (no byte order): normalise to "<"
    const code = decoder.decode(new Uint8Array(buffer, at + 16, 4))
      .replace(/\0+$/, "").replace(/^[|=]/, "<");
    const ndim = view.getUint8(at + 20);
    const d0 = view.getUint32(at + 22, true);
    const d1 = view.getUint32(at + 26, true);
    const shape = [nrows];
    if (ndim > 1) shape.push(d0);
    if (ndim > 2) shape.push(d1);
    fields.push({ name, code, shape });
  }
  return { version, flags, nrows, fields, payloadOffset: HEAD_SIZE + nfields * ENTRY_SIZE };
}

export function readLmnb(buffer) {
  const meta = readMeta(buffer);
  const out = {};
  let offset = meta.payloadOffset;
  for (const f of meta.fields) {
    const Ctor = DTYPES[f.code];
    if (!Ctor) throw new Error(`unsupported dtype ${f.code}`);
    const count = f.shape.reduce((a, b) => a * b, 1);
    const itemsize = Ctor.BYTES_PER_ELEMENT;
    // (JS % keeps the sign of the dividend, so -452 % 8 is -4, not 4)
    offset += (itemsize - (offset % itemsize)) % itemsize;
    if (offset % Ctor.BYTES_PER_ELEMENT !== 0) {
      throw new Error(`payload for ${f.name} is not aligned for ${f.code}`);
    }
    out[f.name] = new Ctor(buffer, offset, count);
    offset += count * Ctor.BYTES_PER_ELEMENT;
  }
  return { meta, fields: out };
}
