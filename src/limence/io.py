"""A small versioned binary format for traced bundles: `.lmnb`.

Why a file format at all: a trace is a data type, not a printout. Once a bundle
can leave the process, it can be checked in, diffed by checksum, opened in a
browser, or mmapped by a plotting script without a copy.

    >>> import limence
    >>> out = limence.integrate_many([6.0, 12.0], 0.5)          # doctest: +SKIP
    >>> limence.io.save("bundle.lmnb", **out)                    # doctest: +SKIP
    >>> back = limence.io.load("bundle.lmnb")                    # doctest: +SKIP

Layout, little endian, no alignment padding beyond what is written here:

    0   magic    4s      b"LMNB"
    4   version  u16     1
    6   flags    u16     bit0 = payload is little endian
    8   nfields  u32
    12  nrows    u64
    24  field table, nfields * 32 bytes each:
            name 16s | dtype 4s | ndim u8 | pad u8 | dims u32[2] | pad 2x
        payload, row-major, C order, each field padded to its own alignment
    end sha256 (32 bytes) over every byte before it

`load` mmaps the file and returns read-only views: nothing is copied until you
touch it. `verify=True` (the default) hashes the file first, which costs one
pass over the payload; `verify=False` skips that pass, for the case where the
checksum is checked elsewhere.
"""

from __future__ import annotations

import hashlib
import mmap
import struct
from pathlib import Path

import numpy as np

__all__ = ["save", "load", "read_meta", "MAGIC", "VERSION"]

MAGIC = b"LMNB"
VERSION = 1
_FLAGS_LE = 1
_ENTRY = struct.Struct("<16s4sBBII2x")      # 32 bytes
_HEAD = struct.Struct("<4sHHIQ4x")          # 24 bytes, 8-aligned payload
assert _ENTRY.size == 32 and _HEAD.size == 24


def _padding(offset: int, itemsize: int) -> int:
    """Bytes of padding needed to align `offset` for `itemsize`.

    int8 fields are 1-byte aligned, so a status array would otherwise push the
    next float64 to a 4-byte boundary and the JS typed-array view would throw.
    """
    return (-offset) % itemsize


def _dtype_code(dtype: np.dtype) -> bytes:
    code = np.dtype(dtype).str.encode()
    if len(code) > 4:
        raise ValueError(f"unsupported dtype {dtype}")
    return code


def save(path, **fields) -> Path:
    """Write arrays to a `.lmnb` file. All fields must share the leading dimension."""
    path = Path(path)
    arrays = {k: np.ascontiguousarray(v) for k, v in fields.items()}
    if not arrays:
        raise ValueError("nothing to save")
    nrows = {a.shape[0] for a in arrays.values()}
    if len(nrows) != 1:
        raise ValueError(f"fields disagree on the leading dimension: {nrows}")
    nrows = nrows.pop()

    table = b"".join(
        _ENTRY.pack(
            k.encode()[:16], _dtype_code(a.dtype), a.ndim, 0,
            a.shape[1] if a.ndim > 1 else 1,
            a.shape[2] if a.ndim > 2 else 1,
        )
        for k, a in arrays.items()
    )
    head = _HEAD.pack(MAGIC, VERSION, _FLAGS_LE, len(arrays), nrows)

    digest = hashlib.sha256()
    offset = _HEAD.size + len(table)
    with path.open("wb") as f:
        for chunk in (head, table):
            digest.update(chunk)
            f.write(chunk)
        for a in arrays.values():
            pad = _padding(offset, a.dtype.itemsize)
            if pad:
                digest.update(b"\x00" * pad)
                f.write(b"\x00" * pad)
                offset += pad
            digest.update(a.tobytes())
            f.write(a.tobytes())
            offset += a.nbytes
        f.write(digest.digest())
    return path


def read_meta(path) -> dict:
    """Header only: version, row count and the field table. No payload read."""
    path = Path(path)
    with path.open("rb") as f:
        head = f.read(_HEAD.size)
        magic, version, flags, nfields, nrows = _HEAD.unpack(head)
        if magic != MAGIC:
            raise ValueError(f"{path} is not a .lmnb file")
        if version != VERSION:
            raise ValueError(f"{path}: format version {version}, this build reads {VERSION}")
        table = f.read(_ENTRY.size * nfields)
    fields = []
    for i in range(nfields):
        name, code, ndim, _, d0, d1 = _ENTRY.unpack(table[i * _ENTRY.size:(i + 1) * _ENTRY.size])
        fields.append({
            "name": name.rstrip(b"\x00").decode(),
            "dtype": code.rstrip(b"\x00").decode(),
            "shape": (nrows,) + ((d0,) if ndim > 1 else ()) + ((d1,) if ndim > 2 else ()),
        })
    return {"version": version, "nrows": nrows, "fields": fields,
            "payload_offset": _HEAD.size + _ENTRY.size * nfields}


def load(path, verify: bool = True) -> dict:
    """Open a `.lmnb` file and return its arrays as read-only memmap views."""
    path = Path(path)
    meta = read_meta(path)
    with path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if verify:
        stored = mm[-32:]
        h = hashlib.sha256()
        h.update(mm[:-32])
        if h.digest() != stored:
            mm.close()
            raise ValueError(f"{path}: checksum mismatch")
    out = {}
    offset = meta["payload_offset"]
    for spec in meta["fields"]:
        dtype = np.dtype(spec["dtype"])
        shape = spec["shape"]
        count = int(np.prod(shape))
        # np.ndarray on a mmap buffer is a view, not a copy
        offset += _padding(offset, dtype.itemsize)
        out[spec["name"]] = np.ndarray(shape, dtype=dtype, buffer=mm,
                                       offset=offset, order="C")
        out[spec["name"]].flags.writeable = False
        offset += count * dtype.itemsize
    return out
