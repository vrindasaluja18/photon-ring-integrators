"""The bundle format: round trip, checksum, zero-copy, and the JS reader.

The last test is the interesting one - it shells out to node and asserts that
js/limence-io.js sees the same bits Python wrote, which is the only claim that makes
a shared file format worth having.
"""

import json
import mmap
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import limence

NODE = shutil.which("node")
JS_DIR = Path(__file__).resolve().parents[1] / "js"


@pytest.fixture()
def bundle():
    return limence.integrate_many([6.0, 12.0, 20.0, 4.0], 0.5)


def test_round_trip_is_bitwise(tmp_path, bundle):
    path = limence.io.save(tmp_path / "b.lmnb", **bundle)
    back = limence.io.load(path)
    assert set(back) == set(bundle)
    for key, value in bundle.items():
        assert np.array_equal(back[key], np.asarray(value)), key
        assert back[key].dtype == np.asarray(value).dtype, key


def test_load_is_a_view_not_a_copy(tmp_path, bundle):
    path = limence.io.save(tmp_path / "b.lmnb", **bundle)
    back = limence.io.load(path)
    assert isinstance(back["x"].base, mmap.mmap)
    assert not back["x"].flags.writeable
    with pytest.raises(ValueError):
        back["x"][0, 0] = 0.0


def test_checksum_catches_one_flipped_bit(tmp_path, bundle):
    path = limence.io.save(tmp_path / "b.lmnb", **bundle)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    bad = tmp_path / "bad.lmnb"
    bad.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        limence.io.load(bad)
    assert limence.io.load(bad, verify=False)["x"].shape == bundle["x"].shape


def test_meta_does_not_read_the_payload(tmp_path, bundle):
    path = limence.io.save(tmp_path / "b.lmnb", **bundle)
    meta = limence.io.read_meta(path)
    assert meta["nrows"] == 4
    shapes = {f["name"]: f["shape"] for f in meta["fields"]}
    assert shapes["x"] == (4, 3) and shapes["steps"] == (4,)
    assert meta["payload_offset"] % 8 == 0


def test_writer_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError, match="leading dimension"):
        limence.io.save(tmp_path / "b.lmnb", a=np.zeros(3), b=np.zeros(4))


def test_reader_rejects_other_files(tmp_path):
    junk = tmp_path / "junk.lmnb"
    junk.write_bytes(b"NOPE" + b"\x00" * 60)
    with pytest.raises(ValueError, match="not a .lmnb"):
        limence.io.load(junk, verify=False)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_js_reader_sees_the_same_bits(tmp_path, bundle):
    path = limence.io.save(tmp_path / "b.lmnb", **bundle)
    expected = {k: np.asarray(v).ravel().tolist() for k, v in bundle.items()}
    json_path = tmp_path / "b.json"
    json_path.write_text(json.dumps(expected))
    result = subprocess.run(
        [NODE, str(JS_DIR / "limence-io.test.mjs"), str(path), str(json_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
