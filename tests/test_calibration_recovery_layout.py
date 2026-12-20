"""Read-only recognition of the Joblib files used by SPA projection workers."""

import os

import joblib
import numpy as np
import pytest

from supervised_nmf._projection_files import recognized


def _stock_file(tmp_path, array, protocol=5):
    path = tmp_path / "input.pkl"
    joblib.dump(array, path, protocol=protocol)
    accepted = recognized(path, array)
    if not accepted and joblib.__version__ != "1.6.0":
        pytest.skip("Unverified Joblib layout outside the 1.6.0 reference release")
    assert accepted
    return path


@pytest.mark.parametrize("protocol", [4, 5])
def test_projection_file_layouts(tmp_path, protocol):
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    for array in (rows, rows.T, rows[::-1], np.frombuffer(rows.tobytes(), dtype=np.uint8)):
        path = _stock_file(tmp_path, array, protocol)
        original = path.read_bytes()
        # Recognition concerns reconstruction. The payload is Joblib's snapshot.
        assert recognized(path, np.zeros_like(array, order="K"))
        assert path.read_bytes() == original


def test_projection_file_requires_matching_metadata(tmp_path):
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    path = _stock_file(tmp_path, rows)
    for other in (rows.reshape(2, 256), np.asfortranarray(rows), rows.view(np.int64)):
        assert other.nbytes == rows.nbytes
        assert not recognized(path, other)


def test_projection_file_declines_unsupported_layouts(tmp_path):
    path = tmp_path / "unsupported.pkl"
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    joblib.dump(rows, path, protocol=3)
    assert not recognized(path, rows)
    for array in (rows.astype(np.float32), rows.ravel(), rows.view(np.uint8),
                  rows.astype(rows.dtype.newbyteorder())):
        joblib.dump(array, path, protocol=5)
        assert not recognized(path, array)


@pytest.mark.parametrize("protocol", [4, 5])
def test_projection_file_requires_complete_frame_and_ending(tmp_path, protocol):
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    path = _stock_file(tmp_path, rows, protocol)
    raw = path.read_bytes()
    frame_end = 11 + int.from_bytes(raw[3:11], "little")
    offset = len(raw) - rows.nbytes - 1
    assert frame_end < offset - 1 and offset % 16 == 0
    # PROTO, FRAME, length, first opcode, padding count, padding, STOP.
    for index in (0, 2, 3, 11, frame_end, offset - 1, len(raw) - 1):
        changed = bytearray(raw)
        changed[index] ^= 1
        path.write_bytes(changed)
        assert not recognized(path, rows), index

    # Include wrong extents that preserve both alignment and the final STOP.
    for changed in (b"", raw[:frame_end], raw[:-1], raw + b".", raw[:-17] + b".", raw + b"x" * 15 + b"."):
        path.write_bytes(changed)
        assert not recognized(path, rows)
    assert not recognized(tmp_path / "missing.pkl", rows)


def test_projection_file_inspection_skips_numerical_bytes(tmp_path, monkeypatch):
    rows = np.ones((65536, 2))
    path = _stock_file(tmp_path, rows)
    offset = path.stat().st_size - rows.nbytes - 1
    requests = []
    read = os.read

    def record(fd, count):
        requests.append((os.lseek(fd, 0, os.SEEK_CUR), count))
        return read(fd, count)

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", record)
        assert recognized(path, rows)
    assert requests and sum(count for _, count in requests) <= 290
    assert all(pos + count <= offset or pos >= offset + rows.nbytes for pos, count in requests)


@pytest.mark.parametrize("protocol", [4, 5])
def test_projection_file_rejects_short_header_read(tmp_path, monkeypatch, protocol):
    rows = np.arange(512, dtype=np.float64).reshape(256, 2)
    path = _stock_file(tmp_path, rows, protocol)
    raw = path.read_bytes()
    header_size = len(raw) - rows.nbytes - 1
    # Extra bytes move the expected payload offset by one alignment unit.
    # A short read can still return exactly the original, valid header.
    path.write_bytes(raw + b"x" * 15 + b".")
    read = os.read
    sizes = []

    def short_read(fd, size):
        sizes.append(size)
        return read(fd, min(size, header_size))

    with monkeypatch.context() as patch:
        patch.setattr(os, "read", short_read)
        assert not recognized(path, rows)
    assert sizes == [header_size + 16]
