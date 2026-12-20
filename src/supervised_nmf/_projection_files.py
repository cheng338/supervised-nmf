"""Bounded verification of previously uncertain Joblib temporary array reads.

Only used for a reader gap in a managed projection. Inspections never
reconstruct stored objects or compare the caller's current array contents.
"""

from _pickle import Pickler
from inspect import getattr_static
import os
import stat
from types import MethodType
from typing import NamedTuple
from weakref import WeakKeyDictionary, ref


# Each folder registration owns a separate lifetime, even on re-entry
# with the same Parallel, cached basename and destination directory.
_pending = WeakKeyDictionary()


class _FileRecord(NamedTuple):
    path: str
    stamp: tuple
    metadata: tuple
    workers: ref
    reducer: ref


def _text(value):
    # SHORT_BINUNICODE and MEMOIZE for literal ASCII constants only.
    return b"\x8c" + bytes((len(value),)) + value + b"\x94"


def _dimension(n):
    if n <= 255:
        return b"K" + bytes((n,))
    if n <= 65535:
        return b"M" + n.to_bytes(2, "little")
    if n < 2**31:
        return b"J" + n.to_bytes(4, "little")
    length = (n.bit_length() + 8) // 8
    return b"\x8a" + bytes((length,)) + n.to_bytes(length, "little", signed=True)


def _frames(array):
    # Intended inputs are the exact NumPy ndarrays already verified by the
    # feeder. Only primitive 2D design/row matrices and 1D QR byte views.
    dtype = array.dtype
    if dtype.metadata is not None or not dtype.isnative or not array.nbytes:
        return
    if array.ndim == 2 and dtype.str in ("<f8", ">f8"):
        kind, endian, shape_end = b"f8", dtype.str[0].encode("ascii"), b"\x86\x94"
    elif array.ndim == 1 and dtype.str == "|u1":
        kind, endian, shape_end = b"u1", b"|", b"\x85\x94"
    else:
        return
    order = b"F" if array.flags.f_contiguous and not array.flags.c_contiguous else b"C"
    prefix = (
        _text(b"joblib.numpy_pickle") + _text(b"NumpyArrayWrapper")
        + b"\x93\x94)\x81\x94}\x94("  # STACK_GLOBAL, NEWOBJ, begin state
        + _text(b"subclass") + _text(b"numpy") + _text(b"ndarray") + b"\x93\x94"
        + _text(b"shape") + b"".join(map(_dimension, array.shape)) + shape_end
        + _text(b"order") + _text(order) + _text(b"dtype")
    )
    suffix = (
        b"\x93\x94" + _text(kind) + b"\x89\x88\x87\x94R\x94(K\x03" + _text(endian)
        + b"NNN" + b"J\xff\xff\xff\xff" * 2 + b"K\x00t\x94b"  # dtype state
        + _text(b"allow_mmap") + b"\x88"
        + _text(b"numpy_array_alignment_bytes") + b"K\x10ub"  # SETITEMS, BUILD
    )
    # Memo index 6 is "numpy" and 13 is "dtype". A repeated string
    # is a BINGET only if the pickler saw the same object identity.
    for module in (b"h\x06", _text(b"numpy")):
        for name in (b"h\x0d", _text(b"dtype")):
            yield prefix + module + name + suffix


def recognized(path, array):
    """Match a single Joblib numeric array, reading at most 290 bytes."""
    try:
        before = os.stat(path, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode):
            return False
        offset = before.st_size - array.nbytes - 1
        if not 0 < offset <= 288 or offset % 16:
            return False
        mode = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        fd = os.open(path, mode)
        try:
            current = os.fstat(fd)
            if (not stat.S_ISREG(current.st_mode) or not os.path.samestat(before, current)
                    or current.st_size != before.st_size):
                return False
            envelope = os.read(fd, offset)
            if len(envelope) != offset or envelope[:3] not in (b"\x80\x04\x95", b"\x80\x05\x95"):
                return False
            # Joblib commits the entire wrapper in one frame before
            # writing padding and raw bytes. The worker skips exactly
            # array.nbytes after the padding, then must see only STOP.
            for frame in _frames(array):
                pad = 16 - ((11 + len(frame) + 1) % 16)
                if (envelope[3:] == len(frame).to_bytes(8, "little") + frame
                        + bytes((pad,)) + b"\xff" * pad):
                    os.lseek(fd, offset + array.nbytes, os.SEEK_SET)
                    if os.read(fd, 2) != b".":
                        return False
                    after = os.stat(path, follow_symlinks=False)
                    return (os.path.samestat(before, after)
                            and before.st_size == after.st_size
                            and before.st_mtime_ns == after.st_mtime_ns)
            return False
        finally:
            os.close(fd)
    except (OSError, OverflowError, ValueError):
        return False
def _stamp(path):
    info = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or not info.st_ino:
        raise ValueError("No regular file identity")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _metadata(array):
    flags = array.flags
    return array.shape, array.dtype.str, flags.f_contiguous and not flags.c_contiguous, array.nbytes


def _location(parallel, workers, reducer):
    """Check the actual resolver and memo without calling a substituted provider."""
    from joblib import _memmapping_reducer as mapping
    from . import _projection_coverage as coverage
    from ._knn_execution import _installed

    manager = getattr_static(workers, "_temp_folder_manager")
    folders = coverage._stock_temp_contexts(workers)
    context = vars(parallel).get("_id")
    resolver = getattr_static(reducer, "_temp_folder_resolver")
    prop = getattr_static(type(reducer), "_temp_folder")
    memo = getattr_static(reducer, "_memmaped_arrays")
    if (folders is None or type(context) is not str
            or type(getattr_static(manager, "_current_context_id")) is not str
            or getattr_static(manager, "_current_context_id") != context
            or type(folders.get(context)) is not str
            or type(resolver) is not MethodType or resolver.__self__ is not manager
            or not _installed(resolver.__func__, mapping, "TemporaryResourcesManager.resolve_temp_folder_name")
            or type(prop) is not property
            or not _installed(prop.fget, mapping, "ArrayMemmapForwardReducer._temp_folder")
            or type(memo) is not mapping._WeakArrayKeyMap
            or type(getattr_static(memo, "_data")) is not dict
            or type(getattr_static(reducer, "_temporary_memmaped_filenames")) is not set
            or not coverage._installed_method(type(reducer), "__call__", mapping.__name__,
                                              "ArrayMemmapForwardReducer.__call__")
            or not all(coverage._installed_method(memo, name, mapping.__name__, "_WeakArrayKeyMap." + name)
                       for name in ("get", "set"))
            or getattr_static(getattr_static(parallel, "_backend"), "_workers") is not workers
            or coverage._array_transport_reducer(getattr_static(workers, "_call_queue")) is not reducer):
        raise ValueError("Unverified file resolution")
    return folders[context], getattr_static(manager, "_finalizers")[context]


def forget(token, array):
    """A missing registration or file cannot inherit pending evidence."""
    entry = _pending.get(token, {}).pop(id(array), None)
    return entry is not None and entry[0]() is array


def _new_path(reducer, array, folder):
    memo = reducer._memmaped_arrays._data
    if id(array) not in memo:
        return True
    # A different Parallel on this executor can reuse the basename
    # without having registered or created the file in this folder.
    entry = memo[id(array)]
    if type(entry) is not tuple or len(entry) != 2:
        return False
    pointer, name = entry
    if (type(pointer) is not ref or pointer() is not array or type(name) is not str
            or os.path.basename(name) != name):
        return False
    path = os.path.join(folder, name)
    if path in reducer._temporary_memmaped_filenames:
        return False
    try:
        os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return True
    return False


def _remember(cache, array, record):
    key = id(array)

    def discard(pointer):
        entry = cache.get(key)
        if entry is not None and entry[0] is pointer:
            cache.pop(key, None)

    cache[key] = ref(array, discard), record


class _FileCheck:
    """Observe a single disposable pickler without changing Joblib's queue."""

    def __init__(self, parallel, reducer, arrays, writing):
        workers = getattr_static(getattr_static(parallel, "_backend"), "_workers")
        self.folder, token = _location(parallel, workers, reducer)
        self.registration = ref(token)
        self.parallel = ref(parallel)
        self.workers = ref(workers)
        self.reducer = ref(reducer)
        self.writing = writing
        self.expected = {id(a): (ref(a), _metadata(a)) for a in arrays}
        self.seen = {}
        self.failed = False

    def _check(self, reducer, array):
        from joblib import _memmapping_reducer as mapping
        from . import _projection_coverage as coverage

        folder, token = _location(self.parallel(), self.workers(), reducer)
        pointer, metadata = self.expected[id(array)]
        header = coverage._array_header_dispatch()
        if (token is not self.registration() or folder != self.folder or pointer() is not array
                or metadata != _metadata(array) or reducer is not self.reducer()
                or not coverage._standard_reducer_startup(reducer)
                or header is None or id(type(array.dtype)) in header
                or not coverage._standard_file_function(mapping, "dump")):
            raise ValueError("Unverified transfer")

    def _capture(self, reducer, array, result):
        from joblib import _memmapping_reducer as mapping
        from . import _projection_coverage as coverage

        self._check(reducer, array)
        if type(result) is not tuple or len(result) != 2 or type(result[1]) is not tuple:
            return False
        loader, (path, mode, unlink) = result
        key = id(array)
        pointer, name = reducer._memmaped_arrays._data[key]
        if (loader is not mapping.load_temporary_memmap or type(path) is not str
                or type(pointer) is not ref or pointer() is not array or type(name) is not str
                or os.path.basename(name) != name or path != os.path.join(self.folder, name)
                or path not in reducer._temporary_memmaped_filenames
                or mode is not reducer._mmap_mode or unlink is not reducer._unlink_on_gc_collect):
            return False
        record = _FileRecord(path, _stamp(path), self.expected[key][1], self.workers, self.reducer)
        if not self.writing:
            saved = _pending.get(self.registration(), {}).get(key)
            if saved is None or saved[0]() is not array:
                return False
            previous = saved[1]
            if (previous.path != path or previous.stamp != record.stamp or previous.metadata != record.metadata
                    or previous.workers() is not self.workers() or previous.reducer() is not reducer
                    or not coverage._standard_file_function(mapping, "load_temporary_memmap")
                    or not recognized(path, array)):
                return False
        self.seen[key] = record
        return True

    def wrap(self, reducer):
        def reduce_array(array):
            key = id(array)
            if key not in self.expected or self.failed:
                return reducer(array)
            try:
                self._check(reducer, array)
                if key in self.seen or (self.writing and not _new_path(reducer, array, self.folder)):
                    self.failed = True
            except Exception:
                self.failed = True
            # Preserve the original reducer's exceptions, result and memo.
            result = reducer(array)
            if not self.failed:
                try:
                    self.failed = not self._capture(reducer, array, result)
                except Exception:
                    self.failed = True
            return result
        return reduce_array

    def finish(self):
        if self.failed or self.expected.keys() != self.seen.keys():
            return False
        folder, token = _location(self.parallel(), self.workers(), self.reducer())
        if token is not self.registration() or folder != self.folder:
            return False
        surviving = []
        for key, record in self.seen.items():
            array = self.expected[key][0]()
            # A prepared copy of mapped values can expire as soon as the
            # batch leaves the feeder. It cannot be reused, but its expiry
            # says nothing about a design still held by the caller.
            if array is None and self.writing:
                continue
            if array is None or _metadata(array) != record.metadata or _stamp(record.path) != record.stamp:
                return False
            if self.writing:
                surviving.append((array, record))
        if surviving:
            cache = _pending.setdefault(token, {})
            for array, record in surviving:
                _remember(cache, array, record)
        return True


def observe(dispatch, pickler, reducer, arrays, writing):
    """Attach only to the active C pickler already identified by the feeder."""
    import numpy as np

    if dispatch.gap:
        return False
    check = _FileCheck(dispatch.parallel(), reducer, arrays, writing)
    if not writing:
        cache = _pending.get(check.registration(), {})
        if any(key not in cache or cache[key][0]() is not pointer()
               for key, (pointer, _) in check.expected.items()):
            return False
    slot = vars(Pickler)["dispatch_table"]
    table = slot.__get__(pickler, type(pickler))
    if (type(table) is not dict or vars(pickler).get("dispatch_table") is not table
            or table.get(np.ndarray) is not reducer or table.get(np.memmap) is not reducer):
        return False
    # Loky creates a new pickler per dump. Replace only its own table.
    local = table.copy()
    local[np.ndarray] = check.wrap(reducer)
    slot.__set__(pickler, local)
    vars(pickler)["dispatch_table"] = local
    dispatch.file_checks.append(check)
    return not writing
