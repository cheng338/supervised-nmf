"""An external, owner-lifetime mapping of the four native tree buffers."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import sys
import tempfile
import uuid
import weakref
from threading import Lock
from types import MethodType

import numpy as np
from joblib._memmapping_reducer import _get_temp_dir
from joblib.externals.loky.backend import reduction, resource_tracker


_SNAPSHOTS = weakref.WeakKeyDictionary()


def _release(pid, path, identity, views, tracked=True):
    views.clear()
    if pid != os.getpid():
        return
    try:
        owned = os.path.samestat(identity, os.lstat(path))
    except (FileNotFoundError, PermissionError):
        # Without an identity match, deleting this name could affect its new owner.
        owned = False
    if owned:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            if tracked:
                # A Windows worker can still be closing its last mapped view.
                resource_tracker.maybe_unlink(path, "file")
                return
            raise
    if tracked:
        resource_tracker.unregister(path, "file")


def _mapped_views(stream, original, offsets):
    # One mapping and four typed slices. Joblib calculates byte offsets from
    # the base memmap and sends the filename of this particular open stream.
    storage = np.memmap(stream, mode="r", dtype=np.uint8)
    return [
        np.asarray(storage[offset:offset + a.nbytes].view(a.dtype).reshape(a.shape))
        for a, offset in zip(original, offsets)
    ]


class _Snapshot:
    def __init__(self, original):
        directory, _ = _get_temp_dir("", None)
        fd, self.path = tempfile.mkstemp(prefix="snmf-tree-", suffix=".bin", dir=directory)
        self.pid = os.getpid()
        self.views = []
        tracked = False
        identity = os.fstat(fd)
        try:
            with os.fdopen(fd, "wb") as stream:
                resource_tracker.register(self.path, "file")
                tracked = True
                self.offsets = []
                for a in original:
                    padding = -stream.tell() % 64
                    stream.write(bytes(padding))
                    self.offsets.append(stream.tell())
                    stream.write(memoryview(a).cast("B"))
                stream.flush()
                self.stat = os.fstat(stream.fileno())
            with open(self.path, "rb") as stream:
                if not self.same_file(os.fstat(stream.fileno())):
                    raise FileNotFoundError(self.path)
                self.views = _mapped_views(stream, original, self.offsets)
            weakref.finalize(self, _release, self.pid, self.path, identity, self.views)
        except BaseException:
            try:
                _release(self.pid, self.path, identity, self.views, tracked)
            except OSError:
                pass  # Preserve the allocation or serialization error.
            raise

    def same_file(self, stat):
        return stat.st_size == self.stat.st_size and os.path.samestat(self.stat, stat)

    def matches(self, original):
        # Original fitted arrays are publicly mutable. Compare every byte,
        # including float representations and the structured node fields.
        if self.pid != os.getpid():
            return False
        try:
            stat = os.lstat(self.path)
        except FileNotFoundError:
            return False
        if not self.same_file(stat):
            return False
        for original_array, mapped in zip(original, self.views):
            if original_array.shape != mapped.shape or original_array.dtype != mapped.dtype:
                return False
            word = np.uint64 if original_array.nbytes % 8 == 0 else np.uint8
            raw = original_array.reshape(-1).view(word)
            other = mapped.reshape(-1).view(word)
            if not np.array_equal(raw, other):
                return False
        return True


class _Lease:
    """A fresh POSIX name for workers to reopen during this query."""

    def __init__(self, snapshot, original):
        path = os.path.join(os.path.dirname(snapshot.path), f"snmf-query-{uuid.uuid4().hex}.bin")
        self.views = []
        identity = snapshot.stat
        tracked = False
        os.link(snapshot.path, path, follow_symlinks=False)
        try:
            identity = os.lstat(path)
            if not snapshot.same_file(identity):
                raise FileNotFoundError(snapshot.path)
            resource_tracker.register(path, "file")
            tracked = True
            with open(path, "rb") as stream:
                if not snapshot.same_file(os.fstat(stream.fileno())):
                    raise FileNotFoundError(snapshot.path)
                # Some temp-directory cleaners use mtime alone. Refresh through
                # the open descriptor so an idle cache file gets a fresh lease.
                os.utime(stream.fileno(), None)
                self.views = _mapped_views(stream, original, snapshot.offsets)
            weakref.finalize(self, _release, snapshot.pid, path, identity, self.views)
        except BaseException:
            try:
                _release(snapshot.pid, path, identity, self.views, tracked)
            except OSError:
                pass  # Preserve the lease acquisition error.
            raise


_LOCK = Lock()
_ACTIVE_SUBMISSION = ContextVar("snmf_tree_submission", default=None)


def _after_fork():
    global _LOCK, _SNAPSHOTS
    _LOCK = Lock()
    _SNAPSHOTS = weakref.WeakKeyDictionary()
    _ACTIVE_SUBMISSION.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def owns_submission(backend):
    active = _ACTIVE_SUBMISSION.get()
    return active is not None and active[0] is backend and vars(backend).get("submit") is active[1]


class _MappedTree:
    """Keep the files referenced by submitted batches alive through the query."""

    def __init__(self, tree):
        self.tree = tree
        self.leases = {}

    def query_method(self):
        constructor, args, state = self.tree.__reduce__()
        original = state[:4]
        try:
            with _LOCK:
                snapshot = _SNAPSHOTS.get(self.tree)
                if snapshot is None or not snapshot.matches(original):
                    _SNAPSHOTS.clear()
                    snapshot = _Snapshot(original)
                    _SNAPSHOTS[self.tree] = snapshot
            if snapshot not in self.leases:
                self.leases[snapshot] = _Lease(snapshot, original) if os.name == "posix" else None
            lease = self.leases[snapshot]
            views = snapshot.views if lease is None else lease.views
            tree = constructor(*args)
            tree.__setstate__((*views, *state[4:]))
            return tree.query
        except (MemoryError, NotImplementedError, OSError, OverflowError, ValueError):
            return self.tree.query


def _copy_fields(obj):
    duplicate = object.__new__(type(obj))
    vars(duplicate).update(vars(obj))
    return duplicate


def _mapped_batch(batch, mapped):
    from joblib.parallel import BatchedCalls
    from sklearn.utils.parallel import _FuncWrapper

    if type(batch) is not BatchedCalls or type(vars(batch).get("items")) is not list or not batch.items:
        return batch
    for wrapper, _, _ in batch.items:
        if type(wrapper) is not _FuncWrapper:
            return batch
        method = vars(wrapper).get("function")
        if (type(method) is not MethodType or method.__self__ is not mapped.tree
                or method.__name__ != "query" or vars(wrapper).get("__wrapped__") is not method):
            return batch
    query = mapped.query_method()
    duplicate = _copy_fields(batch)
    duplicate.items = []
    for wrapper, args, kwargs in batch.items:
        item = _copy_fields(wrapper)
        item.function = item.__wrapped__ = query
        duplicate.items.append((item, args, kwargs))
    return duplicate


def _native_task_serialization(tree):
    from joblib import parallel
    from joblib.externals.loky.process_executor import _CallItem
    from sklearn.utils.parallel import _FuncWrapper
    from ._knn_execution import _installed
    from ._neighbors import _stock_task_reducers

    classes = (parallel.BatchedCalls, _CallItem, _FuncWrapper)
    if (type(tree.query) is not MethodType
            or sys.modules.get("joblib.externals.loky.backend.reduction") is not reduction
            or not _stock_task_reducers(classes, ())
            or not _installed(parallel.BatchedCalls.__reduce__, parallel, "BatchedCalls.__reduce__")):
        return False
    # A caller's reducer can inspect the bound tree or its enclosing task.
    for cls in classes:
        if (cls.__reduce_ex__ is not object.__reduce_ex__
                or cls is not parallel.BatchedCalls and cls.__reduce__ is not object.__reduce__
                or cls.__getstate__ is not object.__getstate__):
            return False
    native = vars(reduction).get("_reduce_method")
    if (vars(reduction)["_dispatch_table"].get(MethodType) is not native
            or not _installed(native, reduction, "_reduce_method")
            or vars(reduction).get("getattr", getattr) is not getattr):
        return False
    pickler = vars(reduction)["_LokyPickler"].__base__
    by_value = vars(sys.modules[pickler.__module__])["_PICKLE_BY_VALUE_MODULES"].copy()
    module = "joblib._memmapping_reducer"
    return not any(module == name or module.startswith(name + ".") for name in by_value)


@contextmanager
def tree_transport(head, backend):
    """Map native query buffers only at submission on this call's own backend."""
    tree = vars(head)["_tree"]
    arrays = tree.__getstate__()[:4]
    if ("JOBLIB_TEMP_FOLDER" in os.environ or not any(a.nbytes > 1 << 20 for a in arrays)
            or any(not a.flags.c_contiguous or not a.size for a in arrays)
            or not _native_task_serialization(tree)):
        yield
        return
    for a in arrays:
        while type(a) is np.ndarray:
            a = a.base
        if a is not None:
            yield
            return
    submit = backend.submit
    mapped = _MappedTree(tree)

    def submit_tree(batch, callback=None):
        return submit(_mapped_batch(batch, mapped), callback=callback)

    backend.submit = submit_tree
    token = _ACTIVE_SUBMISSION.set((backend, submit_tree))
    try:
        yield
    finally:
        _ACTIVE_SUBMISSION.reset(token)
        if vars(backend).get("submit") is submit_tree:
            del backend.submit
