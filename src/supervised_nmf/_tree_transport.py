"""An external, owner-lifetime mapping of the four native tree buffers."""

import os
import sys
import tempfile
import uuid
import weakref
from types import MethodType

import numpy as np
from joblib import parallel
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


def _copy_state(obj):
    clone = object.__new__(type(obj))
    vars(clone).update(vars(obj))
    return clone


class _Query:
    # sklearn's task wrapper copies the callable's __dict__ when present.
    # Keep the mutable sender-only state out of that wrapper's pickle.
    __slots__ = ("tree", "state", "snapshot", "lease", "transport_tree")

    def __init__(self, tree, state):
        self.tree = tree
        self.state = state
        self.snapshot = None
        self.lease = None
        self.transport_tree = None

    def __call__(self, *args, **kwargs):
        # Joblib can resolve down to serial execution inside a nested call.
        return self.tree.query(*args, **kwargs)

    def __reduce__(self):
        # Joblib pickles the first query slice on its sender thread while
        # the caller is already waiting for the native results. Verify each
        # mutable source buffer once per public call, before exposing a mapping.
        if self.transport_tree is None:
            global _SNAPSHOTS
            constructor, args, state = self.state
            snapshot = _SNAPSHOTS.get(self.tree)
            try:
                if snapshot is None or not snapshot.matches(state[:4]):
                    # Free idle storage before allocating its replacement.
                    # Concurrent calls independently own their live snapshots.
                    _SNAPSHOTS.clear()
                    snapshot = None
                    snapshot = _Snapshot(state[:4])
                    _SNAPSHOTS = weakref.WeakKeyDictionary({self.tree: snapshot})
                private_tree = constructor(*args)
                lease = _Lease(snapshot, state[:4]) if os.name == "posix" else None
                views = lease.views if lease is not None else snapshot.views
                private_tree.__setstate__((*views, *state[4:]))
                self.snapshot = snapshot
                self.lease = lease
                self.transport_tree = private_tree
            except (MemoryError, NotImplementedError, OSError, OverflowError, ValueError):
                cache = _SNAPSHOTS
                if snapshot is not None and cache.get(self.tree) is snapshot:
                    cache.pop(self.tree, None)
                self.transport_tree = self.tree
        # Workers receive sklearn's actual bound native method, preserving
        # the original warning wrapper and task body without a package callback.
        return getattr, (self.transport_tree, "query")


class _Tree:
    __slots__ = ("query",)

    def __init__(self, tree, state):
        self.query = _Query(tree, state)


def _stock_transport_reducers(tree):
    from ._knn_execution import _installed
    from ._neighbors import _stock_task_reducers

    if type(tree.query) is not MethodType or not _stock_task_reducers((_Query,), ()):
        return False
    # Loky's own registration takes precedence over both cloudpickle and
    # copyreg. The native task would invoke this reducer on the fitted method.
    reducer = vars(reduction).get("_reduce_method")
    if (vars(reduction)["_dispatch_table"].get(MethodType) is not reducer
            or not _installed(reducer, reduction, "_reduce_method")
            or vars(reduction).get("getattr", getattr) is not getattr):
        return False
    # Ordinary large arrays use numpy_pickle.load_temporary_memmap. Already
    # mapped arrays introduce a reconstructor from joblib._memmapping_reducer.
    pickler = vars(reduction)["_LokyPickler"].__base__
    by_value = vars(sys.modules[pickler.__module__])["_PICKLE_BY_VALUE_MODULES"].copy()
    module = "joblib._memmapping_reducer"
    return not any(module == name or module.startswith(name + ".") for name in by_value)


def transport_estimator(estimator, head, config):
    """Use a reference-backed native tree only for eligible default transport."""
    defaults = parallel.default_parallel_config
    if any(config[k] is not defaults[k] for k in ("max_nbytes", "mmap_mode", "temp_folder")):
        return estimator
    if "JOBLIB_TEMP_FOLDER" in os.environ:
        return estimator
    tree = vars(head)["_tree"]
    constructor, args, state = tree.__reduce__()
    arrays = state[:4]
    if (not any(a.nbytes > 1 << 20 for a in arrays)
            or any(not a.flags.c_contiguous or not a.size for a in arrays)):
        return estimator
    for a in arrays:
        while type(a) is np.ndarray:
            a = a.base
        if a is not None:
            return estimator
    if not _stock_transport_reducers(tree):
        return estimator
    copied_head = _copy_state(head)
    private_tree = _Tree(tree, (constructor, args, state))
    vars(copied_head)["_tree"] = private_tree
    if estimator is head:
        return copied_head
    pipeline = _copy_state(estimator)
    steps = vars(estimator)["steps"]
    vars(pipeline)["steps"] = [*steps[:-1], (steps[-1][0], copied_head)]
    return pipeline
