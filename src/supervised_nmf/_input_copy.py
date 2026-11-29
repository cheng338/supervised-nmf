"""Independent estimator inputs that preserve numeric query layout and table metadata."""

from copy import deepcopy

import numpy as np

from ._concurrency import ConcurrentOperationError
from ._feature_names import _input_feature_names


def _private_head_query(projected):
    """Copy a projected head input, including unnamed numeric array providers."""
    if type(projected) in (np.ndarray, memoryview):
        return _private_query(projected)
    try:
        return _private_query(projected)
    except (ConcurrentOperationError, MemoryError):
        raise
    except Exception:
        # Copy hooks and resource reducers have no common exception for an
        # unsupported copy. Only fall back for an unnamed numeric projection.
        if _input_feature_names(projected) is not None:
            raise
        values = np.asarray(projected)
        if values.ndim != 2 or values.dtype.kind not in "buif":
            raise
        return _private_query(values)


def _private_input(array):
    """Copy input for an independent call, preserving table metadata or array flags."""
    if isinstance(array, memoryview):
        # deepcopy cannot copy a memoryview. Keep its numeric buffer interface.
        private = np.array(array, copy=True, order="K")
        if array.readonly:
            private.flags.writeable = False
        return memoryview(private)
    if not isinstance(array, np.ndarray):
        return deepcopy(array)
    private = array.copy(order="K")
    if not array.flags.writeable:
        private.flags.writeable = False
    return private


def _private_query(array):
    """Give a query independent storage while retaining numerical dispatch layout."""
    if type(array) is not np.ndarray or array.ndim != 2 or array.dtype.kind not in "buifc":
        return _private_input(array)
    if not array.size or (array.flags.aligned and (array.flags.c_contiguous or array.flags.f_contiguous)):
        private = _private_input(array)
        if not array.flags.aligned:
            private.flags.aligned = False
        return private

    itemsize = array.itemsize
    strides = list(array.strides)
    span = itemsize + sum((size - 1) * abs(step) for size, step in zip(array.shape, strides))
    if span > 2 * array.nbytes:
        # Widely spaced elements can cover a much larger buffer than the query.
        # Keep the inner axis, stride signs, unit steps and gaps with bounded padding.
        fast = min(range(2), key=lambda axis: abs(strides[axis]))
        slow = 1 - fast
        strides[fast] = max(-2 * itemsize, min(strides[fast], 2 * itemsize))
        if strides[slow]:
            padded = 2 * array.shape[fast] * itemsize
            strides[slow] = padded if strides[slow] > 0 else -padded

    travel = [(size - 1) * step for size, step in zip(array.shape, strides)]
    span = itemsize + sum(abs(distance) for distance in travel)
    offset = sum(-distance for distance in travel if distance < 0)
    alignment = array.dtype.alignment
    storage = np.empty(span + alignment - 1, dtype=np.uint8)
    # Match the first element's alignment even when it lies above negative strides.
    offset += (array.ctypes.data - storage.ctypes.data - offset) % alignment
    private = np.ndarray(array.shape, array.dtype, buffer=storage, offset=offset, strides=strides)
    private[...] = array
    if not array.flags.aligned:
        private.flags.aligned = False
    if not array.flags.writeable:
        private.flags.writeable = False
    return private
