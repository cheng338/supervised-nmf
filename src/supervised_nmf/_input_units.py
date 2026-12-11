"""One unit conversion learned from the screened CD/MU training matrix."""

import numpy as np


_FLOAT64_TINY = np.finfo(np.float64).tiny
_SUBNORMAL_RTOL = 8 * np.finfo(np.float64).eps


def _check_subnormal_precision(rounded, reference, exponent, description):
    """Compare in normal float64 units, where differences retain precision."""
    difference = np.abs(np.ldexp(rounded, -exponent) - reference)
    if np.any(difference > _SUBNORMAL_RTOL * reference):
        raise FloatingPointError(f"{description} loses relative precision in the float64 subnormal range.")


def _check_subnormal_conversion(values, scale, converted, restore, description):
    # Apply the same operation to normal mantissas. The corresponding power
    # of two can then bring the stored result up to their scale exactly.
    fraction, exponent = np.frexp(np.asarray(values, dtype=np.float64))
    scale_fraction, scale_exponent = np.frexp(scale)
    if restore:
        reference = fraction * scale_fraction
        exponent = exponent + scale_exponent
    else:
        reference = fraction / scale_fraction
        exponent = exponent - scale_exponent
    _check_subnormal_precision(converted, reference, exponent, description)


def training_mean(values):
    """Compute a positive float64 mean without overflowing the sum."""
    largest = float(np.max(values))
    _, exponent = np.frexp(largest)
    with np.errstate(under="ignore"):
        if int(exponent) + (values.size - 1).bit_length() >= 1024:
            mean = largest * float(np.mean(values / largest, dtype=np.float64))
        else:
            mean = float(np.mean(values, dtype=np.float64))
    if mean == 0:
        raise FloatingPointError("The positive screened training mean is below the float64 range.")
    if mean < _FLOAT64_TINY:
        # Scaling all entries by an exact power of two gives a normal mean
        # before the final storage rounding, even for entirely subnormal data.
        normal = np.ldexp(values, -int(exponent), dtype=np.float64)
        reference = np.mean(normal, dtype=np.float64)
        _check_subnormal_precision(mean, reference, exponent, "The screened training mean")
    return mean


def convert_units(values, scale, *, restore=False):
    """Keep native precision when it can represent the converted positive entries."""
    if scale == 1:
        return values
    operation = np.multiply if restore else np.divide
    # A float64 scalar can itself underflow or overflow during conversion to
    # float32. Try float32 arithmetic only for a normal, representable scalar.
    dtype = values.dtype
    narrow = dtype == np.float32 and float(np.finfo(np.float32).tiny) <= scale <= float(np.finfo(np.float32).max)
    precisions = (np.float32, np.float64) if narrow else (np.float64,)
    positive_count = np.count_nonzero(values)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for precision in precisions:
            converted = operation(values, scale, dtype=precision)
            # A positive subnormal can incur an order-one relative rounding
            # error even when it survives the conversion. Widen from the
            # original operands before that error reaches the solver or basis.
            if precision is np.float32 and np.any((converted > 0) & (converted < np.finfo(np.float32).tiny)):
                continue
            if np.isfinite(converted).all() and np.count_nonzero(converted) == positive_count:
                if precision is np.float64:
                    subnormal = (converted > 0) & (converted < _FLOAT64_TINY)
                    if np.any(subnormal):
                        _check_subnormal_conversion(values[subnormal], scale, converted[subnormal],
                                                    restore, "The NMF unit conversion")
                return converted
    target = "original" if restore else "training-mean"
    raise FloatingPointError(f"Positive NMF values are outside the float64 range in {target} units.")


def original_error(value, scale):
    """Restore an already computed Frobenius norm without squaring raw data."""
    error = float(value) * scale
    if not np.isfinite(error) or (value > 0 and error == 0):
        raise FloatingPointError("The NMF reconstruction error is outside the float64 range in original units.")
    if 0 < error < _FLOAT64_TINY:
        _check_subnormal_conversion(value, scale, error, True, "The NMF reconstruction error")
    return error
