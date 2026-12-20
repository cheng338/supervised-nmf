"""Guarded multiple-right-hand-side NNLS for fixed SPA bases.

The block-principal-pivot strategy follows Kim and Park (2011),
doi:10.1137/110821172, and its public nonnegfac-python reference. The
implementation groups equal passive sets and reuses their Cholesky factors.
The public SciPy solver is the reference and the numerical fallback.

Third-party reference notice:
Copyright (c) 2014, Nokia Corporation
All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the Nokia Corporation nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL NOKIA CORPORATION BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from numbers import Integral
import math
import sys

import numpy as np
import scipy
from scipy import linalg
from scipy.optimize import lsq_linear, nnls

from . import _nnls_exact
from ._aocl import _uses_native_product, nnls_matmul
from ._nnls_exact import refine_coefficients


# The acceleration guard is intentionally much stricter than SPA's modelling
# condition_limit. Normal equations square the condition number; at 1e4 the
# worst-case amplification of float64 roundoff is already about 2e-8.
_BATCH_CONDITION_LIMIT = 1e4
# QR avoids forming normal equations, but still needs a bounded admission
# domain and original-design qualification; this is not a forward-error bound.
_QR_CONDITION_LIMIT = 1e6
_AUTO_MIN_ROWS = 32
_FACTOR_CACHE_LIMIT = 128
# A bounded numerical domain, not a claim that problems outside it are
# mathematically unsolvable. Binary scaling leaves NNLS coefficients unchanged.
_MIN_EXPONENT = -450
_MAX_EXPONENT = 450
_MAX_SCALED_DIMENSION = 2**32
_MAX_QUALIFICATION_VALUE = 2.0**_MAX_EXPONENT


_QR_ORIGINAL_QR = linalg.qr
_QR_ORIGINAL_COND = np.linalg.cond


def _discard_qr_preparation():
    return None


class _QRPrepared(tuple):
    """Immutable process-local preparation; serialization deliberately drops it."""

    __slots__ = ()

    def __new__(cls, design, q, r, context):
        if (type(design) is not np.ndarray or type(q) is not np.ndarray
                or type(r) is not np.ndarray or design.dtype != np.float64
                or q.dtype != np.float64 or r.dtype != np.float64
                or not design.flags.c_contiguous or not r.flags.c_contiguous
                or not (q.flags.f_contiguous or q.flags.c_contiguous)
                or q.shape != design.shape or r.shape != (design.shape[1],) * 2):
            raise ValueError("Unsupported prepared QR storage.")
        if q.strides == (q.shape[1] * 8, 8):
            order = "C"
        elif q.strides == (8, q.shape[0] * 8):
            order = "F"
        else:
            raise ValueError("Unsupported prepared Q strides.")
        return tuple.__new__(cls, (design.shape, design.tobytes(order="C"),
            q.tobytes(order=order), r.tobytes(order="C"), order, context))

    def matches(self, design, context):
        if design.shape != self[0] or context != self[5]:
            return False
        saved = np.frombuffer(self[1], dtype=np.uint64).reshape(self[0])
        return np.array_equal(design.view(np.uint64), saved)

    def factors(self):
        shape, _, q, r, order, _ = self
        return (np.frombuffer(q, dtype=np.float64).reshape(shape, order=order),
                np.frombuffer(r, dtype=np.float64).reshape((shape[1], shape[1])))

    def _transport_payload(self):
        """Export immutable factors for the existing call-scoped transport."""
        shape, basis, q, r, order, context = self
        # Keep already immutable small buffers immutable through pickle.
        # Larger buffers retain the existing Joblib read-only mapping.
        buffers = tuple(value if len(value) <= 1048576 else
                        np.frombuffer(value, dtype=np.uint8) for value in (basis, q, r))
        return (shape,) + buffers + (order, context[2])

    @staticmethod
    def _from_checked_transport(shape, basis, q, r, order, context):
        """Build from fields already checked by the process admission path."""
        return tuple.__new__(_QRPrepared, (shape, basis, q, r, order, context))

    def __reduce__(self):
        return _discard_qr_preparation, ()


class _QRFitCapture:
    __slots__ = ("entry",)

    def __init__(self):
        self.entry = None


def _qr_context():
    # This bounded implementation was checked for silent successful preparation.
    # Future runtimes and replaced entry callables retain current QR behavior.
    if (np.__version__ != "2.5.4" or scipy.__version__ != "1.18.1"
            or linalg.qr is not _QR_ORIGINAL_QR
            or np.linalg.cond is not _QR_ORIGINAL_COND
            or np.geterr() != {"divide": "warn", "over": "warn",
                               "under": "ignore", "invalid": "warn"}
            or np.geterrcall() is not None):
        return None
    from ._projection import _qr_native_context
    return _qr_native_context()


def _qr_lookup(design, prepared, capture, owned):
    """Bind the exact snapshot checked and used by this one solve."""
    if type(prepared) is not _QRPrepared and type(capture) is not _QRFitCapture:
        return design, None, None
    original = design
    try:
        context = _qr_context()
        if context is None or type(design) is not np.ndarray:
            return original, None, None
        if owned is not True:
            design = np.array(design, dtype=np.float64, order="C", copy=True)
        if type(prepared) is _QRPrepared and prepared.matches(design, context):
            return design, prepared.factors(), context
        return design, None, context
    except Exception:
        # Only new optional context/snapshot/storage work is covered here.
        # The required original QR and reference solve are outside this catch.
        return original, None, None


def _qr_capture_positive(capture, design, q, r, context):
    if context is not None and type(capture) is _QRFitCapture:
        try:
            capture.entry = _QRPrepared(design, q, r, context)
        except Exception:
            capture.entry = None


def _prepare_qr_entry(design, *, _prepared=None, _owned=False, _allow_prepare=True):
    """Prepare or reuse parent factors without replacing a required projection."""
    try:
        context = _qr_context()
        if context is None or type(design) is not np.ndarray:
            return None
        if (_owned is True and type(_prepared) is _QRPrepared
                and design.dtype == np.float64 and design.flags.c_contiguous
                and design.flags.owndata and _prepared.matches(design, context)):
            return _prepared
        if _allow_prepare is False:
            return None
        if not (_owned is True and design.dtype == np.float64
                and design.flags.c_contiguous and design.flags.owndata):
            design = np.array(design, dtype=np.float64, order="C", copy=True)
        if (design.ndim != 2 or min(design.shape) < 1
                or design.shape[0] < 2 * design.shape[1]
                or max(design.shape) > _MAX_SCALED_DIMENSION
                or not np.isfinite(design).all() or np.any(design < 0)
                or not _within_range(_magnitude_bounds(design))):
            return None
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            q, r = linalg.qr(design, mode="economic", pivoting=False,
                             overwrite_a=False, check_finite=False)
            r = np.ascontiguousarray(r)
            if not np.isfinite(q).all() or not np.isfinite(r).all():
                return None
            condition = float(np.linalg.cond(r))
        if not np.isfinite(condition) or condition > _QR_CONDITION_LIMIT:
            return None
        return _QRPrepared(design, q, r, context)
    except Exception:
        # Parent preparation is optional. Failure leaves required projection
        # to the original worker route and does not cache a negative result.
        return None



def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _scipy_rows(design, rows, maxiter):
    """Raw candidates. Reduced QR solves are checked in the original space."""
    result = np.empty((len(rows), design.shape[1]), dtype=np.float64)
    for index, row in enumerate(rows):
        result[index] = nnls(design, row, maxiter=maxiter)[0]
    return result


def _near_units(design, rows, solution, feasible):
    """Certify a near-unit solution independently on a verified anchor."""
    if (32 <= len(design)
            and design.shape[1] <= 64 and 0 < len(rows) <= design.shape[1]
            and feasible.all() and design.min() >= 2.**-120 and design.max() <= 2.**120
            and solution.max() <= 2.):
        # For b equal to column j, |A x - b| <= max(A) ||x-e_j||_1.
        # Half of the strict threshold covers rounding in the two dots.
        axes = solution.argmax(axis=1)
        error = solution.copy()
        error[np.arange(len(rows)), axes] -= 1.
        if (np.abs(error).sum(axis=1).max() <= 5e-13 * design.min() / design.max()
                and np.array_equal(rows, design.T[axes])):
            return True
    return False


def _scipy_optimal(design, rows, solution, *, common_scale=False, report_relaxed=False,
                   unit_columns=None):
    """Check terminal NNLS answers without trusting the solver's residual.

    The reference path also accepts signed designs and disjoint supports.
    Use absolute products for the roundoff bound and direct contractions
    to avoid dispatching an unguarded BLAS matrix product on this path.
    Only primary solves on inputs validated by project_nnls may opt into
    the common-scale shortcut. Wide basis fits and recovery use all checks.
    """
    feasible = np.isfinite(solution).all(axis=1) & (solution >= 0).all(axis=1)
    if report_relaxed and common_scale and _near_units(design, rows, solution, feasible):
        return feasible, None
    # At an exact anchor identity the residual and every KKT gradient
    # are zero. Confirm the unit solution and the full target independently
    # for every row, including duplicates. Keep ordinary checks otherwise.
    if (unit_columns is not None and common_scale and not report_relaxed
            and feasible.all() and np.count_nonzero(solution) == len(rows)
            and (solution[np.arange(len(rows)), unit_columns] == 1.).all()
            and np.array_equal(rows, design.T[unit_columns])):
        return feasible
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # A reordered contraction may pass only the strict threshold
        # and only with positive scales. The 64*eps*height allowance
        # covers both product orders. Recompute uncertain blocks in
        # the original layout, including disjoint support.
        fast = (common_scale and not report_relaxed and design.shape[1] == 2
                and len(rows) >= 32 and design.size <= 262144 and not design.flags.f_contiguous)
        fast = fast or (common_scale and report_relaxed and 2 <= design.shape[1] <= 64
                        and len(design) >= 256 and design.size <= 262144
                        and not design.flags.f_contiguous and design.min() > 0)
        matrices = (np.asfortranarray(design), design) if fast else (design,)
        for matrix in matrices:
            fitted = np.einsum("ij,kj->ki", matrix, solution)
            gradient = np.einsum("ij,ki->kj", matrix, fitted - rows)
            absolute = np.abs(matrix)
            scale = np.einsum("ij,ki->kj", absolute, np.abs(rows))
            # With dimensions and coefficients <= 2**32 and nonzero input
            # magnitudes in [2**-451, 2**450), |A|.T @ |A| @ x is bounded by
            # 2**996 before rounding. The extra allowances below are finite
            # and nonnegative. Overlapping terms in scale are >= 2**-902, so
            # zero means disjoint support. A miss keeps the entire block.
            if common_scale and feasible.all() and solution.max() <= 2.0**32:
                lower = 1e-12 * scale
                strict = ((gradient >= -lower) & ((solution == 0) | (gradient <= lower))
                          & np.isfinite(gradient))
                # Even a positive scale might be too small to cover
                # underflow in a fitted entry amplified by the design.
                # Keep scales well above the absolute error of a flushed
                # product (2**-1022) times the design bound (2**450).
                if strict.all() and (matrix is design or scale.min() >= 2.**-448):
                    return (feasible, None) if report_relaxed else feasible
        nonnegative = design.min() >= 0
        magnitude = (fitted if nonnegative else
                     np.einsum("ij,kj->ki", absolute, solution))
        roundoff = np.einsum("ij,ki->kj", absolute, magnitude)
        tolerance = 1e-12 * scale + (64 * np.finfo(float).eps * max(design.shape)
                                    * (roundoff + scale))
        # Near a bound, the solver can leave a rounding error of either
        # sign. Allow it only if a one-coordinate correction is negligible
        # in both the coefficients and the fitted values. The unconstrained
        # step for coordinate j is -gradient[j] / ||design[:, j]||_2**2.
        peak = absolute.max(axis=0)
        squared = np.einsum("ij,ij->j", design, design)
        ratio = np.divide(squared, peak, out=np.zeros_like(peak), where=peak != 0)
        small = 16 * np.finfo(float).eps * np.minimum(
            np.abs(rows).max(axis=1, keepdims=True), solution.max(axis=1, keepdims=True) * peak)
        # A large, unrelated coordinate can make this allowance hide a
        # material error on a smaller scale. For overlapping nonnegative
        # supports, distinguish rows relying on this allowance alone.
        relaxed = None
        if report_relaxed and nonnegative:
            missed = ((gradient < -tolerance) | ((solution > 0) & (gradient > tolerance)))
            relaxed = (missed & (scale > 0)).any(axis=1) & (rows.min(axis=1) >= 0)
        tolerance += small * ratio
        ok = ((gradient >= -tolerance) & ((solution == 0) | (gradient <= tolerance))
              & np.isfinite(gradient) & np.isfinite(tolerance))
        # A subnormal cross product can be smaller than the roundoff
        # allowance even for exact anchor fits. If the allowance is also
        # subnormal, distinguish disjoint support from lost products.
        tiny = np.finfo(float).tiny
        uncertain = (scale < tiny) & (tolerance < tiny)
        if np.any(uncertain):
            overlap = np.einsum("ij,ki->kj", design != 0, rows != 0)
            ok &= ~(overlap & uncertain)
    verified = feasible & ok.all(axis=1)
    return (verified, relaxed) if report_relaxed else verified


def _recovery_rows(design, rows, values, maxiter):
    """Keep the dense limits on each independent problem and total work."""
    if _nnls_exact._within_budget(*design.shape):
        return _nnls_exact._exact_rows(design, rows, values, maxiter)
    return _nnls_exact._sparse_rows(design, rows, values, maxiter, recovery=True)


def _verify_scipy_rows(design, rows, values, maxiter, *, common_scale):
    """Verify a direct or BVLS answer and refine ambiguous rows in place."""
    verified, relaxed = _scipy_optimal(design, rows, values, common_scale=common_scale,
                                        report_relaxed=True)
    if relaxed is None:
        return verified
    suspect = verified & relaxed
    if suspect.any():
        refined = None
        if design.shape[0] >= design.shape[1]:
            refined = _recovery_rows(design, rows[suspect], values[suspect], maxiter)
        if refined is None:
            verified[suspect] = False
        else:
            verified[suspect] = _scipy_optimal(design, rows[suspect], refined, common_scale=common_scale)
            values[suspect] = refined
    return verified


def _exact_shift(values, shift):
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        shifted = np.ldexp(values, shift)
        if not np.isfinite(shifted).all() or not np.array_equal(np.ldexp(shifted, -shift), values):
            raise FloatingPointError("NNLS verification requires reversible binary scaling.")
    return shifted


def _column_exponents(values):
    """Prefer unit-size peaks, retaining safe input units on loss of low bits."""
    exponent = np.frexp(np.max(np.abs(values), axis=0))[1]
    with np.errstate(under="ignore"):
        restored = np.ldexp(np.ldexp(values, -exponent), exponent)
    keep = (exponent <= _MAX_EXPONENT) & np.any(restored != values, axis=0)
    return np.where(keep, 0, exponent)


def _scaled_problem(design, row):
    """Map x to diag(2**shift) x without changing the feasible predictions.

    Relative column sizes can otherwise make a small independent column
    look rank deficient to BVLS. Divide the entire residual by one power of
    two and change variable units independently for each column.
    """
    columns = _column_exponents(design)
    target = _column_exponents(row)
    return (_exact_shift(design, -columns), _exact_shift(row, -target), columns - target)


def _recover_scipy_row(design, row, maxiter, *, wide_basis=False):
    scaled, target, shift = _scaled_problem(design, row)
    limit = 3 * design.shape[1] if maxiter is None else maxiter
    retry = lsq_linear(scaled, target, bounds=(0., np.inf), method="bvls",
                       tol=1e-13, max_iter=limit)
    if retry.success:
        answer = _exact_shift(retry.x, -shift)
        if wide_basis:
            verified = _scipy_optimal(design, row[None, :], answer[None, :])
        else:
            verified = _verify_scipy_rows(design, row[None, :], answer[None, :],
                                           maxiter, common_scale=False)
        if verified[0]:
            return answer
        if (len(design) >= design.shape[1]
                and limit >= 3
                and np.isfinite(answer).all() and answer.min() >= 0
                and design.min() >= 0 and row.min() >= 0):
            # In overdetermined problems a large residual can obscure
            # a coefficient even with small, nonzero overlap. A wide
            # basis passes its reversibly scaled inputs here and checks
            # the inverse shift before accepting the answer.
            coupled = design.shape[1] == 2 and np.any((design[:, 0] > 0) & (design[:, 1] > 0))
            if coupled or len(design) > design.shape[1]:
                exact = _recovery_rows(design, row[None], answer[None], maxiter)
                if exact is not None and _scipy_optimal(design, row[None], exact)[0]:
                    return exact[0]
    raise FloatingPointError("NNLS failed the original-space optimality check after BVLS recovery.")


# Trust only already loaded numerical exports. Missing optional bindings
# disable the screen. Public wrappers may have been installed before import.
def _loaded_export(name, attribute, legacy=None):
    module = sys.modules.get(name)
    if module is None and legacy is not None:
        module = sys.modules.get(legacy)
    return vars(module).get(attribute) if type(module) is type(sys) else None


_STANDARD_NNLS = _loaded_export("scipy.optimize._nnls", "nnls")
_ORIGINAL_COND = _loaded_export("numpy.linalg._linalg", "cond", "numpy.linalg.linalg")
_ORIGINAL_EINSUM = _loaded_export("numpy._core.einsumfunc", "einsum", "numpy.core.einsumfunc")
_ORIGINAL_POTRF = _loaded_export("scipy.linalg._flapack", "dpotrf")
_SCREEN_AVAILABLE = (
    _STANDARD_NNLS is not None
    and type(_ORIGINAL_COND).__name__ == "_ArrayFunctionDispatcher"
    and type(_ORIGINAL_EINSUM) is type(_ORIGINAL_COND)
    and type(_ORIGINAL_POTRF).__name__ == "fortran"
    and getattr(_ORIGINAL_POTRF, "__name__", None) in ("function dpotrf", "dpotrf")
)
_STANDARD_ERRORS = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}


def _ordinary_context():
    return (_SCREEN_AVAILABLE and np.linalg.cond is _ORIGINAL_COND
            and nnls is _STANDARD_NNLS and np.einsum is _ORIGINAL_EINSUM
            and vars(linalg.lapack).get("dpotrf") is _ORIGINAL_POTRF
            and np.geterr() == _STANDARD_ERRORS and np.geterrcall() is None)


# This product is never used to solve the NNLS problem. With T = trace(G),
# G - 2**-24 T I positive definite implies cond(A) < 4096, well below
# the 1e5 refinement threshold. For two columns use lambda_min >= det / T.
# At these sizes dot and Cholesky errors are small relative to the shift.
def _well_conditioned(design):
    m, n = design.shape
    if not 2 <= n <= 16 or m < n or m > 96:
        return False
    try:
        if not _ordinary_context():
            return False
        g = np.einsum("ij,ik->jk", design, design, order="C", optimize=False)
        if g.dtype != np.float64 or not g.flags.c_contiguous or g.shape != (n, n):
            return False
        t = float(g.trace())
        if not t > 0 or not math.isfinite(t):
            return False
        if n == 2:
            return (float(g[0, 0])/t * (float(g[1, 1])/t)
                    - (float(g[0, 1])/t)**2 > 2.**-24)
        g.reshape(-1)[::n+1] -= t * 2.**-24
        f, info = _ORIGINAL_POTRF(g.T, lower=1, clean=0, overwrite_a=1)
        return (info == 0 and type(f) is np.ndarray and f.shape == (n, n)
                and f.dtype == np.float64 and bool(np.isfinite(f).all()))
    except (MemoryError, ArithmeticError, TypeError, ValueError, AttributeError,
            RuntimeError, np.linalg.LinAlgError):
        # Optional screen only. Solver and refinement failures propagate.
        return False


def _checked_scipy_rows(design, rows, maxiter, batch_size, *, batch_eligible=False,
                        condition_attempted=False, pair_reference=None):
    """Check direct solutions and recover unreliable coefficient vectors."""
    result = _scipy_rows(design, rows, maxiter)
    # BPP admission already required a condition number at most 1e4.
    # A finite batch rejection already exceeded 1e4. If its estimate
    # failed instead, keep the independent diagnostic and retry as well.
    safe = batch_eligible or (not condition_attempted and _well_conditioned(design))
    exact = None if safe else refine_coefficients(design, rows, result, maxiter)
    if pair_reference is not None and exact is not None:
        pair_reference.append(exact)
    # Bound the residual workspace even for a tall basis fit.
    size = max(1, min(batch_size, 256, 262144 // max(design.shape)))
    for start in range(0, len(rows), size):
        block = rows[start:start + size]
        values = result[start:start + size]
        if exact is not None:
            verified = _scipy_optimal(design, block, values, common_scale=True)
            # Preserve accurate verified answers, without an absolute
            # tolerance that could hide an error in a small coefficient.
            reference = exact[start:start + size]
            with np.errstate(invalid="ignore", under="ignore", over="ignore"):
                close = np.abs(values - reference) <= 1e-13 * reference
            replace = ~verified | ~close.all(axis=1)
            values[replace] = reference[replace]
            continue
        verified = _verify_scipy_rows(design, block, values, maxiter, common_scale=True)
        for i in np.flatnonzero(~verified):
            values[i] = _recover_scipy_row(design, block[i], maxiter)
    return result


def _original_basis_rows(design, rows, maxiter, *, sensitive=False, screen=None):
    """Preserve the raw basis solver when no common binary scale fits."""
    result = _scipy_rows(design, rows, maxiter)
    exact = refine_coefficients(design, rows, result, maxiter)
    if exact is not None:
        return exact
    for i, row in enumerate(rows):
        scaled, target, shift = _scaled_problem(design, row)
        candidate = _exact_shift(result[i], shift)
        if not _scipy_optimal(scaled, target[None, :], candidate[None, :])[0]:
            answer = _recover_scipy_row(scaled, target, maxiter, wide_basis=True)
            result[i] = _exact_shift(answer, -shift)
    if design.shape[1] > 2:
        if screen is not None and _pair_allowed(design, maxiter, True):
            result = _anchor_identities(design, rows, result, 256, wide=True)
        sensitive = (screen(result.T, rows.T) if screen is not None
                     else sensitive or _weak_mixture(design, rows, result))
    if (_pair_allowed(design, maxiter, sensitive)
            and design.min() >= 0 and rows.min() >= 0):
        # A single wide feature can send every target here. Solve on the
        # original binary inputs, but qualify in the same reversible units
        # as above. No common-scale shortcut is valid for this fallback.
        revised = np.empty_like(result)
        width = max(1, min(256, 262144 // len(design)))
        solve = _pair_exact if design.shape[1] == 2 else _nnls_exact._sensitive_rows
        previous = [] if design.shape[1] > 2 and len(rows) > width else None
        for start in range(0, len(rows), width):
            block = rows[start:start + width]
            exact = solve(design, block, result[start:start + width], maxiter, previous)
            if exact is None:
                return result
            # Every required answer, including recovery, has already passed
            # this check in the same reversible units. A changed answer
            # still needs its own check before any part of the basis commits.
            original = result[start:start + width]
            changed = (original.view(np.uint64) != exact.view(np.uint64)).any(axis=1)
            for i in np.flatnonzero(changed):
                row, answer = block[i], exact[i]
                scaled, target, shift = _scaled_problem(design, row)
                candidate = _exact_shift(answer, shift)
                if not _scipy_optimal(scaled, target[None], candidate[None])[0]:
                    return result
            revised[start:start + width] = exact
        return revised
    return result


def _eligible_design(design):
    """Return the admitted condition, False on rejection or None without an estimate."""
    if design.shape[0] < design.shape[1] or np.any(design < 0):
        return None
    try:
        condition = np.linalg.cond(design)
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(condition) or condition > _BATCH_CONDITION_LIMIT:
        return False
    return float(condition)


def _weak_batch_coefficients(gram, cross, coefficients, condition, height):
    """Screen for support that can change within the normal-equation error.

    For feasible x, let p be the original gradient with positive entries
    suppressed at zero coefficients. Strong convexity bounds the distance
    to the minimizer by ||p|| / sigma_min**2, and the fitted-value error
    by ||p|| / sigma_min. The estimated condition and the largest squared
    column norm give a scale for these bounds, not a forward certificate.
    """
    rank = len(gram)
    # In the admitted nonnegative domain the gradient roundoff scale is
    # A.T @ (Ax + b) = 2 * cross + gradient. Include headroom for forming
    # the Gram products. A zero cross proves disjoint support.
    eta = 64 * np.finfo(float).eps * height
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        error = (math.sqrt(rank) * (1e-12 + 3 * eta) / (1 - eta)) * cross.max(axis=0)
        slack = condition * error
        radius = 2 * condition * slack / gram.diagonal().max()
        weak = (coefficients <= radius) & (cross > 0)
        if not weak.any():
            return None
        # A large positive dual margin separates a genuine inactive bound
        # from a lost coefficient. Use Gram only to request additional work.
        if np.any(weak & (coefficients == 0)):
            dual = np.einsum("ij,jk->ik", gram, coefficients) - cross
            weak &= (coefficients > 0) | ~(dual > slack + error)
        return weak if weak.any() else None


def _stable_batch_rows(gram, cross, coefficients, condition, height):
    """Check independent groups on their own scales, only if needed."""
    weak = _weak_batch_coefficients(gram, cross, coefficients, condition, height)
    if weak is None:
        return True, None
    if gram[0].all():
        return ~weak.any(axis=0), None

    # Nonnegative, reversibly scaled products cannot cancel or underflow
    # to zero here. Connected components of the Gram pattern have disjoint
    # support. No cancellation between coefficients is possible in a singleton.
    pending = (np.count_nonzero(gram, axis=0) > 1) & weak.any(axis=1)
    retry = np.zeros_like(weak)
    while pending.any():
        frontier = gram[pending.argmax()] > 0
        group = frontier.copy()
        while not group.all():
            frontier = gram[frontier].any(axis=0) & ~group
            if not frontier.any():
                break
            group |= frontier
        if group.all():
            return ~weak.any(axis=0), None
        pending[group] = False
        # A column submatrix is no worse conditioned than the full design.
        local = _weak_batch_coefficients(gram[np.ix_(group, group)], cross[group],
                                         coefficients[group], condition, height)
        if local is not None:
            retry[group] = local.any(axis=0)
    return ~retry.any(axis=0), ~retry


_BATCHED_CHOLESKY = _loaded_export("scipy.linalg._batched_linalg", "_cholesky")
_ORIGINAL_CHO_FACTOR = _loaded_export("scipy.linalg._decomp_cholesky", "cho_factor")


def _factor_group(matrix):
    """Factor the upper triangle of the gathered C-order passive block."""
    # SciPy's batched Cholesky factors the transpose of a C-order block
    # using the opposite triangle. Retain that orientation and rounding.
    if (linalg.cho_factor is _ORIGINAL_CHO_FACTOR and _ORIGINAL_CHO_FACTOR is not None
            and _SCREEN_AVAILABLE and linalg.lapack.dpotrf is _ORIGINAL_POTRF
            and _BATCHED_CHOLESKY is not None
            and type(matrix) is np.ndarray and matrix.dtype == np.float64
            and matrix.flags.c_contiguous and len(matrix) > 0):
        factor, info = _ORIGINAL_POTRF(matrix.T, lower=1, clean=0)
        if not info:
            return factor.T, False
    return linalg.cho_factor(matrix, check_finite=False)


_ORIGINAL_CHO_SOLVE = _loaded_export("scipy.linalg._decomp_cholesky", "cho_solve")
_ORIGINAL_POTRS = _loaded_export("scipy.linalg._flapack", "dpotrs")


def _solve_group(factor, rhs):
    """Solve one nonempty matrix RHS with the same upper Cholesky factor."""
    if (linalg.cho_solve is _ORIGINAL_CHO_SOLVE and _ORIGINAL_CHO_SOLVE is not None
            and _ORIGINAL_POTRS is not None and linalg.lapack.dpotrs is _ORIGINAL_POTRS
            and type(_ORIGINAL_POTRS).__name__ == "fortran"
            and type(factor[0]) is type(rhs) is np.ndarray
            and rhs.dtype == factor[0].dtype == np.float64 and rhs.ndim == 2
            and rhs.size and not factor[1]):
        result, info = _ORIGINAL_POTRS(factor[0], rhs, lower=0)
        if not info:
            return result
    return linalg.cho_solve(factor, rhs, check_finite=False)


def _passive_solve(gram, cross, passive, factors):
    """Solve in packed-byte order and original order within each group."""
    result = np.zeros_like(cross)
    if not passive.size:
        return result
    if passive.all():
        key = np.packbits(passive[:, 0]).tobytes()
        factor = factors.get(key)
        if factor is None:
            factor = _factor_group(gram.copy(order="C"))
            if len(factors) >= _FACTOR_CACHE_LIMIT:
                factors.clear()
            factors[key] = factor
        result[:] = _solve_group(factor, cross.copy(order="C"))
        return result

    packed = np.packbits(passive.T, axis=1)
    # A single stable sort supplies the grouping and the original RHS order.
    # lexsort uses the last key as primary, so supply the high byte last.
    if packed.shape[1] == 1:
        keys = packed.ravel()
        order = keys.argsort(kind="stable")
        keys = keys[order]
        changes = keys[1:] != keys[:-1]
    else:
        order = np.lexsort(packed.T[::-1])
        keys = packed[order]
        changes = (keys[1:] != keys[:-1]).any(axis=1)
    ends = (changes.nonzero()[0] + 1).tolist()
    ends.append(len(order))
    start = 0
    for end in ends:
        example = order[start]
        columns = example if end == start + 1 else order[start:end]
        start = end
        indices = passive[:, example].nonzero()[0]
        if not indices.size:
            continue
        rows = indices[:, None]
        key = packed[example].tobytes()
        factor = factors.get(key)
        if factor is None:
            factor = _factor_group(gram[rows, indices])
            if len(factors) >= _FACTOR_CACHE_LIMIT:
                factors.clear()
            factors[key] = factor
        result[rows, columns] = _solve_group(factor, cross[rows, columns])
    return result


def _batched_block(design, targets, gram, maxiter, *, matmul=np.matmul):
    """Return candidate, per-RHS convergence flags and the unchanged cross."""
    cross = matmul(design.T, targets)
    if not np.isfinite(cross).all():
        raise FloatingPointError("NNLS products overflowed.")
    if maxiter == 2 and cross.min() >= np.finfo(float).tiny:
        # With a positive normal cross, every column enters on the
        # first pivot. No inactive gradient is needed after this solve.
        # Solve with the original gathered layouts. Retain the full block
        # for the original-space checks on any feasible candidates.
        factor = linalg.cho_factor(gram.copy(order="C"), check_finite=False)
        coefficients = np.empty_like(cross)
        coefficients[:] = linalg.cho_solve(
            factor, cross.copy(order="C"), check_finite=False)

        tol = 64 * np.finfo(float).eps * np.maximum(
            np.max(np.abs(coefficients), axis=0), np.finfo(float).tiny)
        remove = coefficients < -tol
        # The first pivot always improved on the initial violation count,
        # so the second pivot removes exactly the negative passive entries
        # outside the primal tolerance. Zero cross entries take the general
        # path below with the same budget.
        retry = np.flatnonzero(remove.any(axis=0))
        converged = (coefficients >= 0).all(axis=0)
        if retry.size:
            passive = ~remove[:, retry]
            solved = _passive_solve(gram, cross[:, retry], passive, {})
            gradient = matmul(gram, solved) - cross[:, retry]
            scale = 1e-12 * np.maximum(cross[:, retry], np.finfo(float).tiny)
            converged[retry] = ((solved >= 0) & (passive | (gradient >= -scale))).all(axis=0)
            coefficients[:, retry] = solved
        return coefficients, converged, cross
    rank, rhs = cross.shape
    # A normal positive cross puts every variable in the first passive
    # set. Preserve the gathered F layout and the same initial retry state.
    active = (maxiter > 0 and np.geterr()["under"] == "ignore"
              and cross.min() >= np.finfo(float).tiny)
    if active:
        passive = np.ones((rank, rhs), dtype=bool, order="F")
        factors = {}
        solved = _passive_solve(gram, cross.copy(order="F"), passive, factors)
        coefficients = np.empty_like(cross)
        coefficients[:] = solved
        gradient = matmul(gram, solved) - cross
        first = coefficients < -64 * np.finfo(float).eps * np.maximum(
            np.abs(coefficients).max(axis=0), np.finfo(float).tiny)
        if not first.any():
            return coefficients, np.ones(rhs, dtype=bool), cross
    else:
        coefficients = np.zeros_like(cross)
        passive = np.zeros((rank, rhs), dtype=bool)
        gradient = -cross
        factors = {}
    # Coordinatewise scale, unlike a single RHS scale, does not hide small
    # columns behind a large one. No absolute unit floor is introduced.
    tolerance = 1e-12 * np.maximum(np.abs(cross), np.finfo(float).tiny)
    best_count = np.full(rhs, rank if active else rank + 1, dtype=int)
    retries = np.full(rhs, 3, dtype=int)
    for iteration in range(int(active), maxiter + 1):
        if not iteration:
            violations = cross > tolerance
        elif iteration == 1 and active:
            violations = first
        else:
            primal_tolerance = 64 * np.finfo(float).eps * np.maximum(
                np.max(np.abs(coefficients), axis=0), np.finfo(float).tiny
            )
            violations = (passive & (coefficients < -primal_tolerance)) | (
                ~passive & (gradient < -tolerance)
            )
        counts = violations.sum(axis=0)
        pending = np.flatnonzero(counts)
        if not pending.size or iteration == maxiter:
            break
        if iteration == 0:
            # Every pending column improves on its initial best count, rank + 1.
            best_count[pending] = counts[pending]
            passive[:] = violations
        elif iteration == 1 and active:
            # The first pivot admitted the whole rank, so no column
            # needs a single-index retry on this step.
            retries[pending] -= counts[pending] == rank
            best_count[pending] = counts[pending]
            passive ^= violations
        elif iteration <= 3:
            # Each RHS still has at least one retry on entry. Thus both
            # outcomes pivot every violation. Retain each RHS's own state.
            before = best_count[pending]
            current = counts[pending]
            retries[pending] = np.where(current < before, 3, retries[pending] - 1)
            best_count[pending] = np.minimum(current, before)
            passive ^= violations
        else:
            for column in pending:
                if counts[column] < best_count[column]:
                    best_count[column], retries[column] = counts[column], 3
                    passive[violations[:, column], column] ^= True
                elif retries[column] > 0:
                    retries[column] -= 1
                    passive[violations[:, column], column] ^= True
                else:
                    passive[np.flatnonzero(violations[:, column])[-1], column] ^= True
        solved = _passive_solve(gram, cross[:, pending], passive[:, pending], factors)
        coefficients[:, pending] = solved
        gradient[:, pending] = matmul(gram, solved) - cross[:, pending]
    return coefficients, counts == 0, cross


def _qualified_rows(design, targets, coefficients, *, matmul=np.matmul, cross_scale=None,
                    basis_previous=None):
    """Check finite feasible solutions and KKT against ORIGINAL design/targets.

    A residual workspace is limited to one block, never all input rows. The
    tolerance is coordinatewise and bounds matrix-product roundoff separately
    from the 1e-12 stopping tolerance. Negative coefficients are not silently
    clipped: a row with even a small negative value uses the reference solver.
    A supplied cross_scale belongs to this exact admitted nonnegative BPP
    block. Reuse requires the same target layout as the absolute-value product.
    """
    if (basis_previous is not None and cross_scale is None
            and _uses_native_product(matmul, np)
            and type(design) is np.ndarray and type(targets) is np.ndarray
            and type(coefficients) is np.ndarray and type(basis_previous) is np.ndarray
            and design.dtype == targets.dtype == coefficients.dtype == basis_previous.dtype == np.float64
            and design.ndim == targets.ndim == coefficients.ndim == 2
            and 0 < design.size <= 262144 and design.shape[1] >= 2
            and 0 < targets.size <= 262144 and targets.shape[0] == design.shape[0]
            and coefficients.shape == basis_previous.shape == (design.shape[1], targets.shape[1])
            and np.count_nonzero(coefficients) == targets.shape[1]):
        # One 1 per target and no other nonzeros proves feasibility. With
        # exact matching targets, both residual and gradient are zero.
        axes = coefficients.argmax(axis=0)
        units = coefficients[axes, np.arange(len(axes))] == 1.
        if units.all() and np.array_equal(targets.T, design.T[axes]):
            # A nonzero target contributes its own normal squared entry
            # (at least 2**-902) to one cross product. An all-zero target
            # is inactive. All roundoff scales are bounded by 2**933 for
            # this design, so the full finite/representability checks pass.
            minimum = design.min()
            low = 2.**(_MIN_EXPONENT - 1)
            if ((minimum >= low or (minimum == 0 and not ((design > 0) & (design < low)).any()))
                    and design.max() <= _MAX_QUALIFICATION_VALUE):
                return units
    feasible = np.isfinite(coefficients).all(axis=0) & (coefficients >= 0).all(axis=0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if (cross_scale is None and basis_previous is None and _uses_native_product(matmul, np)
                and type(design) is type(targets) is type(coefficients) is np.ndarray
                and design.dtype == targets.dtype == coefficients.dtype == np.float64
                and len(design) <= 2**25 and _near_units(design, targets.T, coefficients.T, feasible)):
            return feasible
        # Independently recompute both products from the original inputs.
        # For S = A.T @ (A @ z + b), d = eps * max(A.shape), either
        # gradient evaluation has componentwise error <= 4*d*S. The
        # existing roundoff scale is >= (1-d)**3*S. The 32*d threshold
        # leaves room for both errors inside the original 64*d allowance.
        # Positive bounded inputs ensure normal overlaps and finite scales.
        if (cross_scale is not None and targets.size >= 8192 and 256 <= len(design) <= 2**25
                and 1 <= design.shape[1] <= 64 and _uses_native_product(matmul, np)
                and type(design) is type(targets) is type(coefficients) is type(cross_scale) is np.ndarray
                and design.dtype == targets.dtype == coefficients.dtype == cross_scale.dtype == np.float64
                and _matches_absolute_layout(targets)
                and design.min() >= 2.**-120 and design.max() <= 2.**120
                and targets.min() >= 2.**-120 and targets.max() <= 2.**120):
            z = np.where(feasible, coefficients, 0.)
            if z.max() <= 2.**120 and not ((z > 0) & (z < 2.**-120)).any():
                gram = matmul(design.T, design)
                cross = matmul(design.T, targets)
                estimate = matmul(gram, z) - cross
                budget = 32 * np.finfo(float).eps * len(design) * cross
                strict = (estimate >= -budget) & ((z == 0) | (estimate <= budget))
                if np.array_equal(cross, cross_scale) and (strict | ~feasible).all():
                    return feasible
        fitted = matmul(design, coefficients)
        residual = fitted - targets
        gradient = matmul(design.T, residual)
        if cross_scale is None or not _matches_absolute_layout(targets):
            cross_scale = matmul(design.T, np.abs(targets))
        # A product rounded to zero cannot distinguish underflow from
        # disjoint support. Only exact pair basis refinement can retain an
        # unchanged zero on proof that ||Az-b||² = ||Az||² + ||b||².
        representable = np.any(cross_scale >= np.finfo(float).tiny, axis=0)
        if (type(targets) is not np.ndarray or type(representable) is not np.ndarray
                or not representable.all()):
            representable = ~np.any(targets != 0, axis=0) | representable
        if basis_previous is not None and not representable.all():
            check = (~representable & (cross_scale == 0).all(axis=0)
                     & (coefficients == 0).all(axis=0) & (basis_previous == 0).all(axis=0))
            if check.any():
                support = np.any(design != 0, axis=1)
                representable[check] = ~np.any(targets[np.ix_(support, check)] != 0, axis=0)
        # The original test adds a nonnegative roundoff allowance. If every
        # feasible column already passes the smaller tolerance, we only need
        # to establish that the original allowance would have been finite.
        absolute_projected = None
        if (_uses_native_product(matmul, np)
                and type(design) is np.ndarray and type(targets) is np.ndarray
                and type(coefficients) is np.ndarray and type(cross_scale) is np.ndarray
                and design.size and design.dtype == targets.dtype == coefficients.dtype == cross_scale.dtype == np.float64):
            projected = np.where((coefficients > 0) | (gradient < 0), gradient, 0.0)
            lower = 1e-12 * cross_scale
            absolute_projected = np.abs(projected)
            within = (absolute_projected <= lower).all(axis=0)
            # On this domain every feasible-column product is bounded by
            # 2**32 * 2**450 * (2 * 2**450), comfortably inside float64.
            if ((within | ~feasible).all() and np.isfinite(lower).all()
                    and max(design.shape) <= _MAX_SCALED_DIMENSION and design.min() >= 0
                    and design.max() <= _MAX_QUALIFICATION_VALUE and fitted.max(initial=0.) <= _MAX_QUALIFICATION_VALUE
                    and targets.min(initial=0.) >= 0 and targets.max(initial=0.) <= _MAX_QUALIFICATION_VALUE):
                return feasible & representable
        roundoff_input = np.abs(fitted)
        roundoff_input += np.abs(targets)
        roundoff_scale = matmul(design.T, roundoff_input)
        if absolute_projected is None:
            tolerance = (1e-12 * cross_scale
                         + 64 * np.finfo(float).eps * max(design.shape) * roundoff_scale)
            projected = np.where((coefficients > 0) | (gradient < 0), gradient, 0.0)
        else:
            tolerance = lower + 64 * np.finfo(float).eps * max(design.shape) * roundoff_scale
        finite = (np.isfinite(gradient).all(axis=0)
                  & np.isfinite(tolerance).all(axis=0)
                  & np.isfinite(residual).all(axis=0))
        if absolute_projected is None:
            absolute_projected = np.abs(projected)
        kkt = (absolute_projected <= tolerance).all(axis=0)
    return feasible & finite & kkt & representable


def _matches_absolute_layout(targets):
    # np.abs makes an aligned, compact array. A differently strided operand
    # can choose another native reduction and change a KKT boundary decision.
    if type(targets) is not np.ndarray or not targets.flags.aligned:
        return False
    height, width = targets.shape
    item = targets.itemsize
    if targets.flags.c_contiguous:
        return targets.strides == (width * item, item)
    return targets.flags.f_contiguous and targets.strides == (item, height * item)


def project_nnls(design, rows, *, solver="auto", maxiter=None, batch_size=256,
                 _qr_prepared=None, _qr_capture=None, _qr_owned=False, _basis_fit=False,
                 _sensitive_pair=False, _basis_screen=None, _basis_condition=None):
    """Solve ``min_{z>=0} ||design @ z - row||`` for each input row.

    ``auto`` batches at least 32 rows. ``batched`` requests batching even for
    smaller inputs, but retains the same numerical guards and SciPy fallback.
    Batching is restricted to nonnegative, full-column-rank designs with
    condition <= 1e4 and nonnegative RHS blocks. Small explicit iteration caps
    (< 3 * rank) use SciPy directly so its failure semantics are preserved.
    Failed block solves or row-level KKT checks fall back to public SciPy with
    the original maxiter. Solver errors propagate. Final SciPy answers must
    satisfy feasibility and stationarity checks. Risky designs receive a
    separate exact coefficient check. Otherwise a failed check permits one
    independently checked BVLS solve with the same iteration allowance.

    ``qr`` attempts an economy QR for at least 32 rows and a
    nonnegative design with height >= 2 * rank and condition(R) <= 1e6.
    Private prepared factors require fresh basis and context checks.
    Reduced systems use public SciPy NNLS and original-space qualification.
    Ineligible calls or failed blocks use the existing ``auto`` path with
    the original iteration cap. A short failed tail can therefore use SciPy
    where a larger ``auto`` call would have treated it as a batched tail.

    Extreme magnitudes can use a common reversible power of two for the
    design and each independent RHS. This preserves conditioning. Rows
    with the same scale share a solve. Wider nonnegative projections
    can discard constant residual terms and change variable units with
    mandatory exact refinement. Variable scaling can change conditioning.
    Unsupported ranges raise FloatingPointError.

    Returns a float64 array of shape (len(rows), design.shape[1]). Inputs are
    never modified. This internal helper also permits signed input via SciPy.
    """
    if not isinstance(solver, str) or solver not in ("auto", "scipy", "batched", "qr"):
        raise ValueError("solver must be 'auto', 'scipy', 'batched', or 'qr'.")
    batch_size = _positive_integer(batch_size, "batch_size")
    if maxiter is not None:
        maxiter = _positive_integer(maxiter, "maxiter")
    if np.iscomplexobj(design) or np.iscomplexobj(rows):
        raise ValueError("NNLS inputs must be real-valued.")
    design = np.asarray(design, dtype=np.float64, order="C")
    rows = np.asarray(rows, dtype=np.float64)
    if design.ndim != 2 or rows.ndim != 2:
        raise ValueError("design and rows must be two-dimensional.")
    if min(design.shape) < 1 or rows.shape[1] != design.shape[0]:
        raise ValueError("NNLS input shapes are incompatible or empty.")
    if not np.isfinite(design).all():
        raise ValueError("NNLS inputs must contain only finite values.")
    if not len(rows):
        return np.empty((0, design.shape[1]), dtype=np.float64)
    if max(design.shape + rows.shape) > _MAX_SCALED_DIMENSION:
        raise FloatingPointError("NNLS dimensions exceed the supported numerical range.")
    design_bounds = _magnitude_bounds(design)
    bounds = _combine_bounds(design_bounds, _magnitude_bounds(rows))
    matmul = nnls_matmul() if solver != "scipy" else np.matmul
    # Limit short, dense projection problems to the shared initial solve
    # and one regrouping before sending unresolved targets to SciPy.
    # These limits bound the measured performance policy, not accuracy.
    adaptive = (type(solver) is str and solver == "auto" and not _basis_fit
                and 8 <= design.shape[1] <= 24
                and design.shape[0] <= 64 and len(rows) >= _AUTO_MIN_ROWS)
    # Only a whole-group direct solve can supply a reusable exact reference.
    pair_reference = [] if design.shape[1] == 2 or _sensitive_pair or not _basis_fit else None
    products = [] if (not _sensitive_pair and (2 < design.shape[1] <= 512 or (_basis_fit and design.shape[1] == 2))
                      and len(rows) * design.shape[1] <= 262144) else None
    if _within_range(bounds):
        if adaptive:
            result = _project_unscaled(design, rows, solver, maxiter, batch_size,
                                       matmul=matmul, adaptive=True, screen_products=products)
        elif _qr_prepared is not None or _qr_capture is not None:
            result = _project_unscaled(design, rows, solver, maxiter, batch_size,
                matmul=matmul, _qr_prepared=_qr_prepared,
                _qr_capture=_qr_capture, _qr_owned=_qr_owned)
        else:
            result = _project_unscaled(design, rows, solver, maxiter, batch_size,
                                       matmul=matmul, pair_reference=pair_reference, screen_products=products,
                                       basis_condition=_basis_condition)
    else:
        wide = [] if not _basis_fit else None
        try:
            prepared = _prepare_scale_groups(design, rows, design_bounds, wide)
        except FloatingPointError:
            # Only the basis solver has a raw-input fallback. Never retry
            # a solver or check failure.
            if not _basis_fit:
                raise
            return _original_basis_rows(design, rows, maxiter, sensitive=_sensitive_pair,
                                        screen=_basis_screen)
        result = np.empty((len(rows), design.shape[1]), dtype=np.float64)
        if wide:
            indices = np.asarray(wide, dtype=np.intp)
            result[indices] = _wide_projection(design, rows[indices], maxiter, batch_size)
        for indices, scaled_design, scaled_rows in prepared:
            result[indices] = _project_unscaled(
                scaled_design, scaled_rows, solver, maxiter, batch_size, matmul=matmul, adaptive=adaptive
            )
    if not np.isfinite(result).all() or np.any(result < 0):
        raise FloatingPointError("NNLS returned nonfinite or negative coefficients.")
    if _basis_fit and design.shape[1] > 2:
        if _basis_screen is not None and _pair_allowed(design, maxiter, True):
            result = _anchor_identities(
                design, rows, result, batch_size, matmul=matmul,
                accelerated=((maxiter is None or maxiter >= 3 * design.shape[1])
                             and (solver == "batched" or (solver in ("auto", "qr")
                                                          and len(rows) >= _AUTO_MIN_ROWS))),
                wide=not _within_range(bounds))
        _sensitive_pair = (_basis_screen(result.T, rows.T, products) if _basis_screen is not None
                           else _sensitive_pair or _weak_mixture(design, rows, result, products=products))
    if _pair_allowed(design, maxiter, _sensitive_pair or not _basis_fit):
        if pair_reference and pair_reference[0] is result:
            return result
        if _within_range(bounds):
            reference = pair_reference[0] if pair_reference else None
            _pair_refine(design, rows, result, maxiter, batch_size, _basis_fit,
                         solver, matmul, reference, _sensitive_pair, _basis_screen, products)
        else:
            revised = np.empty_like(result) if _basis_fit else result
            for indices, scaled_design, scaled_rows in prepared:
                local = result[indices]
                # An extreme feature in any scale group can amplify errors
                # in other groups. Check the entire basis before committing.
                success = _pair_refine(scaled_design, scaled_rows, local, maxiter, batch_size,
                                       _basis_fit, solver, matmul,
                                       sensitive=_sensitive_pair or _basis_fit)
                if _basis_fit and not success:
                    return result
                revised[indices] = local
            result = revised
    return result


def _pair_allowed(design, maxiter, sensitive=False):
    if maxiter is not None and maxiter < 3:
        return False
    if design.shape[1] > 2:
        return sensitive and len(design) >= design.shape[1]
    return design.shape[1] == 2 and len(design) >= 2


def _pair_risk(design):
    """Return column norms and correlation of a nonnegative two-column design."""
    gram = np.einsum("ij,ik->jk", design, design)
    norms = np.sqrt(gram.diagonal())
    overlap = gram[0, 1]
    if not overlap:
        return norms, 0.
    # A zero normalized overlap after a positive dot product signals
    # underflow. Treat it as maximal risk, never as disjoint support.
    rho = (overlap / norms[0]) / norms[1]
    return norms, rho if rho else 1.


def _pair_mask(design, rows, values, norms, rho):
    """Check the face numerators in normalized units, including both sides of zero."""
    # For column-major targets we can stream across independent rows.
    # Keep the original contraction order when reducing along a contiguous row.
    if rows.flags.f_contiguous and len(rows) >= 8 and design.size <= 262144:
        design = np.asfortranarray(design)
    raw = np.einsum("ij,ki->kj", design, rows)
    crosses = raw / norms
    opposite = rho * crosses[:, ::-1]
    # Screen before sparse reduction. At large heights allow 16 eps per
    # term since a face numerator subtracts two normalized products.
    tolerance = max(2.**-26, 2.**-48 * (len(design) + 1))
    slack = (tolerance * np.maximum(crosses[:, 0], crosses[:, 1]))[:, None]
    positive = values > 0
    weak = np.where(positive, (values * norms <= slack) | (crosses - opposite <= slack),
                    opposite - crosses <= slack)
    overlap = raw > 0
    selected = (positive | overlap) & weak | (overlap & (crosses == 0))
    return selected[:, 0] | selected[:, 1]


def _weak_weights(design, rows, values, matmul, *, anchors=None, products=None):
    """Screen for a weak contribution or a numerically uncertain inactive bound."""
    # In unit directions the weights are x_j ||A_j|| and the gradient
    # is (G x - c)_j / ||A_j||. Compare both on each target's own scale.
    # A balancing feature can hide a weak weight from a test on the
    # component lengths alone. Estimates select checks, never answers.
    with np.errstate(all="ignore"):
        height, rank = design.shape
        gram, crosses = products or (None, None)
        norms = np.sqrt(gram.diagonal() if gram is not None else np.einsum("ij,ij->j", design, design))
        if not norms.all() or not np.isfinite(norms).all():
            return np.ones(len(rows), dtype=bool)
        flagged = np.zeros(len(rows), dtype=bool)
        tolerance = 2.**-26 + 16 * np.finfo(float).eps * height
        # Short reference solves use direct contractions. Bound temporary
        # storage even when the Gram matrix would be larger than the block.
        direct = gram is None and (matmul is None or len(rows) < rank or rank > 512)
        width = max(1, 262144 // (height if direct else rank))
        for start in range(0, len(rows), width):
            part = slice(start, start + width)
            weights = values[part]
            strength = weights * norms
            margin = tolerance * strength.max(axis=1)
            possible = strength <= margin[:, None]
            if anchors is not None and width >= len(rows) and products:
                # Only skip a dual product known to be finite. Otherwise
                # preserve its nonfinite check even on non-anchor rows.
                if weights.max() <= 2.**32 and gram.max() <= 2.**940:
                    possible[anchors] = False
            if not possible.any():
                continue
            if direct:
                cross = np.einsum("ki,ij->kj", rows[part], design)
                fitted = np.einsum("kj,ij->ki", weights, design)
                dual = np.einsum("ki,ij->kj", fitted - rows[part], design)
            else:
                if gram is None:
                    gram = matmul(design.T, design)
                cross = crosses[part] if crosses is not None else matmul(rows[part], design)
                if matmul is None:
                    matmul = nnls_matmul()
                dual = matmul(weights, gram) - cross
            # A strictly positive dual margin separates an inactive bound
            # from a coefficient lost to rounding. Disjoint zeros are safe.
            weak = (weights > 0) | ((cross > 0) & (dual <= margin[:, None] * norms))
            flagged[part] = (possible & weak).any(axis=1) | ~np.isfinite(dual).all(axis=1)
        if anchors is not None:
            flagged[anchors] = False
        return flagged


def _weak_mixture(design, rows, values, anchors=None, products=None, matmul=None):
    """A large residual can amplify small errors in the fitted basis."""
    if not products and matmul is None:
        matmul = nnls_matmul()
    flagged = _weak_weights(design, rows, values, matmul, anchors=anchors, products=products)
    # Verify copies in bounded groups. Each flagged target must match
    # its own chosen anchor exactly, even when several share an axis.
    indices = np.flatnonzero(flagged)
    width = max(1, 262144 // len(design))
    for start in range(0, len(indices), width):
        ids = indices[start:start + width]
        if not np.array_equal(rows[ids], design.T[values[ids].argmax(axis=1)]):
            return True
    return False


def _anchor_identities(design, rows, values, batch_size, *, matmul=np.matmul,
                       accelerated=False, wide=False):
    """Qualify exact unit solutions before screening a higher-rank SPA basis."""
    if design.min() < 0 or rows.min() < 0:
        return values
    # SPA has already checked the anchor rank. Exact equality proves that
    # the unit vector is the unique zero-residual solution. Do not rely on
    # the floating solution to identify the winning coordinate.
    column = np.full(len(rows), -1, dtype=np.intp)
    width = max(1, min(batch_size, 256, 262144 // len(design)))
    if design.size * len(rows) <= 8192:
        same = (rows[:, None, :] == design.T[None, :, :]).all(axis=2)
        targets, axes = np.nonzero(same)
        column[targets] = axes
    else:
        stride = max(1, 262144 // design.shape[1])
        for start in range(0, len(rows), stride):
            block = rows[start:start + stride]
            possible = block[:, 0, None] == design[0]
            if np.count_nonzero(possible) > 4 * design.shape[1]:
                peaks = design.argmax(axis=0)
                possible &= block[:, peaks] == design[peaks, np.arange(len(peaks))]
                # A single value discriminates poorly on binary or sparse data.
                # These comparisons can only eliminate impossible matches.
                for i in range(1, min(8, len(design))):
                    possible &= block[:, i, None] == design[i]
            indices, candidates = np.nonzero(possible)
            for offset in range(0, len(indices), width):
                part = slice(offset, offset + width)
                targets, axes = indices[part], candidates[part]
                match = (block[targets] == design.T[axes]).all(axis=1)
                column[start + targets[match]] = axes[match]
    matched = np.flatnonzero(column >= 0)
    changed = (values[matched, column[matched]] != 1.) | (np.count_nonzero(values[matched], axis=1) != 1)
    selected = matched[changed]
    if not len(selected):
        return values
    proposed = values.copy()
    proposed[selected] = 0.
    proposed[selected, column[selected]] = 1.
    for start in range(0, len(selected), width):
        indices = selected[start:start + width]
        if wide:
            for i in indices:
                if accelerated:
                    bounds = _combine_bounds(_magnitude_bounds(design), _magnitude_bounds(rows[i]))
                    scaled, targets = _binary_scale(design, rows[i:i + 1], _scale_exponent(bounds))
                    answer = proposed[i:i + 1]
                    if not _qualified_rows(scaled, targets.T, answer.T, matmul=matmul,
                                           basis_previous=values[i:i + 1].T)[0]:
                        return values
                else:
                    scaled, target, shift = _scaled_problem(design, rows[i])
                    targets = target[None]
                    answer = _exact_shift(proposed[i], shift)[None]
                if not _scipy_optimal(scaled, targets, answer)[0]:
                    return values
        else:
            targets = rows[indices]
            exact = proposed[indices]
            if not _scipy_optimal(design, targets, exact, common_scale=True,
                                  unit_columns=column[indices]).all():
                return values
            if accelerated and not _qualified_rows(
                    design, targets.T, exact.T, matmul=matmul, basis_previous=values[indices].T).all():
                return values
    return proposed


def _basis_units(design, rows, values, norms, rho, products=None):
    """Return exact anchor identities, or None when the whole basis needs checking."""
    limit = 2.**-26 * norms.max()
    threshold = 2.**-26 * design.max()
    if (norms.min() <= limit or np.ptp(design[:, 0]) <= threshold or np.ptp(design[:, 1]) <= threshold
            or (design.min() <= threshold and np.min(design, where=design > 0, initial=np.inf) <= threshold)):
        return None
    peak = values.max(axis=0)
    if not peak.all():
        return None
    # An error in a small mixing weight can be amplified by a large
    # projection residual even if the fitted columns are nearly orthogonal.
    lengths, angle = _pair_risk(values / peak)
    relative = lengths * (peak / peak.max())
    if relative.min() <= 2.**-26 * relative.max() or 1. - angle * angle <= 2.**-12:
        return None
    # Also catch weak weights hidden by a second, balancing feature.
    # The anchors themselves have known unit solutions on a boundary.
    width = max(1, 262144 // len(design))
    units = np.empty(values.shape, dtype=bool)
    peaks = design.argmax(axis=0)
    for start in range(0, len(rows), width):
        block = rows[start:start + width]
        matches = units[start:start + width]
        for j, i in enumerate(peaks):
            # Reject nonmatches cheaply before comparing full targets.
            possible = block[:, i] == design[i, j]
            matches[:, j] = possible
            matches[possible, j] = (block[possible] == design[:, j]).all(axis=1)
        if products:
            # Only certify positive interior rows. The factor four covers
            # both nonnegative dot products and the subtraction in the
            # face test. Keep the original contraction on any uncertainty.
            strength = values[start:start + width] * norms
            c = products[1][start:start + width] / norms
            upper = 4 * max(2.**-26, 2.**-48 * (len(design) + 1)) * np.maximum(c[:, 0], c[:, 1])
            safe = (strength > upper[:, None]) & (c - rho * c[:, ::-1] > upper[:, None])
            if (safe.all(axis=1) | matches.any(axis=1)).all():
                continue
        weak = _pair_mask(design, block, values[start:start + width], norms, rho)
        if np.any(weak & ~matches.any(axis=1)):
            return None
    return units


def _pair_exact(design, targets, hints, maxiter, previous=None):
    """Use byte-identical right-hand sides once for hint-independent pair solves."""
    # The required solve has already succeeded. An oversized component
    # may keep its verified hint only on this supplemental path.
    if not _nnls_exact._within_budget(*design.shape):
        return _nnls_exact._sparse_rows(design, targets, hints, maxiter, supplemental=True)
    if maxiter is None or maxiter >= 6:
        binary = _nnls_exact._binary_pairs(design, targets, previous)
        if binary is not None:
            return binary
    if (maxiter is None or maxiter >= 6) and len(targets) >= 32:
        row = np.dtype((np.void, design.shape[0] * 8))
        keys = np.ascontiguousarray(targets).view(row).ravel()
        unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        if len(first) * 2 <= len(keys):
            # Reuse only within this call, for a byte-identical scaled
            # design and the same unique targets. Qualification still
            # runs on the entire selection in its original order.
            key = design.tobytes() if previous is not None else None
            if previous and previous[0] == key and np.array_equal(previous[1], unique):
                return previous[2][inverse]
            if previous:
                previous.clear()
            # Sorting by first occurrence retains the order of range errors.
            order = first.argsort()
            indices = first[order]
            exact = _nnls_exact._exact_rows(design, targets[indices], hints[indices], maxiter)
            if exact is None:
                return None
            if previous is not None:
                previous[:] = key, unique, exact[order.argsort()]
                return previous[2][inverse]
            return exact[order.argsort()[inverse]]
    return _nnls_exact._exact_rows(design, targets, hints, maxiter)


def _pair_refine(design, rows, result, maxiter, batch_size, basis, solver,
                 matmul, reference=None, sensitive=False, basis_screen=None, products=None):
    """Recheck sensitive fits or individual weak rows after the required solve."""
    if design.min() < 0:
        return
    units = None
    selected_rows = None
    accelerated = ((maxiter is None or maxiter >= 3 * design.shape[1])
                   and (solver == "batched" or (solver in ("auto", "qr") and len(rows) >= _AUTO_MIN_ROWS)))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if sensitive:
            all_rows = True
        elif design.shape[1] > 2:
            # Unflagged higher-rank projections only. Disjoint columns
            # have no cancellation between competing contributions.
            if np.count_nonzero(design[0]) <= 1 and (np.count_nonzero(design, axis=1) <= 1).all():
                return
            selected_rows = _weak_weights(design, rows, result, matmul if accelerated else None,
                                         products=products)
            if not selected_rows.any():
                return
            all_rows = False
        else:
            norms, rho = _pair_risk(design)
            # Even disjoint anchors can fit nearly parallel columns
            # when other features mix the anchors.
            if not basis and not rho:
                return
            all_rows = 1. - rho * rho <= 2.**-12
        if basis:
            if not all_rows:
                units = _basis_units(design, rows, result, norms, rho, products if _uses_native_product(matmul, np) else None)
                if units is not None:
                    # An identical target has a zero-residual unit solution.
                    # Only change inexact copies, subject to the usual vetoes.
                    replace = units.any(axis=1) & (units != result).any(axis=1)
                    if basis_screen is not None:
                        proposed = result.T.copy(order="C").T
                        proposed[replace] = units[replace]
                        if basis_screen(proposed.T, rows.T):
                            units = None
                    if units is not None and (not replace.any() or rows.min() < 0):
                        return
        elif selected_rows is None and not all_rows and len(rows) == 1:
            if rows.min() < 0:
                return
            raw = np.einsum("ij,i->j", design, rows[0])
            u, v = raw / norms
            margin = max(2.**-26, 2.**-48 * (len(design) + 1)) * max(u, v)
            x, y = result[0]
            for c, other, z, scale, cross in ((u, v, x, norms[0], raw[0]),
                                              (v, u, y, norms[1], raw[1])):
                if z > 0:
                    if c - rho * other <= margin or z * scale <= margin:
                        break
                elif cross and (not c or rho * other - c <= margin):
                    break
            else:
                return
            all_rows = True
    if basis:
        revised = result.copy() if units is not None else np.empty_like(result)
    width = max(1, min(batch_size, 256, 262144 // len(design)))
    previous = [] if len(rows) > width else None
    for start in range(0, len(rows), width):
        block = rows[start:start + width]
        values = result[start:start + width]
        if units is not None:
            indices = np.flatnonzero(replace[start:start + width])
            if not len(indices):
                continue
        elif basis or (all_rows and block.min() >= 0):
            if basis and block.min() < 0:
                return
            indices = slice(None)
        else:
            if selected_rows is not None:
                keep = selected_rows[start:start + width]
                if block.min() < 0:
                    keep &= block.min(axis=1) >= 0
            elif all_rows:
                keep = block.min(axis=1) >= 0
            else:
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    keep = _pair_mask(design, block, values, norms, rho)
                if block.min() < 0:
                    keep &= block.min(axis=1) >= 0
            if not keep.any():
                continue
            indices = slice(None) if keep.all() else np.flatnonzero(keep)
        targets = block[indices]
        if units is not None:
            exact = units[start:start + width][indices].astype(np.float64)
        elif reference is None and design.shape[1] > 2:
            exact = _nnls_exact._sensitive_rows(design, targets, values[indices], maxiter, previous)
        elif reference is None:
            exact = _pair_exact(design, targets, values[indices], maxiter, previous)
        else:
            exact = reference[start:start + width][indices]
            if not basis and np.array_equal(values[indices], exact):
                continue
        if exact is None:
            return
        verified = (_scipy_optimal(design, targets, exact, common_scale=True)
                    if units is None else _scipy_optimal(design, targets, exact, common_scale=True,
                                                         unit_columns=exact.argmax(axis=1)))
        if accelerated and basis:
            verified &= _qualified_rows(design, targets.T, exact.T, matmul=matmul,
                                        basis_previous=values[indices].T)
        elif accelerated:
            verified &= _qualified_rows(design, targets.T, exact.T, matmul=matmul)
        if basis:
            if not verified.all():
                return
            revised[start:start + width][indices] = exact
        elif verified.all():
            values[indices] = exact
        else:
            selected = np.arange(len(block)) if isinstance(indices, slice) else indices
            values[selected[verified]] = exact[verified]
    if basis:
        result[:] = revised
    return True


def _magnitude_bounds(values):
    """Inclusive frexp exponents of nonzero finite input values."""
    if type(values) is np.ndarray and values.dtype == np.float64 and values.size:
        minimum = float(values.min())
        if minimum >= 0:
            maximum = float(values.max())
            if not math.isfinite(maximum):
                raise ValueError("NNLS inputs must contain only finite values.")
            if maximum == 0:
                return None
            if minimum == 0:
                # Nonnegative binary64 encodings are ordered. Decrement
                # into a temporary so both signs of zero follow positives.
                bits = int((values.view(np.uint64) - np.uint64(1)).min()) + 1
                minimum = float(np.uint64(bits).view(np.float64))
            if minimum >= np.finfo(float).tiny:
                return math.frexp(minimum)[1], math.frexp(maximum)[1]
    absolute = np.abs(values)
    maximum = float(np.max(absolute, initial=0.0))
    if not math.isfinite(maximum):
        raise ValueError("NNLS inputs must contain only finite values.")
    if maximum == 0:
        return None
    minimum = float(np.min(absolute, where=absolute != 0, initial=np.inf))
    return math.frexp(minimum)[1], math.frexp(maximum)[1]


def _combine_bounds(*bounds):
    present = [bound for bound in bounds if bound is not None]
    if not present:
        return None
    return min(bound[0] for bound in present), max(bound[1] for bound in present)


def _within_range(bounds):
    return bounds is None or (_MIN_EXPONENT <= bounds[0] and bounds[1] <= _MAX_EXPONENT)


def _scale_exponent(bounds):
    if bounds is None or _within_range(bounds):
        return 0
    lower, upper = bounds[1] - _MAX_EXPONENT, bounds[0] - _MIN_EXPONENT
    if lower > upper:
        raise FloatingPointError(
            "NNLS input exponent span exceeds the supported scaling range; "
            "this is not a claim that the mathematical problem is unsolvable."
        )
    return min(max(bounds[1], lower), upper)


def _binary_scale(design, rows, exponent):
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        scaled_design = np.ldexp(design, -exponent)
        scaled_rows = np.ldexp(rows, -exponent)
        if (not np.array_equal(np.ldexp(scaled_design, exponent), design)
                or not np.array_equal(np.ldexp(scaled_rows, exponent), rows)):
            raise FloatingPointError("NNLS binary scaling is not exactly reversible.")
    if not _within_range(_combine_bounds(
            _magnitude_bounds(scaled_design), _magnitude_bounds(scaled_rows))):
        raise FloatingPointError("NNLS scaled inputs exceed the supported range.")
    return scaled_design, scaled_rows


def _wide_projection(design, rows, maxiter, batch_size):
    """Qualify unusually wide projections in equivalent variable units."""
    # A feature with an all-zero design row adds a constant to every
    # objective. Remove only these rows, before selecting binary powers.
    support = design.any(axis=1)
    compact = design[support]
    targets = rows[:, support]
    message = ("NNLS input exponent span exceeds the supported scaling range; "
               "this is not a claim that the mathematical problem is unsolvable.")
    if (len(compact) < design.shape[1] or compact.min() < 0 or rows.min() < 0):
        raise FloatingPointError(message)
    # Removing constant terms can already put some rows back inside the
    # ordinary range. Give those rows the same common scale as if the
    # constant features had never been present.
    remaining = []
    groups = _prepare_scale_groups(compact, targets, _magnitude_bounds(compact), remaining)
    prepared = [(indices, a, b, None) for indices, a, b in groups]
    if remaining:
        indices = np.asarray(remaining, dtype=np.intp)
        columns = np.frexp(compact.max(axis=0))[1]
        peaks = np.frexp(targets[indices].max(axis=1))[1]
        try:
            scaled = _exact_shift(compact, -columns)
            normalized = _exact_shift(targets[indices], -peaks[:, None])
        except FloatingPointError as exc:
            raise FloatingPointError(message) from exc
        # Nonzero Gram and cross terms are at least 2**-982. Even after
        # multiplying by the 1e-12 stationarity allowance they remain normal.
        # Peaks are below one. Check every group before the first solve.
        low = _magnitude_bounds(scaled)[0]
        rhs = _magnitude_bounds(normalized)
        if low < -490 or (rhs is not None and low + rhs[0] < -980):
            raise FloatingPointError(message)
        prepared.append((indices, scaled, normalized, columns - peaks[:, None]))
    result = np.empty((len(rows), design.shape[1]), dtype=np.float64)
    width = max(1, min(batch_size, 256, 262144 // len(compact)))
    for indices, scaled, normalized, shifts in prepared:
        for start in range(0, len(indices), width):
            block = slice(start, start + width)
            selected = indices[block]
            hints = _scipy_rows(scaled, normalized[block], maxiter)
            # Positive binary changes of units preserve the active face. Only
            # use that hint. Solve and round on the original stored numbers.
            exact = _recovery_rows(compact, targets[selected], hints, maxiter)
            if exact is None:
                raise FloatingPointError("NNLS wide projection requires bounded exact refinement.")
            check = exact if shifts is None else _exact_shift(exact, shifts[block])
            if not _scipy_optimal(scaled, normalized[block], check).all():
                raise FloatingPointError("NNLS wide projection failed the optimality check.")
            result[selected] = exact
    return result


def _prepare_scale_groups(design, rows, design_bounds, wide=None):
    """Validate all independent RHS groups before any numerical solve."""
    membership = {}
    for index, row in enumerate(rows):
        bounds = _combine_bounds(design_bounds, _magnitude_bounds(row))
        if wide is not None and bounds and bounds[1] - bounds[0] > _MAX_EXPONENT - _MIN_EXPONENT:
            wide.append(index)
            continue
        exponent = _scale_exponent(bounds)
        membership.setdefault(exponent, []).append(index)
    prepared = []
    for exponent, members in sorted(membership.items()):
        indices = np.asarray(members, dtype=np.intp)
        if exponent:
            scaled_design, scaled_rows = _binary_scale(design, rows[indices], exponent)
        else:
            scaled_design, scaled_rows = design, rows[indices]
        prepared.append((indices, scaled_design, scaled_rows))
    return prepared


def _project_unscaled(design, rows, solver, maxiter, batch_size, *, matmul=np.matmul, adaptive=False,
                      pair_reference=None, _qr_prepared=None, _qr_capture=None, _qr_owned=False,
                      screen_products=None, basis_condition=None):
    """Existing guarded solver on validated, ordinary-scale arrays."""
    if solver == "qr":
        if _qr_prepared is not None or _qr_capture is not None:
            return _project_qr(design, rows, maxiter, batch_size, matmul=matmul,
                _qr_prepared=_qr_prepared, _qr_capture=_qr_capture, _qr_owned=_qr_owned, pair_reference=pair_reference)
        return _project_qr(design, rows, maxiter, batch_size, matmul=matmul, pair_reference=pair_reference)
    rank = design.shape[1]
    if (solver == "scipy" or not len(rows)
            or (solver == "auto" and len(rows) < _AUTO_MIN_ROWS)
            or (maxiter is not None and maxiter < 3 * rank)):
        return _checked_scipy_rows(design, rows, maxiter, batch_size, pair_reference=pair_reference)
    if basis_condition is None:
        admission = _eligible_design(design)
    else:
        admission = basis_condition if basis_condition <= _BATCH_CONDITION_LIMIT else False
    if not admission:
        return _checked_scipy_rows(design, rows, maxiter, batch_size,
                                   condition_attempted=admission is False, pair_reference=pair_reference)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gram = matmul(design.T, design)
    if not np.isfinite(gram).all() or np.any(np.diag(gram) < np.finfo(float).tiny):
        return _checked_scipy_rows(design, rows, maxiter, batch_size, batch_eligible=True)
    answer = np.empty((len(rows), rank), dtype=np.float64)
    # Keep only complete, finite products of the actual unscaled block.
    # A failed or skipped block disables reuse for the entire screen.
    crosses = [] if screen_products is not None else None
    adaptive = adaptive and admission <= 512 and gram.min() > 0
    # An acceleration attempt has a bounded budget even when callers grant
    # SciPy a much larger cap. Exhausted rows receive the original SciPy cap.
    cap = 3 * rank if maxiter is None else min(maxiter, 3 * rank)
    rounds = 2 if adaptive else cap
    for start in range(0, len(rows), batch_size):
        block = rows[start:start + batch_size]
        if block.min() < 0:
            crosses = None
            answer[start:start + len(block)] = _checked_scipy_rows(
                design, block, maxiter, batch_size, batch_eligible=True)
            continue
        try:
            targets = block.T
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                candidate, converged, cross = _batched_block(
                    design, targets, gram, rounds, matmul=matmul)
            discard = adaptive and not converged.any()
            if not discard:
                qualified = converged & _qualified_rows(
                    design, targets, candidate, matmul=matmul, cross_scale=cross)
                additional = preserve = None
                if rank > 1:
                    stable, independent = _stable_batch_rows(
                        gram, cross, candidate, admission, design.shape[0])
                    if stable is not True:
                        additional = qualified & ~stable
                        if independent is not None:
                            preserve = independent & additional
                        qualified &= stable
        except (np.linalg.LinAlgError, FloatingPointError):
            crosses = None
            answer[start:start + len(block)] = _checked_scipy_rows(
                design, block, maxiter, batch_size, batch_eligible=True)
            continue
        if crosses is not None:
            crosses.append(cross.T)
        if discard:
            # The accelerated step produced no usable rows. The required
            # checked solve is outside the optional step's exception scope.
            answer[start:start + len(block)] = _checked_scipy_rows(
                design, block, maxiter, batch_size, batch_eligible=True)
            continue
        answer[start:start + len(block)] = candidate.T
        if not qualified.all():
            # Advanced indexing writes into the owned output, never input.
            failing = start + np.flatnonzero(~qualified)
            answer[failing] = _checked_scipy_rows(
                design, block[~qualified], maxiter, batch_size, batch_eligible=True)
            if preserve is not None and preserve.any():
                # Keep already qualified independent coefficients only on
                # extra retries. Original convergence/KKT failures retry all.
                np.copyto(answer[start:start + len(block)], candidate.T, where=preserve.T)
            if additional is not None and additional.any():
                # A stability retry must not replace an originally qualified
                # row by one that fails the original-space batch check.
                fixed = answer[start:start + len(block)]
                checked = _qualified_rows(design, block[additional].T, fixed[additional].T,
                                           matmul=matmul)
                restore = np.flatnonzero(additional)[~checked]
                fixed[restore] = candidate.T[restore]
    if crosses:
        screen_products.extend((gram, crosses[0] if len(crosses) == 1 else np.concatenate(crosses)))
    return answer


def _project_qr(design, rows, maxiter, batch_size, *, matmul=np.matmul,
                _qr_prepared=None, _qr_capture=None, _qr_owned=False, pair_reference=None):
    """Try orthogonal reduction; retain the current solver as block fallback.

    For A = QR, ||Az-b||^2 = ||Rz-Q.T b||^2 + ||(I-Q Q.T)b||^2.
    Variables and their nonnegativity constraint are unchanged. R and Q.T b
    can be signed, so the reduced problem uses public SciPy, never BPP.
    Prepared factors require fresh basis and context checks before reuse.
    """
    rank = design.shape[1]
    if (len(rows) < _AUTO_MIN_ROWS or design.shape[0] < 2 * rank
            or (maxiter is not None and maxiter < 3 * rank)
            or np.any(design < 0)):
        return _project_unscaled(design, rows, "auto", maxiter, batch_size, matmul=matmul)
    cached = context = None
    if _qr_prepared is not None or _qr_capture is not None:
        design, cached, context = _qr_lookup(
            design, _qr_prepared, _qr_capture, _qr_owned)
    failures = (np.linalg.LinAlgError, FloatingPointError, RuntimeError)
    if cached is None:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                q, r = linalg.qr(design, mode="economic", pivoting=False,
                                 overwrite_a=False, check_finite=False)
                r = np.ascontiguousarray(r)
                if not np.isfinite(q).all() or not np.isfinite(r).all():
                    raise FloatingPointError("NNLS QR factors are nonfinite.")
                condition = float(np.linalg.cond(r))
        except failures:
            return _project_unscaled(design, rows, "auto", maxiter, batch_size, matmul=matmul)
        if not np.isfinite(condition) or condition > _QR_CONDITION_LIMIT:
            return _project_unscaled(design, rows, "auto", maxiter, batch_size, matmul=matmul)
    else:
        q, r = cached
        try:
            condition = float(np.linalg.cond(r))
        except np.linalg.LinAlgError:
            condition = None
    if type(_qr_capture) is _QRFitCapture:
        if cached is not None and type(_qr_prepared) is _QRPrepared:
            _qr_capture.entry = _qr_prepared
        else:
            _qr_capture_positive(_qr_capture, design, q, r, context)

    answer = np.empty((len(rows), rank), dtype=np.float64)
    exact_count = 0
    for start in range(0, len(rows), batch_size):
        block = rows[start:start + batch_size]
        if np.any(block < 0):
            answer[start:start + len(block)] = _project_unscaled(
                design, block, "auto", maxiter, batch_size, matmul=matmul)
            continue
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                reduced_rows = matmul(block, q)
                if not np.isfinite(reduced_rows).all():
                    raise FloatingPointError("NNLS reduced targets are nonfinite.")
            candidate = _scipy_rows(r, reduced_rows, maxiter)
            qualified = _qualified_rows(design, block.T, candidate.T, matmul=matmul)
        except failures:
            answer[start:start + len(block)] = _project_unscaled(
                design, block, "auto", maxiter, batch_size, matmul=matmul)
            continue
        if not qualified.all():
            # Retry the whole rejected block, including a possible short tail.
            # Fallback errors propagate with the caller's original cap.
            answer[start:start + len(block)] = _project_unscaled(
                design, block, "auto", maxiter, batch_size, matmul=matmul)
            continue
        exact = refine_coefficients(design, block, candidate, maxiter, condition=condition)
        answer[start:start + len(block)] = candidate if exact is None else exact
        if exact is not None:
            exact_count += len(block)
    if pair_reference is not None and exact_count == len(rows):
        pair_reference.append(answer)
    return answer
