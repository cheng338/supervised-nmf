"""Feature-anchor SPA comparison for Chang Cheng's supervised NMF package."""

from numbers import Integral, Real

import numpy as np
from scipy.linalg.blas import dgemv, dger
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._aocl import _uses_native_product, nnls_matmul
from ._calibration_pipeline_coverage import (
    declared_training_transform, observe_subclass_training_transform, record_training_transform,
)
from ._concurrency import _guard_warning_state, warning_state_guard
from ._feature_names import _check_input_features, _input_feature_names
from ._set_output import _OutputOwnership
from .screening import _clear_fitted_attributes, _nonnegative_array
from ._nnls import _weak_mixture, project_nnls
from ._projection import (
    _current_projection_counts, _projection_operation, _with_projection_counts,
    project_rows, validate_projection_parameters,
)
from ._residual import reconstruction_error


def _column_norms(residual, anchors):
    norms = np.sqrt(np.einsum("ij,ij->j", residual, residual))
    if anchors:
        norms[anchors] = -1
    index = int(norms.argmax())
    best = norms[index]
    column = residual[:, index]
    # Cover rounding in both reductions and the roots. Tiny
    # results and competing norms keep the full reduction.
    if (not best > 2.**-450
            or np.count_nonzero(norms >= best * (1 - 64 * np.finfo(float).eps * len(residual))) != 1
            or np.sqrt(np.add.accumulate(column * column)[-1]) != best):
        norms = np.linalg.norm(residual, axis=0)
        norms[anchors] = -1
        index = int(norms.argmax())
        return norms, index, True
    return norms, index, False


def _sensitive_pair(coordinates, observations=None, *, allowance=0.):
    """Return True for close distinct coordinates, None for unresolved ties."""
    peak = float(coordinates.max())
    threshold = max(2.**-26 * peak, allowance)
    if np.ptp(coordinates[:, 0]) <= threshold or np.ptp(coordinates[:, 1]) <= threshold:
        return True
    if observations is None and peak == 1. and np.array_equal(coordinates, coordinates.astype(bool)):
        # Distinct binary anchor pairs differ by one in at least one coordinate.
        return False
    tied = False
    # Thin vertical strips, each twice the search radius. Two staggered
    # grids put any close pair in a common strip on at least one pass.
    # Within a strip only successive distinct heights need comparison.
    with np.errstate(under="ignore"):
        x, y = coordinates.T
        _, exponent = np.frexp(peak)
        if allowance > np.ldexp(1., int(exponent) - 27):
            exponent = int(np.frexp(allowance)[1]) + 27
        radius = float(np.ldexp(1., int(exponent) - 27))
        # No common two-cell strip can span a gap wider than two cells.
        if len(x) >= 128:
            ordered = np.sort(x)
            if (ordered[1:] - ordered[:-1]).min() > 2 * radius:
                return False
        cells = np.ldexp(x, 27 - int(exponent)).astype(np.int64)
        retained = None
        # A shared strip requires a gap of at most one cell. In sorted
        # order each possible endpoint has such an immediate neighbor.
        if len(cells) >= 32:
            indices = cells.argsort()
            adjacent = np.diff(cells[indices]) <= 1
            if not adjacent.any():
                return False
            if np.count_nonzero(adjacent) < len(cells) // 4:
                keep = np.empty(len(cells), dtype=bool)
                keep[:-1] = adjacent
                keep[-1] = False
                keep[1:] |= adjacent
                indices = indices[keep]
                retained = indices
                cells, x, y = cells[indices], x[indices], y[indices]
            del indices, adjacent
        by_height = y.argsort(kind="stable") if len(cells) >= 512 else None
        for offset in (0, 1):
            strips = (cells + offset) // 2
            if by_height is None:
                order = np.lexsort((y, strips))
            else:
                order = by_height[strips[by_height].argsort(kind="stable")]
            i, j = order[:-1], order[1:]
            close = (strips[i] == strips[j]) & (y[j] - y[i] <= radius)
            if np.any(close & ((x[i] != x[j]) | (y[i] != y[j]))):
                return True
            # Remaining neighbors coincide in both anchor coordinates.
            # Equal keys are in one strip on the first pass. An intervening
            # different key at the same height already triggers the test above.
            if offset == 0 and observations is not None and close.any():
                left, right = i[close], j[close]
                if retained is not None:
                    left, right = retained[left], retained[right]
                size = max(1, 262144 // observations.shape[1])
                for start in range(0, len(left), size):
                    block = slice(start, start + size)
                    if not np.array_equal(observations[left[block]], observations[right[block]]):
                        tied = True
                        break
    return None if tied else False


def _sensitive_projections(components, X):
    """Screen projected neighbors, including distinct observations on a face."""
    # In units of unit-length design columns, the two positive coefficients
    # solve a 2x2 correlation system. When the opposite coefficient is zero
    # the one-column solution is the upper bound. These estimates select
    # refinement only. They never replace fitted or projected coordinates.
    peak = components.max(axis=1)
    if not peak.all():
        return True
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        directions = components / peak[:, None]
        lengths = np.sqrt(np.einsum("ij,ij->i", directions, directions))
        unit = directions / lengths[:, None]
        rho = np.einsum("i,i->", unit[0], unit[1])
        determinant = 1. - rho*rho
        relative = lengths * (peak / peak.max())
        if determinant <= 2.**-12 or relative.min() <= 2.**-26 * relative.max():
            return True
        cross = np.einsum("ij,kj->ik", X, unit)
        estimate = (cross - rho * cross[:, ::-1]) / determinant
        np.clip(estimate, 0., cross, out=estimate)
        estimate *= relative.min() / relative
        # Errors in the two dot products and correlation can dominate a
        # cancelled numerator. Allow for both observations before reducing
        # to common units. This widens the search, never the returned values.
        allowance = (32 * np.finfo(float).eps * (X.shape[1] + 8) / determinant) * cross.max()
    if not np.isfinite(estimate).all() or not np.isfinite(allowance):
        return True
    return _sensitive_pair(estimate, X, allowance=allowance) is not False


def _separated(cross, X, directions, matmul, tol, compressed):
    """Certify that the original projection screen has no surviving pair."""
    n, rank = cross.shape
    # Value sorting avoids a permutation, a full row-maximum pass and
    # a scatter when the upper bound leaves few possible endpoints.
    values = np.sort(cross.T, axis=1)
    gaps = values[:, 1:] - values[:, :-1]
    peak = values[:, -1].max()
    if not 2.**-256 <= peak <= 2.**256:
        return False
    # At this scale the error of either nonnegative dot product is
    # smaller than d*peak/4, including gradual underflow. Enlarge
    # each endpoint by that error before ruling out any neighbors.
    d = 16 * np.finfo(float).eps * (X.shape[1] + rank)
    bound = (tol + d) * peak
    minimum = gaps.min()
    if minimum > bound:
        return True
    if compressed:
        # Repeated inputs can have slightly different BLAS results.
        # The original screen coalesces them after the first pass.
        return False
    if minimum > d * peak:
        # Strictly positive gaps prove every coordinate has unique values.
        # A match therefore recovers exactly one row in the original order.
        possible = gaps <= bound
        cols, index = np.nonzero(possible)
        if len(cols) * n <= 65536:
            columns = cross.T[cols]
            left = (columns == values[cols, index, None]).argmax(axis=1)
            right = (columns == values[cols, index + 1, None]).argmax(axis=1)
        else:
            order = np.argsort(cross.T)
            left, right = order[cols, index], order[cols, index + 1]
        keep = np.zeros_like(cross, dtype=bool)
        keep[left, cols] = True
        keep[right, cols] = True
        ids = np.unique(np.concatenate((left, right)))
        rows = cross[ids]
        gram = matmul(directions, directions.T)
        allowed = matmul(np.where(keep[ids], rows, 0.), gram)
        # Include every possible neighbor. Bound perturbations of
        # both products, including summation over the rank.
        valid = (allowed + 8 * (rank + 1) * bound >= rows).all(axis=1)
        return np.count_nonzero(valid) < 2
    return False


def _close_observations(components, X, matmul=None):
    """Screen for indistinguishable projections, including on proper faces."""
    # In unit-column coordinates, c = H b, G = H H.T and z is the
    # projection. Then 0 <= z <= c and G z >= c, with equality on the
    # positive support. Distinct nearby solutions must have close c_j
    # wherever both weights are positive. Inactive entries can differ
    # arbitrarily, so comparing complete cross vectors is insufficient.
    with np.errstate(all="ignore"):
        peak = components.max(axis=1)
        if not peak.all():
            return True
        directions = components / peak[:, None]
        directions /= np.sqrt(np.einsum("ij,ij->i", directions, directions))[:, None]
        if matmul is None:
            matmul = nnls_matmul()
        n, rank = X.shape[0], len(directions)
        if n < 2:
            return False
        tol = 2.**-26 + 16 * np.finfo(float).eps * (X.shape[1] + rank)
        ordinary = (_uses_native_product(matmul, np) and rank <= 128 and X.shape[1] <= 2**25)
        # Repeated observations can be represented once in the preliminary
        # separation test. Verify all input entries, including repeated keys.
        data = X
        if (ordinary and n >= 128 and X.size <= 262144
                and 1 < np.count_nonzero(X[:, 0] == X[0, 0]) <= n // 4):
            _, first, inverse = np.unique(X[:, 0], return_index=True, return_inverse=True)
            if 1 < len(first) <= n // 2:
                distinct = X[first]
                if np.array_equal(distinct[inverse], X):
                    data = distinct
        reorder = (ordinary and (data.flags.f_contiguous or rank >= 8)
                   and matmul is np.matmul and X.size >= 8192)
        cross = matmul(data, directions.T.copy() if reorder else directions.T)
        if (ordinary and np.isfinite(cross).all()
                and _separated(cross, X, directions, matmul, tol, data is not X)):
            return False
        if reorder or data is not X:
            cross = matmul(X, directions.T)
        if not np.isfinite(cross).all():
            return True
        # Duplicate observations alone do not call for exact arithmetic.
        keys = np.ascontiguousarray(cross).view(np.dtype((np.void, rank * 8))).ravel()
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        duplicates = np.flatnonzero(first[inverse] != np.arange(n))
        width = max(1, 262144 // X.shape[1])
        for start in range(0, len(duplicates), width):
            i = duplicates[start:start + width]
            changed = X[i] != X[first[inverse[i]]]
            if np.any(changed & components.any(axis=0)):
                return True
        if len(first) < n:
            cross = cross[first]
        else:
            first = np.arange(n)
        if len(cross) < 2:
            return False
        tol = 2.**-26 + 16 * np.finfo(float).eps * (X.shape[1] + rank)
        gram = None
        # A possible neighbor has to pass the same test itself. Remove
        # isolated candidates and repeat on the reduced set. Stopping
        # early can only request extra exact checks.
        for iteration in range(3):
            maximum = cross.max(axis=1)
            margin = tol * maximum
            order = np.argsort(cross, axis=0)
            values = np.take_along_axis(cross, order, axis=0)
            near = np.diff(values, axis=0) <= np.maximum(margin[order[:-1]], margin[order[1:]])
            keep = np.zeros_like(cross, dtype=bool)
            active = np.zeros_like(keep)
            active[:-1] = near
            active[1:] |= near
            np.put_along_axis(keep, order, active, axis=0)
            # Any unmatched coordinate in a close pair must be tiny at
            # one or both endpoints. Test whether the remaining upper bounds
            # could satisfy G z >= c, allowing for these small coefficients.
            ok = (maximum > 0) & np.any(keep & (cross > margin[:, None]), axis=1)
            if np.count_nonzero(ok) < 2:
                return False
            if gram is None:
                gram = matmul(directions, directions.T)
            allowed = matmul(np.where(keep[ok], cross[ok], 0.), gram)
            valid = (allowed + (rank + 1) * margin[ok, None] >= cross[ok]).all(axis=1)
            count = np.count_nonzero(valid)
            if count < 2:
                return False
            previous_count = len(cross)
            cross = cross[ok][valid]
            if iteration == 0:
                # A BLAS kernel can accumulate identical rows differently
                # at a panel boundary. Remove duplicate inputs among the
                # survivors before testing whether they have neighbors.
                ids = first[ok][valid]
                points = np.ascontiguousarray(X[ids])
                points[:, ~components.any(axis=0)] = 0.
                points[points == 0] = 0.
                keys = points.view(np.dtype((np.void, points.shape[1] * 8))).ravel()
                _, distinct = np.unique(keys, return_index=True)
                if len(distinct) < 2:
                    return False
                cross = cross[distinct]
                del points, keys
            if len(cross) == previous_count:
                return True
        return True


def _amplifies_residual(components, coordinates, anchor_condition, basis_condition):
    """Estimate amplification of a small basis error by a query residual."""
    # With D = diag(||A_j||), unit anchor directions give the basis D H.
    # On a fixed active face a perturbation E contributes E.T @ residual
    # to the normal equations. The inverse Gram can amplify the error by
    # cond(D H)**2. Estimating H can already cost cond(A). A product of
    # 2**26 can lose roughly half of float64 precision. This is a screen,
    # not a bound on the prediction error or a test of the decision margin.
    factor = np.sqrt(anchor_condition)
    # cond(D) <= cond(A). Reuse the condition estimate needed for admission
    # to rule out amplification on ordinary fits without a second SVD.
    if factor * anchor_condition * basis_condition < 2.**13:
        return False
    # Independent nonnegative columns use scalar dot ratios at both
    # stages. Unequal units alone cannot create cancellation between them.
    if ((np.count_nonzero(components, axis=0) <= 1).all()
            and (np.count_nonzero(coordinates, axis=1) <= 1).all()):
        return False
    with np.errstate(all="ignore"):
        unit = coordinates / coordinates.max()
        lengths = np.sqrt(np.einsum("ij,ij->j", unit, unit))
        normalized = (components / components.max()) * lengths[:, None]
        condition = float(np.linalg.cond(normalized))
    return not np.isfinite(condition) or factor * condition >= 2.**13


def _fit_basis(coordinates, X, maxiter, *, sensitive=False, screen=None, condition=None):
    """Fit the fixed-anchor NNLS basis independently of projection settings."""
    rows = project_nnls(coordinates, X.T, solver="auto", maxiter=maxiter,
                        batch_size=256, _basis_fit=True, _sensitive_pair=bool(sensitive),
                        _basis_screen=screen, _basis_condition=condition)
    return np.ascontiguousarray(rows.T)


class FeatureSPA(ClassNamePrefixFeaturesOutMixin, TransformerMixin, _OutputOwnership, BaseEstimator):
    """Successive Projection Algorithm with feature columns as anchors.

    Rows are observations and columns are features. With ``normalize=True``,
    training columns are L1-normalized *only during anchor selection*. For an
    exact feature-separable nonnegative matrix this makes each normalized
    column a convex combination of normalized anchor columns. Zero columns
    remain zero. There is no per-observation normalization or learned rescaling
    of incoming observations. With normalize=False the unnormalized SPA model
    needs the usual bound on the sums of mixing coefficients.

    ``n_components=2`` selects the number of anchors. Larger ranks can retain
    more structure but require more anchor-selection and NNLS work; the data
    must supply enough independent anchors. Choose ``normalize=False`` when
    selection by original feature magnitudes is intended: large-scale columns
    can then dominate. Neither setting rescales the saved anchor coordinates
    or incoming observations. The unnormalized recovery assumptions still apply.

    ``condition_limit=1e12`` rejects poorly conditioned selected anchors
    (both selection-scale and original-scale) and the fitted basis. A smaller
    finite limit greater than one imposes a stricter admission policy; raising
    it admits more ill-conditioned models without improving their accuracy.
    This is separate from the stricter batched and QR acceleration guards.

    ``nnls_max_iter=None`` uses the reference solver's default, currently three
    times the rank. A positive integer sets the cap for basis fitting and
    projection. Increase it when a solve exhausts its iteration allowance;
    larger caps allow more work, not a different objective or an accuracy target.
    A bounded batched attempt may precede SciPy fallback with the original cap,
    so this is not a shared total-work budget. Changing ``nnls_max_iter`` or
    projection execution controls affects subsequent transforms without refit.
    Changes to rank, normalization or condition admission require a new fit;
    they do not modify or requalify the existing basis.

    The selected original-scale columns form the anchor matrix A. We solve
    NNLS for every column to learn H such that X approximately equals A H.
    ``transform`` solves NNLS against this fixed H, without selecting anchors
    or refitting on new observations. ``fit_transform`` fits this basis and
    applies the same NNLS transformation to the training observations.

    A generic sklearn Pipeline therefore uses one fixed-basis coordinate map
    for training and prediction. ``fit_coordinates_`` retains the original
    anchor matrix A, which can differ from projected training coordinates on
    noisy data. ``reconstruction_err_`` measures the anchor-factorization
    residual ||X - A H||, not the residual after training projection. Refit all
    learned steps inside each training fold when performing cross-validation.

    This is a separate estimator from coordinate-descent NMF. Its recovery
    theory requires feature separability, a full-rank anchor matrix and noise
    conditions; success on a classification example does not establish them.
    References: Gillis and Vavasis (2014), doi:10.1109/TPAMI.2013.226.
    SPA/NNLS computations use float64, including when inputs are float32.

    Basis fitting uses guarded batched NNLS for suitable designs and at least
    32 feature columns, with public SciPy fallback. Its normal-equation path
    requires condition number at most 1e4 and qualified nonnegative solutions.
    A scaling-range rejection before solving retries the original public
    column-wise solve. SPA checks feasibility and optimality. With nearly
    dependent columns, a small residual can hide large coefficient errors.
    Batch solutions with uncertain small or zero coefficients are retried
    with the checked SciPy solver, including during fixed-basis projection.
    Risky designs receive bounded exact refinement during basis fitting
    and projection. With two or more anchors, close training projections
    or weak mixing weights can trigger checks on every query even when
    the anchors are well separated. Other fits can still receive checks
    on individual queries with uncertain coefficients. SPA also checks
    exact copies of selected anchors for unit weights. When a common
    binary scale cannot represent a query safely, reversible changes
    of variable units can permit a checked exact solve.
    This can increase fit and prediction time. Refit older models to apply
    the screen. Unresolved required checks raise FloatingPointError. Outside
    exact refinement a failed check allows one bounded least-squares
    (BVLS) retry with the same iteration allowance after initialization.
    SciPy NNLS errors propagate.
    Basis fitting stays in the calling process, independently of projection
    controls. Batched pivot rounds and SciPy iterations are different units;
    fallback receives the original ``nnls_max_iter`` after the bounded attempt.

    ``projection_solver='auto'`` uses guarded batched NNLS for suitable query
    batches and public SciPy NNLS otherwise. ``'scipy'`` selects the checked
    row-wise solver. ``'batched'`` attempts batching even for small inputs,
    with the same numerical guards and fallback. Optional ``'qr'`` shares an
    economic QR reduction across at least 32 right-hand sides when the design
    height is at least twice the rank and condition(R) <= 1e6. It solves the
    signed reduced problems with public SciPy NNLS, then qualifies coefficients
    against the original nonnegative design and targets. Orthogonal reduction
    preserves the fixed-basis NNLS minimizer in exact arithmetic; floating-point
    coefficients and execution time can differ. The current reversible scaling
    checks apply, and failed or ineligible QR attempts use the current solver
    with its public SciPy fallback. Small explicit caps keep the direct SciPy
    route; fallback receives the original cap and propagates reference errors.
    Q/R are local to a call, not cached in the estimator. These settings affect
    projection only; the default and basis-fitting policy are unchanged.
    ``projection_batch_size`` bounds rows per numerical block. Optional
    ``projection_workers>1`` uses reusable process workers for at least 512
    rows and two blocks; smaller queries run in the caller. Each projection
    worker uses ``projection_native_threads`` numerical threads. These controls
    are separate from outer cross-validation workers and classifier threads.
    QR admission applies per worker call and scaling group, so chunks with
    fewer than 32 rows can use the current solver despite a large total query.
    """

    def __init_subclass__(cls, **kwargs):
        original = declared_training_transform(cls)
        super().__init_subclass__(**kwargs)
        observe_subclass_training_transform(cls, FeatureSPA, original, spa_transformer=True)

    def __init__(self, n_components=2, *, normalize=True, condition_limit=1e12, nnls_max_iter=None,
                 projection_solver="auto", projection_workers=1,
                 projection_batch_size=256, projection_native_threads=1):
        self.n_components = n_components
        self.normalize = normalize
        self.condition_limit = condition_limit
        self.nnls_max_iter = nnls_max_iter
        self.projection_solver = projection_solver
        self.projection_workers = projection_workers
        self.projection_batch_size = projection_batch_size
        self.projection_native_threads = projection_native_threads

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.positive_only = True
        return tags

    def _projection_options(self):
        options = dict(solver=self.projection_solver,
                       workers=self.projection_workers,
                       batch_size=self.projection_batch_size,
                       native_threads=self.projection_native_threads)
        counts = _current_projection_counts(self)
        validate_projection_parameters(*options.values(), _counts=counts)
        if counts:
            options["_counts"] = counts
        return options

    @_projection_operation
    def fit(self, X, y=None):
        # Norms of finite unnormalized columns can overflow and warn during selection.
        with warning_state_guard():
            return self._fit_anchors(X)

    def _fit_anchors(self, X):
        _clear_fitted_attributes(self)
        self._projection_options()
        feature_names = _input_feature_names(X)
        # A plain, bounded float64 matrix already meets every array
        # requirement. Keep the full validator for conversion and errors.
        if not (type(X) is np.ndarray and X.dtype is np.dtype(np.float64)
                and X.ndim == 2 and X.size and X.min() >= 0 and X.max() <= 2.**450):
            X = _nonnegative_array(X).astype(np.float64, copy=False)
        if isinstance(self.n_components, bool) or not isinstance(self.n_components, Integral) or not 1 <= self.n_components <= min(X.shape):
            raise ValueError("n_components must be an integer between 1 and min(n_samples, n_features).")
        if not isinstance(self.normalize, (bool, np.bool_)):
            raise ValueError("normalize must be boolean.")
        if not isinstance(self.condition_limit, Real) or not np.isfinite(self.condition_limit) or self.condition_limit <= 1:
            raise ValueError("condition_limit must be finite and greater than 1.")
        if self.nnls_max_iter is not None and (isinstance(self.nnls_max_iter, bool) or not isinstance(self.nnls_max_iter, Integral) or self.nnls_max_iter < 1):
            raise ValueError("nnls_max_iter must be a positive integer or None.")
        with np.errstate(over="ignore"):
            scales = X.sum(axis=0) if self.normalize else np.ones(X.shape[1])
        if not np.isfinite(scales).all():
            raise ValueError("Training column sums overflowed; rescale X before fitting SPA.")
        # An underflow handler or a custom rank can edit X during selection.
        # Keep normalized columns when revisiting all of them, or when
        # retaining at most 32 KiB avoids another indexed division.
        ordinary_selection = (type(self) is FeatureSPA and type(self.n_components) is int
                              and np.geterr()["under"] == "ignore")
        if not ordinary_selection or (
            self.normalize and (X.size <= 4096 or self.n_components == X.shape[1])
        ):
            if ordinary_selection and scales.all():
                selection = np.divide(X, scales)
            else:
                selection = np.divide(X, scales, out=np.zeros_like(X), where=scales > 0)
            residual = selection.copy()
        elif self.normalize:
            selection = None
            if scales.all():
                residual = np.divide(X, scales, order="C")
            else:
                residual = np.zeros_like(X, order="C")
                np.divide(X, scales, out=residual, where=scales > 0)
        else:
            selection = X
            residual = X.copy(order="C")
        # Avoid a full matrix temporary when the leading norm is separated.
        omit_last = (ordinary_selection and self.normalize and residual.size >= 8192
                     and residual.shape[1] >= 2)
        # Below 512 KiB the full column reduction usually costs less
        # than a separate check of the winning column.
        fast_norm = omit_last and residual.size >= 65536
        if fast_norm:
            norms, index, ambiguous = _column_norms(residual, [])
            initial_norm = norms[index]
        else:
            norms = np.linalg.norm(residual, axis=0)
            initial_norm = norms.max()
        if not np.isfinite(initial_norm) or initial_norm == 0:
            del norms
            raise ValueError("SPA requires nonzero data with finite column norms.")
        if not ordinary_selection:
            del norms
        tolerance = np.finfo(np.float64).eps * max(X.shape) * initial_norm
        anchors = []
        directions = []
        projection = None
        for pivot in range(self.n_components):
            if fast_norm:
                if pivot:
                    norms, index, replay = _column_norms(residual, anchors)
                    # Repeated ties are common with copied features. Stop
                    # doing two reductions after consecutive full replays.
                    if ambiguous and replay:
                        fast_norm = False
                    ambiguous = replay
            else:
                if pivot or not ordinary_selection:
                    norms = np.linalg.norm(residual, axis=0)
                norms[anchors] = -1
                index = int(np.argmax(norms))
            if norms[index] <= tolerance:
                raise ValueError("SPA anchor matrix is numerically rank deficient at the requested n_components.")
            direction = residual[:, index] / norms[index]
            # Reorthogonalization keeps finite-precision projection from
            # reselecting an already removed direction in ill-conditioned data.
            for old_direction in directions:
                direction -= old_direction * np.dot(old_direction, direction)
            norm = np.linalg.norm(direction)
            if norm <= np.finfo(float).eps:
                raise ValueError("SPA could not obtain an independent anchor direction.")
            direction /= norm
            anchors.append(index)
            directions.append(direction)
            # residual is an owned C-order workspace. Its transpose is an
            # F-order view, allowing BLAS to update it in place without the
            # full-size outer-product temporary. Keep the original residual
            # layout for column norms and the same reorthogonalized SPA step.
            if omit_last and pivot + 1 == self.n_components:
                break
            projection = dgemv(1.0, residual.T, direction)
            if ordinary_selection and pivot + 1 == self.n_components:
                break
            residual = dger(-1.0, projection, direction,
                            a=residual.T, overwrite_a=1).T
        anchors = np.asarray(anchors, dtype=int)
        del residual, directions
        if anchors.size:
            del direction, projection, norms
        if len(anchors) > 1:
            del old_direction
        if selection is None:
            selected = X[:, anchors] / scales[anchors]
        else:
            selected = selection[:, anchors]
        anchor_condition = float(np.linalg.cond(selected))
        del selected
        original_anchor_condition = (anchor_condition if selection is X
                                     else float(np.linalg.cond(X[:, anchors])))
        del selection
        if max(anchor_condition, original_anchor_condition) > self.condition_limit:
            raise ValueError("SPA anchors exceed condition_limit; reduce rank or examine feature scaling.")
        coordinates = X[:, anchors].copy()
        # Separated anchors can still project onto indistinguishable points.
        sensitive = coordinates.shape[1] == 2 and _sensitive_pair(coordinates)
        screened = None
        screened_condition = None

        def screen(basis, data, products=None):
            nonlocal screened, screened_condition, sensitive
            # The proposed identities are staged in a private array.
            screened = np.ascontiguousarray(basis)
            if len(basis) == 2:
                sensitive = _sensitive_projections(screened, data)
            else:
                matmul = nnls_matmul()
                sensitive = (_close_observations(screened, data, matmul)
                             or _weak_mixture(coordinates, data.T, screened.T, anchors, products, matmul))
            if not sensitive:
                try:
                    screened_condition = float(np.linalg.cond(screened))
                    sensitive = _amplifies_residual(
                        screened, coordinates, original_anchor_condition, screened_condition)
                except np.linalg.LinAlgError:
                    sensitive = True
            return sensitive

        # Only reuse the condition of these same unscaled columns when
        # custom comparisons and iteration settings cannot mutate them.
        reuse = (ordinary_selection and type(self.condition_limit) in (int, float)
                 and self.nnls_max_iter is None)
        components = _fit_basis(coordinates, X, self.nnls_max_iter, sensitive=sensitive,
                                screen=screen, condition=original_anchor_condition if reuse else None)
        # Reuse a negative decision only for the same basis. A veto may
        # leave the original coefficients in place of proposed identities.
        if coordinates.shape[1] >= 2 and not sensitive and (
                screened is None or not np.array_equal(screened, components)):
            sensitive = screen(components, X)
        basis_condition = (float(np.linalg.cond(components)) if sensitive or screened_condition is None
                           else screened_condition)
        if not np.isfinite(basis_condition) or basis_condition > self.condition_limit:
            raise ValueError("Fitted SPA basis is rank deficient or exceeds condition_limit.")
        try:
            if feature_names is not None:
                self.feature_names_in_ = feature_names
            self.n_features_in_ = X.shape[1]
            self.n_samples_seen_ = X.shape[0]
            self.n_components_ = int(self.n_components)
            self.anchor_indices_ = anchors
            self.column_scales_ = scales
            self.anchor_condition_ = anchor_condition
            self.original_anchor_condition_ = original_anchor_condition
            self.basis_condition_ = basis_condition
            self.components_ = components
            self.fit_coordinates_ = coordinates
            if coordinates.shape[1] == 2:
                self._sensitive_pair_ = sensitive
            elif sensitive:
                self._close_observations_ = True
            self.reconstruction_err_ = reconstruction_error(X, coordinates, components)
            self.n_iter_ = self.n_components_
        except Exception:
            _clear_fitted_attributes(self)
            raise
        return self

    @property
    def _n_features_out(self):
        return self.n_components_

    @_projection_operation
    def fit_transform(self, X, y=None, **fit_params):
        """Fit the basis, then project training observations by fixed-basis NNLS.

        This is the same operation as ``fit(X, y).transform(X)``. The anchor
        coordinates remain separately available as ``fit_coordinates_``.
        """
        if fit_params:
            raise TypeError(f"Unsupported fit parameters: {', '.join(fit_params)}")
        counts = {}
        fitted = _with_projection_counts(counts, self, _SPA_FIT, self.fit, X, y)
        return _with_projection_counts(counts, self, _SPA_TRANSFORM, fitted.transform, X)

    @_projection_operation
    def transform(self, X):
        """Project observations by NNLS against the fitted basis.

        Training inputs use this projection too; their returned coordinates
        can differ from ``fit_coordinates_``. Projection does not update the
        stored anchor coordinates or their ``reconstruction_err_`` diagnostic.
        """
        check_is_fitted(self, "components_")
        _check_input_features(self, X, reset=False)
        X = _nonnegative_array(X).astype(np.float64, copy=False)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(self).__name__} is expecting "
                f"{self.n_features_in_} features as input."
            )
        # scipy.optimize.nnls requests a C-order design matrix. Prepare the
        # shared fixed basis once, rather than copying its transpose per row.
        # Never overwrite the fitted basis. The guarded batched path falls
        # back to the public solver when numerical qualification fails.
        design = np.ascontiguousarray(self.components_.T)
        if (getattr(self, "_sensitive_pair_", False)
                or getattr(self, "_close_observations_", False)):
            return project_rows(design, X, maxiter=self.nnls_max_iter,
                                _sensitive_pair=True, **self._projection_options())
        if type(self) is FeatureSPA and type(self.projection_solver) is str and self.projection_solver == "qr" and type(self.components_) is np.ndarray:
            return project_rows(design, X, maxiter=self.nnls_max_iter,
                _qr_owner=self.components_, _qr_owned=design.flags.owndata,
                **self._projection_options())
        return project_rows(design, X, maxiter=self.nnls_max_iter,
                            **self._projection_options())

    @_guard_warning_state
    def inverse_transform(self, W):
        check_is_fitted(self, "components_")
        W = _nonnegative_array(W)
        if W.shape[1] != self.n_components_:
            raise ValueError(f"W must have {self.n_components_} columns.")
        return W @ self.components_


# Cover sklearn's container conversion as well as the method it wraps.
FeatureSPA.transform = _guard_warning_state(FeatureSPA.transform)
FeatureSPA.fit_transform = _guard_warning_state(
    record_training_transform(FeatureSPA, FeatureSPA.fit_transform, spa_transformer=True))
_SPA_FIT = FeatureSPA.fit
_SPA_TRANSFORM = FeatureSPA.transform
