"""Selective exact NNLS refinement for nearly dependent SPA columns.

A small scaled gradient need not imply small coefficient error. In the
least sensitive direction the change in A.T @ (A @ x - b) is sigma_min**2
times the change in x. Use the floating solve to suggest a face, then solve
and verify the problem on the stored binary inputs before rounding once.
"""

from fractions import Fraction
from operator import mul

import numpy as np


# Screening thresholds, not error bounds. At condition 1e5, amplification
# of a 1e-12 relative gradient allowance can already reach 1e-2. Check
# both column directions and the cost of converting back to input units.
_CONDITION_LIMIT = 1e5
_MAX_RANK = 64
_MAX_ENTRIES = 2**21
_MAX_PRODUCTS = 2**25
_TINY = np.finfo(float).tiny


def _integers(values):
    """Return integers and their common denominator, a power of two."""
    ratios = [float(v).as_integer_ratio() for v in values]
    scale = max(d for _, d in ratios)
    return [n * (scale // d) for n, d in ratios], scale


class _ReusableFactor(list):
    """Bareiss rows with room for a second-use adjugate in the face cache."""

    __slots__ = ("used", "adjugate", "verified")


def _factor(gram, face):
    """Fraction-free elimination on a principal Gram matrix.

    For an independent design every principal submatrix is positive
    definite. The successive pivots are its leading principal minors.
    Retain the lower triangle to apply the same operations to a new RHS.
    """
    a = [[gram[i][j] for j in face] for i in face]
    previous = 1
    for k, row in enumerate(a):
        pivot = row[k]
        if not pivot:
            return None
        # Each trailing Schur complement is symmetric. Keep both triangles
        # for later substitutions, leaving the earlier pivot columns intact.
        for i in range(k + 1, len(a)):
            other = a[i]
            for j in range(i, len(a)):
                a[j][i] = other[j] = (pivot * other[j] - other[k] * row[j]) // previous
        previous = pivot
    # Bound each additional matrix in the eight-face cache. By Hadamard,
    # each principal cofactor is at most the product of the positive integer
    # Gram diagonals. The positive definite adjugate's off-diagonal entries
    # are bounded in magnitude by its largest diagonal entry.
    if 2 <= len(face) <= 16 and sum(gram[i][i].bit_length() for i in face) <= 4096:
        a = _ReusableFactor(a)
        a.used = 0
        a.verified = None
        a.adjugate = None
    return a


def _adjugate(factor):
    """Recover the symmetric determinant-scaled inverse from Bareiss rows."""
    n = len(factor)
    determinant = factor[-1][-1]
    matrix = [[0] * n for _ in range(n)]
    for k in reversed(range(n)):
        # For RHS e_i with i >= k, elimination through the preceding
        # pivot leaves RHS[k] zero unless i == k, when it equals that
        # pivot. Reflect the off-diagonal answers before solving for i=k.
        row = factor[k]
        diagonal = (factor[k - 1][k - 1] if k else 1) * determinant
        for i in reversed(range(k, n)):
            rhs = diagonal if i == k else 0
            tail = sum(row[j] * matrix[i][j] for j in range(k + 1, n))
            matrix[k][i] = matrix[i][k] = (rhs - tail) // row[k]
    return matrix


def _restricted(factor, face, cross):
    """Minimize over the face with its positivity constraints relaxed."""
    n = len(face)
    answer = [0] * len(cross)
    if not n:
        return answer, 1
    rhs = [cross[i] for i in face]
    # The last Bareiss pivot is the positive determinant of this face.
    # By Cramer's rule it clears every denominator in either calculation.
    determinant = factor[-1][-1]
    if isinstance(factor, _ReusableFactor):
        factor.used += 1
        if factor.used > 1:
            if factor.adjugate is None:
                factor.adjugate = _adjugate(factor)
            for j, row in zip(face, factor.adjugate):
                answer[j] = sum(map(mul, row, rhs))
            return answer, determinant
    for k in range(n - 1):
        pivot, value = factor[k][k], rhs[k]
        previous = factor[k - 1][k - 1] if k else 1
        for j in range(k + 1, n):
            rhs[j] = (pivot * rhs[j] - factor[j][k] * value) // previous
    # The final division by the last pivot cancels the determinant.
    answer[face[-1]] = rhs[-1]
    for k in reversed(range(n - 1)):
        row = factor[k]
        tail = 0
        for j in range(k + 1, n):
            tail += row[j] * answer[face[j]]
        answer[face[k]] = (rhs[k] * determinant - tail) // row[k]
    return answer, determinant


def _refine(gram, cross, hint, factors, limit):
    """Move between feasible faces until the exact KKT conditions hold."""
    x = [0] * len(cross)
    face = tuple(i for i, v in enumerate(hint) if v > 0)
    for _ in range(limit + 1):
        if face not in factors:
            # For J = adj(G), D = det(G) and w = J c, omitting h gives
            # z = (J_hh w - J[:, h] w_h) / (D J_hh). The active gradients
            # vanish and the remaining gradient is -w_h / J_hh.
            if len(face) + 1 == len(cross):
                full = tuple(range(len(cross)))
                shared = factors.get(full)
                if isinstance(shared, _ReusableFactor) and shared.verified is not None:
                    inverse = shared.verified
                    h = next(i for i in full if i not in face)
                    w = [sum(map(mul, row, cross)) for row in inverse]
                    if w[h] <= 0:
                        diagonal = inverse[h][h]
                        trial = [diagonal * value - row[h] * w[h] for value, row in zip(w, inverse)]
                        if min(trial) >= 0:
                            return trial, diagonal * shared[-1][-1]
            factor = _factor(gram, face)
            if len(face) > 1 and len(factors) < 8:
                factors[face] = factor
        else:
            factor = factors[face]
        if len(face) == len(cross) and isinstance(factor, _ReusableFactor) and factor.used >= 2:
            determinant = factor[-1][-1]
            # Verify the full map once in exact integers. G J = D I proves
            # stationarity for every J c / D, including subsequent blocks.
            # Keep an immutable copy and still enforce feasibility per row.
            if factor.verified is None:
                inverse = tuple(tuple(row) for row in factor.adjugate)
                columns = tuple(zip(*inverse))
                for i, row in enumerate(gram):
                    for j, column in enumerate(columns):
                        if sum(map(mul, row, column)) != (determinant if i == j else 0):
                            raise FloatingPointError("NNLS exact stationarity check failed.")
                factor.verified = inverse
            trial = [sum(map(mul, row, cross)) for row in factor.verified]
            if min(trial) >= 0:
                return trial, determinant
        else:
            trial, determinant = _restricted(factor, face, cross)
        negative = [i for i in face if trial[i] < 0]
        if negative:
            # Stop at the first bound. On the initial face x is zero,
            # so discard the nonpositive guesses and keep the others.
            trial = [Fraction(v, determinant) for v in trial]
            step = min(x[i] / (x[i] - trial[i]) for i in negative)
            x = [a + step * (b - a) for a, b in zip(x, trial)]
            face = tuple(i for i in face if x[i] or trial[i] > 0)
            continue
        # The same positive scale preserves the signs and order of the
        # gradients. Only a move to another face needs rational arithmetic.
        gradient = [sum(map(mul, row, trial)) - c * determinant for row, c in zip(gram, cross)]
        if any(g and v for g, v in zip(gradient, trial)):
            raise FloatingPointError("NNLS exact stationarity check failed.")
        entering = min(range(len(x)), key=gradient.__getitem__)
        if gradient[entering] >= 0:
            return trial, determinant
        x = [Fraction(v, determinant) for v in trial]
        face = tuple(i for i, v in enumerate(x) if v or i == entering)
    raise FloatingPointError("NNLS coefficient refinement exhausted its iteration budget.")


def _rounded_ratio(numerator, denominator):
    """Round a positive ratio once, after restoring the original units."""
    try:
        value = numerator / denominator
    except OverflowError as exc:
        raise FloatingPointError("NNLS coefficient overflow in exact refinement.") from exc
    if value < _TINY:
        # Compare the relative rounding error to 2**-53 by cross multiplication.
        p, q = value.as_integer_ratio()
        if (abs(p * denominator - q * numerator) << 53) > q * numerator:
            raise FloatingPointError("NNLS coefficient underflow in exact refinement.")
    return value


def _solve_pair(gram, u, v, scales):
    """Choose the optimal face with integer comparisons, including ties."""
    a, h, d, det = gram
    first, second, target = scales
    if u <= 0 and v <= 0:
        return 0., 0.
    # On either axis the unused gradient must be nonnegative. These
    # inequalities also hold for signed designs and negative cross products.
    y = a * v - h * u
    if u > 0 and y <= 0:
        return _rounded_ratio(u * first, a * target), 0.
    x = d * u - h * v
    if v > 0 and x <= 0:
        return 0., _rounded_ratio(v * second, d * target)
    if x <= 0 or y <= 0:
        raise FloatingPointError("NNLS exact stationarity check failed.")
    denominator = det * target
    return _rounded_ratio(x * first, denominator), _rounded_ratio(y * second, denominator)


def _integer_pairs(design, rows, answer, *, cache=None):
    """Solve scalar targets, optionally sharing the design within a mixed block."""
    if cache:
        first, second, sx, sy, gram = cache
    else:
        (first, sx), (second, sy) = map(_integers, design.T)
        a = sum(map(mul, first, first))
        h = sum(map(mul, first, second))
        d = sum(map(mul, second, second))
        det = a * d - h * h
        if not det:
            return None
        gram = a, h, d, det
        if cache is not None:
            cache.extend((first, second, sx, sy, gram))
    for row, pair in zip(rows, answer):
        target, scale = _integers(row)
        u = sum(map(mul, first, target))
        v = sum(map(mul, second, target))
        pair[:] = _solve_pair(gram, u, v, (sx, sy, scale))
    return answer


def _pack_limbs(values, bits, *, top=None):
    """Represent each row in three integer limbs with a shared binary scale."""
    if top is None:
        if values.min() < 0:
            return None
        exponents = np.frexp(values)[1]
        positive = values > 0
        top = int(exponents.max(initial=-1074, where=positive))
        if top == -1074:
            top = 0
        # Keep all 53 significant bits, even for subnormal input.
        if np.any(positive & (exponents < top + 53 - 3 * bits)):
            return None
        del exponents, positive
    # Feature tiles supply global exponents checked by _packing_top.
    shift = 3 * bits - top
    scaled = np.ldexp(values, shift)
    base = float(1 << bits)
    limbs = np.empty((len(values), 3, values.shape[1]), dtype=np.int64)
    work = np.empty_like(scaled)
    # Each quotient is nonnegative and below base (at most 2**30).
    # Casting truncates to its floor. Scaling a limb by a power of two
    # and subtracting it leaves an exactly representable remainder.
    for index, unit in enumerate((base * base, base)):
        np.multiply(scaled, 1. / unit, out=limbs[:, index], casting="unsafe")
        np.multiply(limbs[:, index], unit, out=work)
        scaled -= work
    limbs[:, 2] = scaled
    return limbs.reshape(-1, values.shape[1]), shift


def _limb_product(high, middle, low, index, bits):
    """Reassemble a dot product from its nine partial products in Python ints."""
    a, b, c = index, index + 1, index + 2
    value = (high[a] << bits) + high[b] + middle[a]
    value = (value << bits) + high[c] + middle[b] + low[a]
    value = (value << bits) + middle[c] + low[b]
    return (value << bits) + low[c]


def _pack_design(design, bits):
    """Pack the design once and form its exact two-column Gram products."""
    columns = _pack_limbs(design.T, bits)
    if columns is None:
        return None
    x, column_shift = columns
    gram = _pair_gram((x @ x.T).tolist(), bits)
    if gram is None:
        return None
    return x, column_shift, gram


def _pair_gram(products, bits):
    """Reconstruct the full Gram matrix before testing independence."""
    a = _limb_product(*products[:3], 0, bits)
    h = _limb_product(*products[:3], 3, bits)
    d = _limb_product(*products[3:], 3, bits)
    det = a * d - h * h
    if not det:
        return None
    return a, h, d, det


def _binary_values(array):
    """Check exact zero-or-one input in bounded slices of the long axis."""
    if array.size <= 262144:
        return np.array_equal(array, array.astype(bool))
    for start in range(0, len(array), 131072):
        block = array[start:start + 131072]
        if not np.array_equal(block, block.astype(bool)):
            return False
    return True


def _binary_products(design, rows, bits, previous=None):
    """Sum selected design limbs, with one binary scale across tiles."""
    if len(design) <= 65536:
        # Tall designs leave room for fewer than 32 targets per block.
        # Reuse only the packed design, never sums or qualified answers.
        if previous and previous[0] == (bits, design.tobytes()):
            prepared = previous[1]
        else:
            prepared = _pack_design(design, bits)
        if prepared is None:
            return None
        x, shift, gram = prepared
        del prepared
        if len(rows) == 1 and x.dtype == np.int64:
            sums = rows.astype(np.int64) @ x.T
        else:
            x = x.astype(float, copy=False)
            sums = np.einsum("ij,kj->ik", rows, x).astype(np.int64)
        if previous is not None and (not previous or previous[1][0] is not x):
            previous[:] = (bits, design.tobytes()), (x, shift, gram)
        return gram, shift, sums.tolist()
    # Tall blocks have at most three targets. Convert only the current
    # tile to integers. Individual tiles need not have full rank.
    width = 65536
    top = _packing_top(design.T, bits, width, axis=None)
    if top is None:
        return None
    top = int(top)
    products = np.zeros((6, 6), dtype=np.int64)
    sums = np.zeros((len(rows), 6), dtype=np.int64)
    for start in range(0, len(design), width):
        part = slice(start, start + width)
        x, shift = _pack_limbs(design[part].T, bits, top=top)
        products += x @ x.T
        sums += rows[:, part].astype(np.int64) @ x.T
        del x
    gram = _pair_gram(products.tolist(), bits)
    if gram is None:
        return None
    return gram, shift, sums.tolist()


def _binary_pairs(design, rows, previous=None):
    """Solve a bounded block of exact zero-or-one targets without packing them."""
    if (rows.size < 512 or (rows.size > 262144 and len(rows) != 1)
            or design.dtype != np.float64 or rows.dtype != np.float64):
        return None
    if rows.size > 4096 and not _binary_values(rows[0, :64]):
        return None
    mask = None
    if len(rows) >= 32:
        # Bounded by the target block limit. Retain this mask until the
        # optional packed keys have been formed.
        mask = rows.astype(bool)
        if not np.array_equal(rows, mask):
            return None
    elif not _binary_values(rows.T):
        return None
    if _binary_values(design):
        # Counts are at most 2**20. All products and differences in these
        # numerators are exact integers. Only the divisions round. On an
        # axis the retained coordinate reaches its one-column upper bound.
        if len(rows) == 1 and len(design) > 32768:
            # A tall singleton cannot amortize copying the whole design.
            # Each diagonal entry counts the ones in its binary column.
            first, second = design.T
            diag = np.array([first.sum(), second.sum()])
            h = np.einsum("i,i->", first, second)
            cross = np.column_stack((np.einsum("ij,j->i", rows, first),
                                     np.einsum("ij,j->i", rows, second)))
        else:
            columns = np.ascontiguousarray(design.T)
            gram = np.einsum("ij,kj->ik", columns, columns)
            diag = gram.diagonal()
            h = gram[0, 1]
            cross = np.einsum("ij,kj->ik", rows, columns)
        det = diag[0] * diag[1] - h * h
        if not det:
            return None
        interior = (cross * diag[::-1] - h * cross[:, ::-1]) / det
        return np.clip(interior, 0., cross / diag)
    inverse = key = None
    if mask is not None and not np.signbit(rows).any():
        # One bit per entry identifies a binary row exactly, excluding
        # negative zeros. Keep first occurrence order for range errors.
        keys = np.ascontiguousarray(np.packbits(mask, axis=1))
        if previous is not None:
            # Distinguish this ordered packed block from the generic
            # cache of unique targets. Always qualify the full block.
            key = (design.tobytes(), rows.shape, keys.tobytes())
            if previous and previous[0] == key:
                return previous[1].copy()
        keys = keys.view(np.dtype((np.void, keys.shape[1]))).ravel()
        _, first, index = np.unique(keys, return_index=True, return_inverse=True)
        if 2 * len(first) <= len(rows):
            order = first.argsort()
            rows = rows[first[order]]
            inverse = order.argsort()[index]
    del mask
    bits = min(30, (63 - (len(design) - 1).bit_length()) // 2)
    # Each sum of selected limbs is below 2**(20 + 30). Reassemble
    # in Python integers before selecting a face or converting units.
    reuse = previous if 8192 < len(design) <= 65536 else None
    prepared = _binary_products(design, rows, bits, reuse)
    if prepared is None:
        return None
    gram, shift, sums = prepared
    scale = 1 << max(shift, 0)
    scales = scale, scale, 1 << max(-shift, 0)
    answer = []
    for a, b, c, d, e, f in sums:
        u = (((a << bits) + b) << bits) + c
        v = (((d << bits) + e) << bits) + f
        answer.append(_solve_pair(gram, u, v, scales))
    answer = np.asarray(answer)
    if inverse is not None:
        answer = answer[inverse]
    if key is not None:
        previous[:] = key, answer.copy()
    return answer


def _packed_pairs(design, rows, answer):
    """Pack eligible targets and solve every row in its original position."""
    # Each nonnegative limb dot product is below height * 2**(2*bits).
    # Keep it below 2**63, and only combine terms after conversion to int.
    bits = min(30, (63 - (len(design) - 1).bit_length()) // 2)
    step = 262144 // len(design) - 2
    if step < 1:
        return _tiled_pairs(design, rows, answer, bits)
    top = None
    if step < len(rows):
        # Balance splits near the two-group boundary. Bound the exponent
        # scan separately since the mask covers the complete target block.
        if step >= 160:
            step = 128
        top = _packing_top(rows, bits, 262144 // len(rows), axis=1)
        if top is None:
            return 0
    prepared = _pack_design(design, bits)
    if prepared is None:
        return 0
    if top is None:
        return _packed_group(prepared, rows, answer, bits, design)
    cache = []
    for start in range(0, len(rows), step):
        part = slice(start, start + step)
        _packed_group(prepared, rows[part], answer[part], bits, design, top[part], cache)
    return len(rows)


def _packed_group(prepared, rows, answer, bits, design, top=None, cache=None):
    """Compute products for all eligible rows together, even across refusals."""
    x, column_shift, gram = prepared
    targets = _pack_limbs(rows, bits) if top is None else None
    if targets is not None:
        y, target_shift = targets
        _solve_products(gram, (y @ x.T).tolist(), answer, bits, column_shift - target_shift, None)
        return len(rows)
    if top is None:
        # A common scale may fail even though each target fits individually.
        top = _packing_top(rows, bits, rows.shape[1], axis=1)
        if top is None:
            return 0
        cache = []
    keep = top != -1074
    if not keep.any():
        _integer_pairs(design, rows, answer, cache=cache)
        return len(rows)
    group = slice(None) if keep.all() else keep
    y, _ = _pack_limbs(rows[group], bits, top=top[group, None])
    _solve_products(gram, (y @ x.T).tolist(), answer, bits, column_shift - 3 * bits,
                    top.tolist(), (design, rows, cache))
    return len(rows)


def _solve_products(gram, cross, answer, bits, shift, offsets, fallback=None):
    """Select faces and round in the original target order."""
    factor = 1 << max(0, shift)
    scales = factor, factor, 1 << max(0, -shift)
    index = 0
    skip = 0
    for i, pair in enumerate(answer):
        if offsets is not None:
            if i < skip:
                continue
            if offsets[i] == -1074:
                # Integer products can be formed out of order, but a later
                # rounding error must never obscure an earlier one.
                design, rows, cache = fallback
                skip = i + 1
                while skip < len(offsets) and offsets[skip] == -1074:
                    skip += 1
                _integer_pairs(design, rows[i:skip], answer[i:skip], cache=cache)
                continue
            power = shift + offsets[i]
            factor = 1 << max(0, power)
            scales = factor, factor, 1 << max(0, -power)
        high, middle, low = cross[index:index + 3]
        index += 3
        u = _limb_product(high, middle, low, 0, bits)
        v = _limb_product(high, middle, low, 3, bits)
        pair[:] = _solve_pair(gram, u, v, scales)


def _packing_top(values, bits, width, *, axis):
    """Return a design exponent or a vector marking individual target refusals."""
    low = values.min(axis=axis)
    negative = low < 0
    if negative.all():
        return None
    if not low.all():
        # Bound the temporary mask even for very tall sparse designs.
        low = np.inf
        for start in range(0, values.shape[1], width):
            part = values[:, start:start + width]
            smallest = part.min(axis=axis, where=part > 0, initial=np.inf)
            low = np.minimum(low, smallest)
        low = np.where(np.isfinite(low), low, 0.)
    top = np.frexp(values.max(axis=axis))[1]
    refused = negative | (top - np.frexp(low)[1] > 3 * bits - 53)
    if refused.all():
        return None
    if axis is not None:
        # The smallest positive binary64 frexp exponent is -1073.
        top[refused] = -1074
    return top


def _tiled_pairs(design, rows, answer, bits):
    """Sum integer products over feature tiles using fixed global scales."""
    width = 262144 // (len(rows) + 2)
    column_top = _packing_top(design.T, bits, width, axis=None)
    if column_top is None:
        return 0
    target_top = _packing_top(rows, bits, width, axis=1)
    if target_top is None:
        return 0
    keep = target_top != -1074
    group = slice(None) if keep.all() else keep
    column_top = int(column_top)
    products = np.zeros((6, 6), dtype=np.int64)
    cross = np.zeros((3 * int(keep.sum()), 6), dtype=np.int64)
    for start in range(0, len(design), width):
        part = slice(start, start + width)
        columns = _pack_limbs(design[part].T, bits, top=column_top)
        targets = _pack_limbs(rows[group, part], bits, top=target_top[group, None])
        # Each partial sum is nonnegative and bounded by the full dot
        # product, strictly below 2**63. A tile alone may be singular.
        x, y = columns[0], targets[0]
        products += x @ x.T
        cross += y @ x.T
        del x, y, columns, targets
    gram = _pair_gram(products.tolist(), bits)
    if gram is None:
        return 0
    _solve_products(gram, cross.tolist(), answer, bits, -column_top, target_top.tolist(),
                    (design, rows, []))
    return len(rows)


def _exact_rows(design, rows, result, maxiter):
    height, rank = design.shape
    # Specialize only solves already selected for exact refinement. Small
    # iteration caps retain the original hint-dependent face transitions.
    if (rank == 2 and height >= 2 and len(rows) and _within_budget(height, rank)
            and (maxiter is None or maxiter >= 6)
            and design.dtype == rows.dtype == result.dtype == np.float64):
        refined = np.empty_like(result)
        for start in range(0, len(rows), 256):
            block = rows[start:start + 256]
            answer = refined[start:start + 256]
            entries = design.size + block.size
            done = _packed_pairs(design, block, answer) if entries >= 256 else 0
            # A design refusal or a block with no packable targets uses
            # the scalar solver once. Mixed blocks finish in input order.
            if not done and _integer_pairs(design, block, answer) is None:
                return None
        return refined
    return _active_set_rows(design, rows, result, maxiter)


def _packed_crosses(design, rows, scales):
    """Form exact active-set cross products for a dense block of distinct targets."""
    if (design.shape[1] < 3 or len(rows) < 8 or rows.size < 1024
            or design.size + rows.size > 262144
            or np.count_nonzero(rows) * 4 < rows.size):
        return None
    # Choose b so that even the sum of all nonnegative limb products
    # in a dot fits exactly in binary64. Every partial sum is exact in
    # either reduction order. Wider exponent ranges retain int64 packing.
    height_bits = (len(design) - 1).bit_length()
    bits = (53 - height_bits) // 2
    source = _pack_limbs(design.T, bits)
    targets = None if source is None else _pack_limbs(rows, bits)
    if targets is None:
        bits = min(30, (63 - height_bits) // 2)
        source = _pack_limbs(design.T, bits)
        if source is None:
            return None
        targets = _pack_limbs(rows, bits)
        if targets is None:
            return None
        x, s = source
        y, t = targets
        products = (y @ x.T).tolist()
    else:
        x, s = source
        y, t = targets
        # Combine equal powers in int64. The largest sum has three terms.
        p = np.einsum("ik,jk->ij", y, x, dtype=float).astype(np.int64)
        p[::3, 1::3] += p[1::3, ::3]
        p[::3, 2::3] += p[1::3, 1::3]
        p[::3, 2::3] += p[2::3, ::3]
        p[1::3, 2::3] += p[2::3, 1::3]
        parts = [p[i::3, j::3].tolist() for i, j in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2))]
        products = None
    # Each product is scaled by 2**(s+t). Restore the original integer
    # column scales before comparing gradients. All targets use the same
    # positive scale 2**max(t, 0), which clears their denominators.
    shift = s + min(t, 0)
    factors = [k << max(-shift, 0) for k in scales]
    right = max(shift, 0)
    if products is None:
        crosses = [[(((a << (4*bits)) + (b << (3*bits)) + (c << (2*bits)) + (d << bits) + e) * k) >> right
                    for a, b, c, d, e, k in zip(*row, factors)] for row in zip(*parts)]
    else:
        crosses = [[(_limb_product(*products[i:i + 3], 3*j, bits) * k) >> right
                    for j, k in enumerate(factors)] for i in range(0, len(products), 3)]
    return crosses, 1 << max(t, 0)


def _active_set_rows(design, rows, result, maxiter, *, previous=None):
    rank = design.shape[1]
    # If D_j = s_j A_j and t = s b, solve for y_j = s x_j / s_j.
    # Use integer products throughout, including the inactive gradients.
    # A sensitive projection may span many qualification blocks. Share
    # only exact design data within that call. Targets, hints, checks and
    # iteration counters remain local to their original solves.
    if previous and np.array_equal(previous[0], design.view(np.uint64)):
        _, columns, scales, gram, factors = previous
    else:
        if previous:
            previous.clear()
        shifts = None
        if 256 < design.size <= 262144 and design.min() >= 0:
            exponent = np.frexp(design.T)[1]
            lowest = exponent.min(axis=1, where=design.T > 0, initial=53)
            shifts = 53 - lowest
        if shifts is not None and (exponent.max(axis=1) + shifts <= 62).all():
            # Clear all denominators, then remove common powers of two
            # to reproduce _integers exactly. Different column units could
            # otherwise change the order of entering variables.
            values = np.ldexp(design.T, shifts[:, None]).astype(np.int64)
            union = np.bitwise_or.reduce(values, axis=1)
            trailing = np.maximum(0, np.frexp(union & -union)[1] - 1)
            offsets = np.minimum(shifts, trailing)
            columns = (values >> offsets[:, None]).tolist()
            scales = [1 << int(i) for i in shifts - offsets]
        else:
            columns, scales = zip(*(_integers(col) for col in design.T))
        gram = [[0] * rank for _ in range(rank)]
        for i, a in enumerate(columns):
            for j in range(i, rank):
                gram[i][j] = gram[j][i] = sum(map(mul, a, columns[j]))
        full = tuple(range(rank))
        factor = _factor(gram, full)
        if factor is None:
            # Private callers also admit exactly dependent columns. There is
            # no unique unconstrained coefficient map to recover in that case.
            return None
        factors = {full: factor}
        if previous is not None:
            previous[:] = design.view(np.uint64).copy(), columns, scales, gram, factors
    limit = 3 * rank if maxiter is None else min(maxiter, 3 * rank)
    refined = np.empty_like(result)
    # Reuse only byte-identical targets with the same initial face so
    # iteration caps and the first failing row retain their meaning.
    width = max(1, min(256, 262144 // len(design)))
    for start in range(0, len(rows), width):
        block = rows[start:start + width]
        hints = result[start:start + width]
        answers = refined[start:start + width]
        inverse = None
        if rank > 2 and len(block) > 1:
            seen = {}
            indices = [seen.setdefault((row.tobytes(), mask.tobytes()), i)
                       for i, (row, mask) in enumerate(zip(block, hints > 0))]
            if len(seen) < len(block):
                first = list(seen.values())
                block = block[first]
                hints = hints[first]
                inverse = indices
            seen.clear()
        packed = _packed_crosses(design, block, scales)
        binary = packed is None and rank > 2 and block.size >= 512 and _binary_values(block)
        for i, (row, hint) in enumerate(zip(block, hints)):
            if binary:
                # Binary targets need only sums of the selected entries,
                # even when the design spans too many exponents to pack.
                selected = np.flatnonzero(row).tolist()
                cross = [sum(map(col.__getitem__, selected)) for col in columns]
                scale = 1
            elif packed is None:
                target, scale = _integers(row)
                cross = [sum(map(mul, col, target)) for col in columns]
            else:
                cross, scale = packed[0][i], packed[1]
            y, determinant = _refine(gram, cross, hint, factors, limit)
            answer = answers[i if inverse is None else first[i]]
            divisor = determinant * scale
            for j, value in enumerate(y):
                answer[j] = _rounded_ratio(value * scales[j], divisor) if value else 0.
        if inverse is not None:
            answers[:] = answers[inverse]
    return refined


def _within_budget(height, rank):
    return (rank <= _MAX_RANK and height * rank <= _MAX_ENTRIES
            and height * rank**2 <= _MAX_PRODUCTS)


def _active_columns(design, row, hint):
    """Find a matching column or the columns overlapping a nonnegative target."""
    peak = int(hint.argmax())
    if np.array_equal(row, design[:, peak]):
        return peak, None
    # A small residual can put the floating solution on the wrong axis.
    # Check every column for equality while finding the support intersection.
    # Boolean contractions avoid losing small products to underflow.
    rank = design.shape[1]
    matches = np.ones(rank, dtype=bool)
    active = np.zeros(rank, dtype=bool)
    width = max(1, 262144 // rank)
    for start in range(0, len(row), width):
        part = slice(start, start + width)
        if matches.any():
            matches &= (design[part] == row[part, None]).all(axis=0)
        active |= np.einsum("ij,i->j", design[part] != 0, row[part] != 0)
    if matches.any():
        return int(matches.argmax()), None
    return None, active


def _support_components(design, pending):
    """Partition active columns by shared support, consuming the pending mask."""
    if not pending.any():
        return []
    # Visit each active column and each incident row once. Following the
    # bipartite graph directly avoids a rank-by-rank adjacency matrix.
    unseen = np.ones(len(design), dtype=bool)
    width = max(1, 262144 // design.shape[1])
    groups = []
    entries = products = 0
    for root in np.flatnonzero(pending):
        if not pending[root]:
            continue
        pending[root] = False
        columns = [root]
        support = []
        # Newly discovered columns join the end of this traversal.
        for j in columns:
            features = np.flatnonzero(unseen & (design[:, j] != 0))
            if not len(features):
                continue
            unseen[features] = False
            support.append(features)
            # A shared feature couples two coefficients even when b_i = 0.
            for start in range(0, len(features), width):
                if not pending.any():
                    break
                adjacent = design[features[start:start + width]].any(axis=0)
                linked = np.flatnonzero(adjacent & pending)
                if len(columns) + len(linked) > _MAX_RANK:
                    return None
                pending[linked] = False
                columns.extend(linked)
        # Other rows contribute a constant to this component's objective.
        indices = support[0] if len(support) == 1 else np.concatenate(support)
        entries += len(indices) * len(columns)
        products += len(indices) * len(columns)**2
        if entries > _MAX_ENTRIES or products > _MAX_PRODUCTS:
            return None
        groups.append((indices, sorted(columns)))
    return groups


def _sparse_rows(design, rows, result, maxiter, *, supplemental=False, recovery=False):
    """Reduce oversized nonnegative problems to independent exact solves."""
    failure = (
        "Nearly dependent NNLS columns exceed the exact coefficient refinement budget. "
        "Reduce rank or remove redundant features."
    )
    nonnegative = design.min() >= 0
    refined = np.zeros_like(result)
    for row, hint, answer in zip(rows, result, refined):
        if not row.any():
            continue
        if not (nonnegative and row.min() >= 0):
            raise FloatingPointError(failure)
        match, active = _active_columns(design, row, hint)
        if match is not None:
            answer[match] = 1
            continue
        # With A, b and x nonnegative, dropping any term with A_j.T b = 0
        # cannot increase the residual norm. Split only the remaining terms.
        groups = _support_components(design, active)
        if groups is None:
            if recovery:
                # Keep the original verification failure. A hint is
                # never an admissible substitute during recovery.
                return None
            if supplemental:
                # A close-observation screen is additional to the required
                # solve. Never turn an oversized, otherwise qualified row
                # into a failure. Required refinement still fails closed.
                answer[:] = hint
                continue
            raise FloatingPointError(failure)
        for features, columns in groups:
            if recovery and not _within_budget(len(features), len(columns)):
                return None
            z = _exact_rows(design[np.ix_(features, columns)], row[None, features],
                            hint[None, columns], maxiter)
            if z is None:
                if recovery:
                    return None
                raise FloatingPointError(failure)
            answer[columns] = z[0]
    return refined


def _sensitive_rows(design, rows, result, maxiter, previous=None):
    """Check a sensitive higher-rank projection within the exact work limits."""
    if _within_budget(*design.shape):
        return _active_set_rows(design, rows, result, maxiter, previous=previous)
    return _sparse_rows(design, rows, result, maxiter, supplemental=True)


def refine_coefficients(design, rows, result, maxiter, *, condition=None):
    """Return rounded exact minimizers on high-risk designs, else None."""
    height, rank = design.shape
    if not len(rows) or rank < 2 or height < rank:
        return None
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if condition is None:
                condition = float(np.linalg.cond(design))
            if condition <= _CONDITION_LIMIT:
                return None
            peak = np.abs(design).max(axis=0)
            if not peak.all() or (np.count_nonzero(design, axis=1) <= 1).all():
                return None
            # For C = A D^-1, y = D x the gradient-to-coefficient
            # amplification in y scales as cond(C)^2. Conversion back to
            # x can cost another max(D)/min(D). A direction test alone
            # misses changes in the small column of a mixed-unit design.
            directions = float(np.linalg.cond(design / peak))
            if directions * directions * (peak.max() / peak.min()) <= _CONDITION_LIMIT**2:
                return None
    except np.linalg.LinAlgError:
        # An unavailable condition estimate cannot certify a safe solve.
        pass
    if not _within_budget(height, rank):
        return _sparse_rows(design, rows, result, maxiter)
    return _exact_rows(design, rows, result, maxiter)
