"""Binary Euclidean voting on finite stored floating-point coordinates.

The portable path ranks mathematical distances, with original row index
breaking ties. Floating-point tests can certify a set or a strict winner,
never a rounded score. Exact refinement includes every row still eligible after certified exclusions.
"""

from collections import Counter
from heapq import nsmallest
from itertools import compress
from math import frexp, isqrt, ldexp
import sys

import numpy as np

from . import _neighbors as nb


_TILE = 524288
_DISTANCE_TILE = 65536
_SCREEN_LIMIT = 2**24
_EPS = 2.0**-52
_TINY = 2.0**-1022


def _counts(ones, k):
    """Round both fractions separately and resolve ties in favor of class 0."""
    return int(2 * ones > k), [(k - ones) / k, ones / k]


def _selected(x, y, z, k, weighted):
    if not weighted:
        return _counts(int(np.count_nonzero(y)), k)
    return weighted_selected(x, z, y, 2)


def _exact_result(distances, labels, weighted):
    """Vote after selection, given sorted integer squares and Python labels."""
    if weighted and distances[0] == 0:
        labels = labels[:distances.count(0)]
    ones = sum(labels)
    k = len(labels)
    if (not weighted or distances[0] == 0 or distances[0] == distances[-1]
            or ones in (0, k)):
        return _counts(ones, k)
    return nb._weighted_result(distances, labels, 2)


def weighted_selected(rows, q, y, nc, multiplicity=None):
    """Refine an inverse vote on a known neighborhood, including exact hits."""
    if (y == y[0]).all():
        return int(y[0]), np.eye(nc)[y[0]]
    # Collapse a class only after proving it contains one numerical point.
    if len(rows) > 2:
        a, b = rows[y == 0], rows[y == 1]
        if (a == a[0]).all() and (b == b[0]).all():
            multiplicity = (len(a), len(b))
            rows = np.stack((a[0], b[0]))
            y = np.array([0, 1], dtype=np.int64)
    coords = [list(map(float.as_integer_ratio, row)) for row in rows.tolist() + [q.tolist()]]
    den = max(d for v in coords for _, d in v)
    point = [n * (den // d) for n, d in coords[-1]]
    distances = [sum((n * (den // d) - u)**2 for (n, d), u in zip(v, point))
                 for v in coords[:-1]]
    if multiplicity is not None:
        m0, m1 = multiplicity
        if not any(distances):
            return _counts(m1, m0 + m1)
        # Multiplying the opposite squared distance by the count squared
        # preserves the ratio of weights. A single zero remains the sole hit.
        if m0 != m1:
            distances = [distances[0] * m1**2, distances[1] * m0**2]
    if len(distances) == 2:
        left, right = distances
        # The smaller share rounds up to 1/2 at 1/2 - 2**-55, inclusive.
        # Convert that boundary into a ratio of distances, then square.
        if min(left, right) * ((1 << 54) + 1)**2 >= max(left, right) * ((1 << 54) - 1)**2:
            winner = 0 if left == right else int(y[int(right < left)])
            return winner, [.5, .5]
    ds, labels = zip(*sorted(zip(distances, y.tolist())))
    return _exact_result(ds, labels, True)


def _opposing(t, y):
    """Cancel equal coordinates in opposing classes for full inverse votes."""
    rows = t.view(np.dtype(('V', t.strides[0]))).ravel()
    a, b = rows[y == 0], rows[y == 1]
    if not len(a) or not len(b):
        return None, None
    if np.array_equal(a, b):
        return (), None
    # Boolean indexing produced private copies. Canonicalize signed zeros
    # in these copies before sorting. Never modify the fitted array.
    for subset in (a, b):
        bits = subset.view(np.uint64)
        bits[bits == np.uint64(1 << 63)] = 0
    if np.array_equal(a, b):
        return (), None
    if (len(t) > 2 and a[0] == a[-1] and b[0] == b[-1] and
            (a == a[0]).all() and (b == b[0]).all()):
        points = np.stack([np.frombuffer(r, dtype=np.float64) for r in (a[0], b[0])])
        return None, (points, (len(a), len(b)))
    if len(a) != len(b):
        return None, None
    a.sort()
    b.sort()
    changes = np.flatnonzero(a != b)
    if len(changes) == 0:
        return (), None
    first, last = changes[0], changes[-1]
    if np.array_equal(a[first + 1:last + 1], b[first:last]):
        x, z = a[first], b[last]
    elif np.array_equal(b[first + 1:last + 1], a[first:last]):
        x, z = a[last], b[first]
    else:
        return None, None
    return (np.frombuffer(x, dtype=np.float64), np.frombuffer(z, dtype=np.float64)), None


def _residual(pair, q, peak, n):
    """Return the exact winner only when both probabilities must round to 1/2."""
    parts = [[float(v).as_integer_ratio() for v in row] for row in (*pair, q, [peak])]
    den = max(b for row in parts for _, b in row)
    x, y, z, bound = ([a * (den // b) for a, b in row] for row in parts)
    left = sum((a - b)**2 for a, b in zip(x, z))
    right = sum((a - b)**2 for a, b in zip(y, z))
    gap = abs(left - right)
    if gap == 0:
        return 0
    nearest = min(left, right)
    upper = 4 * len(z) * max(bound[0], max(map(abs, z)))**2
    # The two residual weights differ by at most gap / (2 * nearest**1.5).
    # Total weight >= n / sqrt(upper). Require the class shares to deviate
    # from 1/2 by at most 2**-55, including round-to-even equality.
    if (gap << 53)**2 * upper <= nearest**3 * n**2:
        return int(right < left)
    return None


def _reuse(q, ids, out, info, fn):
    """Share byte-identical unresolved queries within one operation only."""
    if len(ids) < 2 or len(ids) * q.shape[1] > _TILE:
        return False
    seen = {}
    take = []
    other = []
    for i in ids:
        key = q[i].tobytes()
        if key not in seen:
            seen[key] = i
            take.append(i)
        else:
            other.append((i, seen[key]))
    if not other:
        return False
    info["reused"] += len(other)
    fn(np.asarray(take))
    a, b = zip(*other)
    out[list(a)] = out[list(b)]
    return True


def _equal_distances(t, y, q, k, out, positions, info):
    # For a constant query, permuting training coordinates preserves its
    # exact squared distance. Equal multisets therefore imply identical
    # weights (including all hits) and the first k indices are selected.
    if t.size > _TILE or q.shape[1] * len(positions) > _TILE:
        return False
    probes = q[positions]
    if not np.all(probes == probes[:, :1]):
        return False
    ordered = np.sort(t, axis=1)
    if not np.all(ordered == ordered[0]):
        return False
    winner, probs = _selected(None, y[:k], None, k, False)
    out[positions] = (*probs, winner)
    info["equal_distance"] += len(positions)
    return True


def _all(t, y, q, out, positions, info):
    """Resolve full inverse votes without a membership search."""
    if _reuse(q, positions, out, info, lambda pos: _all(t, y, q, out, pos, info)):
        return
    if _equal_distances(t, y, q, len(t), out, positions, info):
        return
    pair, centers = _opposing(t, y)
    if pair is None and centers is None and t.size <= _TILE:
        chunk = _TILE // t.size
        pending = []
        columns = np.arange(len(t))
        for start in range(0, len(positions), chunk):
            pos = positions[start:start + chunk]
            ids = np.broadcast_to(columns, (len(pos), len(t)))
            if _lattice(t, q[pos], ids, y, out, pos):
                info["exact_vote"] += len(pos)
            else:
                pending.extend(pos)
        positions = pending
    if centers is not None:
        points, counts = centers
        labels = np.array([0, 1], dtype=np.intp)
        for i in positions:
            winner, scores = weighted_selected(points, q[i], labels, 2, counts)
            out[i] = (*scores, winner)
        info["reduced"] += len(positions)
        return
    if pair == ():
        # Equal multisets imply equal numbers of hits, too.
        out[positions] = (.5, .5, 0)
        info["cancelled"] += len(positions)
        return
    peak = max(float(t.max()), -float(t.min())) if pair else 0
    for i in positions:
        if pair is not None:
            # A hit takes precedence over all residual weights.
            matches = np.all(t == q[i], axis=1)
            if matches.any():
                labels = y[matches]
                winner, scores = _selected(None, labels, None, len(labels), False)
                out[i] = (*scores, winner)
                info["hits"] = info.get("hits", 0) + 1
                continue
            winner = _residual(pair, q[i], peak, len(t))
            if winner is not None:
                info["cancelled"] += 1
                out[i] = (.5, .5, winner)
                continue
        winner, scores = weighted_selected(t, q[i], y, 2)
        out[i] = (*scores, winner)
        info["exact_vote"] += 1


def _site_keys(t):
    """Canonical row bytes for the bounded two-coordinate survivor pool."""
    pairs = t.copy(order="C")
    pairs[pairs == 0.] = 0.  # Match tuple equality for either sign of zero.
    return pairs.view(np.dtype((np.void, pairs.strides[0]))).reshape(-1)


def _integer_batch_fits(n, d, m, shortened):
    # Cache hits can shorten a useful batch. Still charge at least four
    # probes when testing both individual pools and their proposed union.
    count = max(4, m) if shortened else m
    return count >= 4 and n >= 8 and n * count <= 32768 and n * d * count <= 131072


def _batched_distances(t, y, q, k, weighted, out, indices, info, *, try_wide=False, shortened=False):
    """Resolve small ambiguous batches on an exact integer lattice.

    Equal stored rows share a distance only. Restore multiplicities and
    original training positions before selecting the neighborhood.
    """
    m = len(indices)
    if not _integer_batch_fits(*t.shape, m, shortened):
        return False
    probes = q[indices]
    small = m < 4
    if small:
        # Decide from the current pool. Even a prefix can prove that
        # there are too many distinct sites to favor an object batch.
        rows = _site_keys(t)
        limit = len(rows) // (2 if m == 1 else 4)
        sites = None
        if len(set(rows[:limit + 1].tolist())) <= limit:
            keys = rows.tolist()
            sites = dict.fromkeys(keys)
        if sites is None or len(sites) > limit:
            # Singletons already tried the wider grid. Two or three
            # probes can still share work if the grid fails to fit.
            if m == 1:
                return False
            if try_wide and _compact_vote(t, y, q, k, weighted, out, indices, info, wide=True):
                return True
            if sites is None:
                keys = rows.tolist()
                sites = dict.fromkeys(keys)
        points = np.frombuffer(b"".join(sites), dtype=t.dtype).reshape(-1, t.shape[1])
        inverse = {p: j for j, p in enumerate(sites)}
    else:
        keys = list(map(tuple, t.tolist()))
        inverse = {p: j for j, p in enumerate(dict.fromkeys(keys))}
    # Short batches with distinct rows cannot share training distances.
    # Try split integer squares before building the object matrices.
    if (not small and try_wide and m <= 8 and t.shape[1] >= 8 and len(inverse) == len(t)
            and _compact_vote(t, y, q, k, weighted, out, indices, info, wide=True)):
        return True
    if not small:
        points = np.asarray(list(inverse), dtype=np.float64)
    expand = [inverse[p] for p in keys]
    # Every element is a Python integer. Clear dyadic denominators before
    # subtraction, dot products or sorting. A common scale cancels in votes.
    scale = max(nb._coordinate_scale(points), nb._coordinate_scale(probes))

    def encode(a):
        return np.asarray([nb._integer_coordinates(row, scale) for row in a], dtype=object)

    x = encode(points)
    z = encode(probes)
    norms = (x * x).sum(axis=1)[None, :] + (z * z).sum(axis=1)[:, None]
    # Group probe columns only on full agreement. Keep both original
    # norms and use distributivity for the exact integer dot products.
    width = t.shape[1]
    if width >= 4 and len(set(probes[0].tolist())) * 2 <= width:
        groups = {}
        for j, column in enumerate(probes.T.tolist()):
            groups.setdefault(tuple(column), []).append(j)
        if len(groups) * 2 <= width:
            x = np.column_stack([x[:, ix].sum(axis=1) for ix in groups.values()])
            z = z[:, [ix[0] for ix in groups.values()]]
            info["dot_columns"] = len(groups)
    squared = norms - 2 * (z @ x.T)
    distances = squared[:, expand]
    order = np.argsort(distances, axis=1, kind="stable")[:, :k]
    selected = np.take_along_axis(distances, order, axis=1).tolist()
    for i, ds, labels in zip(indices, selected, y[order].tolist()):
        winner, scores = _exact_result(ds, labels, weighted)
        out[i] = (*scores, winner)
    info["batch_integer"] = info.get("batch_integer", 0) + len(indices)
    info["unique_training"] = len(points)
    return True


def _compact_grid(a, shift):
    # Use an exact normal power of two when one is representable.
    # A subnormal input can require a scale larger than binary64 allows.
    with np.errstate(under="ignore"):
        if -1022 <= shift <= 1023:
            scaled = a * ldexp(1., shift)
        else:
            scaled = np.ldexp(a, shift)
    # A nonzero integer is normal, so the power-of-two shift was exact.
    # Only a negative shift could round a nonzero coordinate to zero.
    if np.any(scaled != np.trunc(scaled)) or (shift < 0 and np.any((scaled == 0) & (a != 0))):
        return None
    return scaled.astype(np.int64)


def _compact_rank(t, probes, k, *, wide=False):
    """Return exact squared distances and indices, or decline the entire batch."""
    m, d = probes.shape
    # Bound the difference tensor and the merge, including carried rows.
    width = min(131072 // (m * d), 32768 // m - k)
    if width < 1:
        return None
    bits = 62 if wide else (61 - (d - 1).bit_length()) // 2
    peak = max(float(t.max()), -float(t.min()), float(probes.max()), -float(probes.min()))
    shift = bits - frexp(peak)[1]
    z = _compact_grid(probes, shift)
    if z is None:
        return None
    if wide:
        # Check the whole bounded table before incurring the cost of
        # multiword squares. Every scaled magnitude is below 2**62.
        encoded = _compact_grid(t, shift)
        if encoded is None:
            return None
    work = None
    if m > 1 and len(t) > width:
        work = np.empty((m, width, d), dtype=np.int64)
    best = chosen = None
    for start in range(0, len(t), width):
        x = encoded[start:start + width] if wide else _compact_grid(t[start:start + width], shift)
        if x is None:
            # Even a late failure invalidates the provisional prefix.
            return None
        # Each signed difference has magnitude strictly below 2**63.
        if m == 1:
            # The private encoded rows are no longer needed after subtraction.
            delta = np.subtract(x, z[0], out=x)[None, :, :]
        else:
            target = None if work is None else work[:, :len(x)]
            delta = np.subtract(x[None, :, :], z[:, None, :], out=target)
        if wide:
            # Split before multiplication. Keep the resulting Python
            # integers through selection, even when they exceed 128 bits.
            squares = np.asarray(_exact_squares(delta), dtype=object)
        else:
            # d * (2**(bits+1))**2 <= 2**63 with strict input bounds.
            squares = np.einsum("ijk,ijk->ij", delta, delta, optimize=False)
        ids = np.broadcast_to(np.arange(start, start + len(x)), squares.shape)
        if best is not None:
            # Discarded rows already have k predecessors. Retained ties
            # precede the next chunk in original training order.
            squares = np.concatenate((best, squares), axis=1)
            ids = np.concatenate((chosen, ids), axis=1)
        take = np.argsort(squares, axis=1, kind="stable")[:, :k]
        best = np.take_along_axis(squares, take, axis=1)
        chosen = np.take_along_axis(ids, take, axis=1)
        # Release the full merge arrays before allocating the next block.
        del take, squares, ids
    return best, chosen, (len(t) + width - 1) // width


def _diagonal_scores(t, a, b, ex, eq):
    """Resolve cancellation in a nearly constant sum or difference."""
    x, y = a[:, 0], a[:, 1]
    w = b[1]
    if (b[0] < 0) != (w < 0):
        y, w = -y, -w
    # TwoSum gives x+y = high+low exactly. The query components
    # after the sign change are close enough for exact subtraction.
    high = x + y
    part = high - x
    low = (x - (high - part)) + (y - part)
    delta = b[0] - w
    norm = x * x + y * y
    if (not delta and (high == high[0]).all() and (low == low[0]).all()
            and (ex <= 0 or np.array_equal(np.ldexp(a, ex), t))):
        # Exact scaling and a constant dot product leave only the norms.
        return norm
    # Split the gap at the midpoint. Distinct rounded sums put the
    # two exact sums on opposite sides of it, so the terms below have
    # the same sign before rounding. Subtracting low[0] from low first
    # could instead erase a decisive difference.
    half = (high - high[0]) * .5
    residual = (half + low) + (half - low[0])
    scale = max(abs(delta), residual.max(), -residual.min(), 2.**-900)
    extra = max(ex - eq, frexp(scale)[1])
    scores = np.ldexp(norm, ex - eq - extra)
    scores -= 2 * (np.ldexp(residual, -extra) * w + x * ldexp(delta, -extra))
    return scores


def _centered_exclusions(t, z, k, peak):
    """Bound differences of squared distances without the common query norm."""
    with np.errstate(under="ignore"):
        # Divide by powers X and Q bounding the table and both arrays
        # respectively, without materializing X or Q. The scores
        # (||t||² - 2 t.z)/(X Q) are in [-4, 6].
        eq = frexp(max(peak, abs(z[0]), abs(z[1])))[1]
        ex = min(eq, frexp(peak)[1])
        a, b = np.ldexp(t, -ex), np.ldexp(z, -eq)
        scores = np.ldexp(a[:, 0]**2 + a[:, 1]**2, ex - eq)
        scores -= 2 * (a[:, 0] * b[0] + a[:, 1] * b[1])
        cutoff = np.partition(scores, k - 1)[k - 1]
        drop = scores > cutoff + 128 * _EPS
        # Test only broad ties left after removing any distant outliers.
        if (eq - ex > 10 and abs(abs(b[0]) - abs(b[1])) < 2.**-20
                and len(a) - np.count_nonzero(drop) > 512):
            keep = slice(None)
            if drop.any():
                keep = ~drop
                t = t[keep]
                ex = min(eq, frexp(max(t.max(), -t.min()))[1])
                a = np.ldexp(t, -ex)
            scores = _diagonal_scores(t, a, b, ex, eq)
            cutoff = np.partition(scores, k - 1)[k - 1]
            drop[keep] = scores > cutoff + 128 * _EPS
        return drop


def _line_exclusions(t, z, k):
    """Rank on the varying coordinate when the other is constant."""
    for axis in (0, 1):
        fixed = t[:, 1 - axis]
        if fixed[0] != fixed[-1] or not (fixed == fixed[0]).all():
            continue
        x = t[:, axis]
        lo, hi = x.min(), x.max()
        if lo == hi:
            return None, (axis, -np.inf, np.inf)
        # Outside the interval the order is monotone in x itself.
        # Inside it, rounded absolute differences are monotone in
        # their exact values. Strict exclusion keeps all possible ties.
        if z[axis] <= lo:
            d, span = x, (axis, -np.inf, lo)
        elif z[axis] >= hi:
            d, span = -x, (axis, hi, np.inf)
        else:
            with np.errstate(over="ignore", under="ignore"):
                d = np.abs(x - z[axis])
            span = None
        edge = np.partition(d, k - 1)[k - 1]
        drop = d > edge
        if span is not None:
            # Equal keys on this side mean identical locations.
            drop[np.flatnonzero(d == edge)[k:]] = True
        elif np.count_nonzero(~drop) > 512:
            # Many distinct distances can round together. On each
            # side of the query, use the coordinate to order them
            # exactly. Keep at most k copies of each cutoff location.
            live = ~drop
            left = x <= z[axis]
            for side, sign in ((left, -1.), (~left, 1.)):
                rows = np.flatnonzero(live & side)
                if len(rows) > k:
                    keys = sign * x[rows]
                    limit = np.partition(keys, k - 1)[k - 1]
                    drop[rows[keys > limit]] = True
                    drop[rows[keys == limit][k:]] = True
        return drop, span
    return None, None


def _tighten_short(t, z, k, drop, count, memo):
    """Narrow a broad tie on the surviving rows in training order."""
    # The same eligible set has the same one-dimensional order for
    # any probe on the same side of its range. Reuse only this mask.
    if memo:
        original, (axis, left, right), result = memo
        if left <= z[axis] <= right and np.array_equal(drop, original):
            return result
    keep = np.flatnonzero(~drop) if count else slice(None)
    pool = np.take(t, keep, axis=0) if count else t
    more, span = _line_exclusions(pool, z, k)
    if more is None and span is None:
        limit = float(max(abs(z[0]), abs(z[1]))) * 2.**-10
        if limit <= max(abs(pool[0, 0]), abs(pool[0, 1])):
            return drop
        peak = max(pool.max(), -pool.min())
        if limit <= peak:
            return drop
        more = _centered_exclusions(pool, z, k, peak)
    result = drop
    if more is not None:
        if count:
            result = drop.copy() if span is not None else drop
            result[keep] = more
        else:
            result = more
    if span is not None and memo is not None:
        memo[:] = (drop, span, result)
    return result


def _extreme_exclusions(t, z, k):
    """Narrow a two-coordinate tie when the squared cutoff lost scale."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        x = np.abs(t[:, 0] - z[0])
        y = np.abs(t[:, 1] - z[1])
        radius = np.maximum(x, y)
        h = np.partition(radius, k - 1)[k - 1]
        # The k witnesses have Euclidean distances at most sqrt(2) h
        # up to subtraction rounding. A strict 1.5 h gap covers that
        # rounding, including exact subnormal differences. An infinite
        # threshold rules out nothing, even for an overflowing difference.
        limit = 1.5 * h
        drop = radius > limit
        if not h or np.count_nonzero(~drop) <= 512:
            return drop
        more, span = _line_exclusions(t, z, k)
        if more is not None:
            return drop | more
        if span is not None:
            return drop
        peak = max(t.max(), -t.min())
        query_peak = max(abs(z[0]), abs(z[1]))
        if query_peak > peak or not np.isfinite(limit):
            return drop | _centered_exclusions(t, z, k, peak)
        # The scaled kth squared distance lies in [1/4, 2] up to
        # rounding. Outside the radius bound rows are already out.
        shift = -frexp(h)[1]
        scores = np.ldexp(x, shift)**2 + np.ldexp(y, shift)**2
        # Retain ties and allow for errors in the estimates and cutoff.
        cutoff = np.partition(scores, k - 1)[k - 1]
        return drop | (scores > cutoff + 128 * _EPS)


def _rank_pools(t, q, k, indices, direct, *, keep_large=False, memo=None, reduced=None,
                shortened=False):
    """Group identical survivor masks without changing training order."""
    n, d = t.shape
    tighten = memo is not None
    if direct is None:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            squared = _squared_distances(q[indices], t)
            kth = np.partition(squared, k - 1, axis=1)[:, k - 1].copy()
        offsets = range(len(indices))
        kept = None
    else:
        squared, kth, start, kept = direct
        offsets = indices - start
    groups = {}
    for i, j in zip(indices, offsets):
        row = squared[j]
        if kept is not None:
            # Trimming excess duplicates retains the first k occurrences,
            # so the original kth bound is still valid. Align the estimates
            # with the retained training rows without a second distance tile.
            row = row[kept]
        key = None
        finite = np.isfinite(row.max())
        extreme = tighten and (not finite or kth[j] <= 512 * _TINY)
        if extreme:
            drop = _extreme_exclusions(t, q[i], k)
        elif finite:
            # At least k witnesses have estimate <= kth[j]. Apply the
            # direct bound in _portable to each other row. Strict exclusion
            # retains all possible ties, even at a subnormal cutoff.
            with np.errstate(under="ignore"):
                drop = row - kth[j] > 64 * (d + 4) * _EPS * row + 64 * (d + 1) * _TINY
        else:
            groups.setdefault(None, []).append(i)
            continue
        count = np.count_nonzero(drop)
        if tighten and n - count > 512 and (count or not extreme):
            # A small exact reduction already available for the entire
            # eligible set needs no further pruning or coordinate copy.
            if reduced and count >= n // 8:
                original = (~drop).tobytes()
                cached = reduced.get(original)
                if cached is not None and len(cached[0]) <= 512:
                    groups.setdefault(original, []).append(i)
                    continue
            drop = _tighten_short(t, q[i], k, drop, count, memo)
            count = np.count_nonzero(drop)
        # Limit the copied coordinates as well as the distance tile.
        if count >= n // 8 and (n - count) * d <= _TILE:
            key = (~drop).tobytes()
        groups.setdefault(key, []).append(i)
    distinct = len(groups) - (None in groups)
    if distinct > 1:
        # A union only restores rows. Unrestricted probes stay separate
        # unless the combined pool covers the entire table.
        union = np.zeros(n, dtype=bool)
        pairs = 0
        shared = []
        indexed = tighten and not keep_large
        batched_rows = 0
        for key, rows in groups.items():
            if key is None:
                continue
            mask = np.frombuffer(key, np.bool_)
            size = np.count_nonzero(mask)
            # Only the unindexed short search prepares individual pools
            # for reuse. Indexed scans can still batch overlapping pools.
            if keep_large and size > 512:
                return groups
            if indexed and _integer_batch_fits(size, d, len(rows), shortened):
                batched_rows += len(rows)
            union |= mask
            pairs += size * len(rows)
            shared.extend(rows)
        size = np.count_nonzero(union)
        work = size * len(shared)
        # Allow more overlap overhead if it replaces many scalar searches
        # with one bounded integer batch. These are scheduling heuristics.
        batched = distinct >= 4 and work <= 32768 and work * d <= 131072
        if work <= (8 if batched else 2) * pairs and (size == n or size * d <= _TILE):
            # Even within one indexed tile, reusing a probe can turn a
            # rejected union into an allowed one. Keep separate batches
            # if the merged search would no longer fit. A full union
            # also takes on the unrestricted probes.
            if indexed:
                count = len(shared)
                if size == n and None in groups:
                    extra = len(groups[None])
                    count += extra
                    if _integer_batch_fits(n, d, extra, shortened):
                        batched_rows += extra
                if batched_rows and not _integer_batch_fits(size, d, count, shortened):
                    return groups
                # Combining independent batches can double the work.
                # Leave room for unions that rescue a scalar search.
                if (batched_rows == count and work >= 2 * pairs
                        and all(len(rows) > 1 for rows in groups.values())):
                    return groups
            if size == n:
                return {None: indices}
            combined = {union.tobytes(): shared}
            if None in groups:
                combined[None] = groups[None]
            return combined
    return groups


def _rank(t, y, q, k, weighted, out, indices, info, *, direct=None, memo=None, shortened=False,
          coarse_pool=False):
    """Refine unresolved memberships, preserving the exact cutoff and ties."""
    if not len(indices) or _equal_distances(t, y, q, k, out, indices, info):
        return
    if _reuse(q, indices, out, info,
              lambda pos: _rank(t, y, q, k, weighted, out, pos, info,
                                direct=direct, memo=memo, shortened=shortened,
                                coarse_pool=coarse_pool)):
        return
    info["exact_search"] += len(indices)
    # A reduced coarse pool can still contain many distant points. Tighten
    # it with the direct distances unless a small exact batch is cheaper.
    if coarse_pool and len(t) <= 64 and t.size * len(indices) <= _DISTANCE_TILE:
        coarse_pool = False
    if ((len(t) < 512 and not coarse_pool) or k > 64 or t.shape[1] > 256
            or len(t) * len(indices) > _TILE):
        return _exact_rank(t, y, q, k, weighted, out, indices, info, shortened=shortened)
    # The indexed scan has already prepared one table for all blocks.
    # Tighten broad ties on that table without sorting each pool again.
    groups = _rank_pools(t, q, k, indices, direct, memo=memo, shortened=shortened)
    # Very small disjoint pools can still cost more than a single compact
    # batch. Try it within the existing batch limits, then keep the masks
    # if any coordinate fails the common grid check.
    if (len(groups) >= 4 and len(t) * len(indices) <= 32768
            and t.size * len(indices) <= 131072
            and _compact_vote(t, y, q, k, weighted, out, indices, info)):
        return
    _rank_groups(t, y, q, k, weighted, out, groups, info, shortened=shortened)


def _rank_groups(t, y, q, k, weighted, out, groups, info, *, refine=False,
                 reduced=None, shortened=False):
    for key, rows in groups.items():
        points, labels = t, y
        if key is not None:
            cached = reduced.get(key) if reduced is not None else None
            if cached is None:
                mask = np.frombuffer(key, np.bool_)
                points, labels = t[mask], y[mask]
                size = len(points)
                if refine and size > 512:
                    points, labels, _ = _refinement_training(points, labels, k)
                    # At most 27 masks per vote. Retain only reductions
                    # within a shared row budget. Membership exclusions
                    # count against the original mask on every use.
                    if (reduced is not None and len(points) < size and
                            len(points) + sum(len(v[0]) for v in reduced.values()) <= len(t) // 8):
                        reduced[key] = points, labels, size
            else:
                points, labels, size = cached
            info["split_rank_rows"] = info.get("split_rank_rows", 0) + len(rows)
            saved = (len(t) - size) * len(rows)
            info["split_rank_exclusions"] = info.get("split_rank_exclusions", 0) + saved
        _exact_rank(points, labels, q, k, weighted, out, np.asarray(rows), info,
                    shortened=shortened)


def _compact_vote(t, y, q, k, weighted, out, indices, info, *, wide=False):
    selection = _compact_rank(t, q[indices], k, wide=wide)
    if selection is None:
        return False
    squares, order, blocks = selection
    for i, ds, labels in zip(indices, squares.tolist(), y[order].tolist()):
        winner, scores = _exact_result(ds, labels, weighted)
        out[i] = (*scores, winner)
    key = "wide_grid" if wide else "chunk_int64_rows"
    info[key] = info.get(key, 0) + len(indices)
    info["chunk_blocks"] = info.get("chunk_blocks", 0) + blocks
    return True


def _exact_rank(t, y, q, k, weighted, out, indices, info, *, shortened=False):
    m = len(indices)
    eligible = len(t) >= 512 and k <= 64 and t.shape[1] <= 256 and m <= 64
    if eligible and _compact_vote(t, y, q, k, weighted, out, indices, info):
        return
    # A lone miss can use the wider grid before paying to group sites.
    # Do not retry the same grid if the coordinates did not fit.
    wide = eligible and t.size <= 131072
    wide_first = shortened and m == 1 and wide
    if wide_first and _compact_vote(t, y, q, k, weighted, out, indices, info, wide=True):
        return
    if _batched_distances(t, y, q, k, weighted, out, indices, info,
                          try_wide=eligible, shortened=shortened):
        return
    # A larger batch or a singleton may also fit the wider grid. Bound
    # the encoded table independently of the per-block difference tensor.
    if (wide and not wide_first
            and _compact_vote(t, y, q, k, weighted, out, indices, info, wide=True)):
        return

    # Bound the reusable coordinate cache in the scalar fallback.
    # Common scaling is exact, also for the smallest binary64 subnormal.
    scale = max(nb._coordinate_scale(t),
                max(nb._coordinate_scale(q[i:i + 1]) for i in indices))
    limit = 65536 // t.shape[1] if len(indices) > 1 else 0
    cache = [nb._integer_coordinates(row, scale) for row in t[:limit]]

    def distances(probe):
        for j, row in enumerate(t):
            point = cache[j] if j < len(cache) else nb._integer_coordinates(row, scale)
            yield sum((x - z)**2 for x, z in zip(point, probe)), j

    for i in indices:
        probe = nb._integer_coordinates(q[i], scale)
        selected = nsmallest(k, distances(probe))
        ds, order = zip(*selected)
        labels = [int(y[j]) for j in order]
        winner, scores = _exact_result(ds, labels, weighted)
        out[i] = (*scores, winner)


def _dot(a, b):
    return np.einsum("ijk,ijk->ij", a, b, optimize=False)


def _exact_squares(delta):
    """Exact squared lengths. All operands and reductions are unsigned."""
    # |delta| < 2**63 so int64 abs cannot overflow. For s chosen below,
    # d*(2**s-1)**2 < 2**64. Only double the cross term in Python ints.
    mag = np.abs(delta).view(np.uint64)
    d = mag.shape[-1]
    s = (64 - (d - 1).bit_length()) // 2
    if int(mag.max()) < 1 << (2*s):
        hi, lo = mag >> s, mag & ((1 << s) - 1)
        return [[(a << (2*s)) + (b << (s+1)) + c for a, b, c in zip(*rows)]
                for rows in zip(_dot(hi, hi).tolist(), _dot(hi, lo).tolist(), _dot(lo, lo).tolist())]

    # The admitted tile has d <= 2**19. Each coefficient sums at most
    # 3*d products of digits below 2**21, so is strictly below 2**63.
    mask = (1 << 21) - 1
    hi, mid, lo = mag >> 42, (mag >> 21) & mask, mag & mask
    middle = _dot(mid, mid) + 2 * _dot(hi, lo)
    return [[(a << 84) + (b << 64) + (c << 42) + (e << 22) + f
             for a, b, c, e, f in zip(*rows)]
            for rows in zip(_dot(hi, hi).tolist(), _dot(hi, mid).tolist(), middle.tolist(),
                            _dot(mid, lo).tolist(), _dot(lo, lo).tolist())]


def _lattice_vote(ds, ys):
    """Certify the winner and both scores before resorting to sorted refinement."""
    near = min(ds)
    if not near:
        return _counts(sum(y for d, y in zip(ds, ys) if d == 0), ds.count(0))
    count = sum(ys)
    if not count or count == len(ds):
        return _counts(count, len(ds))
    # Every weight after scaling by 2**61 * sqrt(near) lies in
    # [w, w+1]. Integer division before isqrt preserves the floor.
    top = near << 122
    weights = [isqrt(top // d) for d in ds]
    b = sum(compress(weights, ys))
    a = sum(weights) - b
    upper_a, upper_b = a + len(ds) - count, b + count
    if a > upper_b or b > upper_a:
        # Each score increases with its own weight and decreases with
        # the other. Check the two rounded endpoint pairs independently.
        p, q = a / (a + upper_b), b / (b + upper_a)
        if p == upper_a / (upper_a + b) and q == upper_b / (upper_b + a):
            return int(b > upper_a), (p, q)
    distances, labels = zip(*sorted(zip(ds, ys)))
    return _exact_result(distances, labels, True)


def _cached_vote(t, q, ids, y, out, at):
    """Encode each distinct training index once per tile. No fitted cache."""
    unique, lookup = np.unique(ids, return_inverse=True)
    lookup = lookup.reshape(ids.shape)
    rows = np.concatenate((t[unique], q))
    # frexp(x) = (f, e) gives integral f*2**53 even for subnormals.
    # Shift by e-min(e) in Python ints to preserve every stored bit.
    fractions, powers = np.frexp(rows)
    if int(powers.max()) - int(powers.min()) > 128:
        return False
    shifts = (powers - powers.min()).tolist()
    significands = np.ldexp(fractions, 53).astype(np.int64).tolist()
    values = [[x << shift for x, shift in zip(a, b)]
              for a, b in zip(significands, shifts)]
    for i, indices, z, labels in zip(at, lookup.tolist(), values[len(unique):], y[ids].tolist()):
        squares = [sum((x - a)**2 for x, a in zip(values[j], z)) for j in indices]
        winner, probs = _lattice_vote(squares, labels)
        out[i] = (*probs, winner)
    return True


def _enclosed_vote(squares, labels, radius):
    """Prove the winner and both independently rounded endpoint pairs."""
    ones = sum(labels)
    zeros = len(labels) - ones
    if not ones or not zeros:
        return _counts(ones, len(labels))
    small = min(squares)
    gap = isqrt(small) - radius
    if gap <= 0:
        return None
    # S is a rounded-vector square and D the exact scaled square. Reverse
    # triangle inequality gives |sqrt(D)-sqrt(S)| <= radius. Therefore
    # sqrt(D) >= gap > 0, excluding hits. Use the *same* C for all weights,
    # C = 2**63 sqrt(small). For every neighbor in the row
    # |C/sqrt(D) - C/sqrt(S)| <= 2**63 radius / gap <= margin.
    # Flooring each surrogate loses less than one additional unit.
    margin = ((radius << 63) + gap - 1) // gap
    top = small << 126
    weights = [isqrt(top // s) for s in squares]
    b = sum(compress(weights, labels))
    a = sum(weights) - b
    al, ah = a - zeros * margin, a + zeros * (margin + 1)
    bl, bh = b - ones * margin, b + ones * (margin + 1)
    if min(al, bl) <= 0 or not (al > bh or bl > ah):
        return None
    # Monotonicity in opposite directions. Python integer division rounds
    # the endpoint ratios just as in the package's _lattice_vote.
    p, r = al / (al + bh), bl / (bl + ah)
    if p == ah / (ah + bl) and r == bh / (bh + al):
        return int(bl > ah), (p, r)
    return None


def _enclose(t, q, ids, y, out, at, rows, maximum):
    # Every nonzero scaled value has frexp exponent in [-960, 62].
    # ldexp is exact throughout this range. Rounding a coordinate to a
    # nearest integer perturbs it by at most 1/2. Each rounded magnitude
    # is strictly below 2**62 because of binary64 spacing at that limit.
    # Differences fit int64 and each changes by at most 1. The Euclidean
    # norm of the perturbation is bounded by ceil(sqrt(d)).
    shift = 62 - maximum
    delta = np.rint(np.ldexp(rows, shift)).astype(np.int64)
    delta -= np.rint(np.ldexp(q[:, None, :], shift)).astype(np.int64)
    radius = isqrt(t.shape[1] - 1) + 1
    for j, (i, ds, ys) in enumerate(zip(at, _exact_squares(delta), y[ids].tolist())):
        result = _enclosed_vote(ds, ys, radius)
        # Equal coordinates round identically. A zero rounded square is
        # necessary for a hit, but the original values must still match.
        if result is None and min(ds) == 0:
            hits = np.all(rows[j] == q[j], axis=1)
            if hits.any():
                result = _counts(int(y[ids[j, hits]].sum()), int(hits.sum()))
        if result is None:
            result = weighted_selected(rows[j], q[j], y[ids[j]], 2)
        winner, probs = result
        out[i] = (*probs, winner)
    return True


def _write_unanimous(out, dest, classes):
    """All selected labels agree, including any exact hits."""
    out[dest, 0] = 1 - classes
    out[dest, 1] = out[dest, 2] = classes


def _lattice(t, q, ids, y, out, at, reuse_rows=False):
    """Try exact batched voting, optionally keeping gathered rows for scalar votes."""
    if not 100 <= ids.size * t.shape[1] <= _TILE:
        return False
    mixed = None
    deferred = None
    if t.shape[1] == 4 and ids.size >= 64 and ids.shape[1] < len(t):
        # Membership is certified. If every selected label agrees, even
        # restricting the vote to exact hits gives the same one-hot result.
        labels = y[ids]
        same = (labels == labels[:, :1]).all(axis=1)
        count = np.count_nonzero(same)
        # A wide neighborhood can fill the tile with fewer than four
        # queries. Skip a substantial share of work in that case too,
        # but avoid copying almost an entire tile to remove one row.
        wide = count * ids.shape[1] >= 512
        if count == len(ids) or count >= 4 or (wide and count * 16 >= len(ids)):
            _write_unanimous(out, at[same], labels[same, 0])
            if count == len(ids):
                return True
            mixed = np.flatnonzero(~same)
        elif wide:
            deferred = same, labels[same, 0]
        del labels
    rows = t[ids]
    # A nonzero binary64 with frexp exponent e is a multiple of 2**(e-53).
    # With hi-lo <= 9, multiplying by 2**(53-lo) yields integers below
    # 2**62 in magnitude. Differences fit int64. Split before squaring.
    hi = -2000
    lo = 2000
    for a in (rows, q):
        ex = np.frexp(a)[1]
        hi = max(hi, int(ex.max()))
        lo = min(lo, int(ex.min()))
    # Choose the arithmetic from the original tile. Even one outlier can
    # change the exponent range or the cost of the scalar fallback.
    if hi - lo > 9:
        if rows.size <= 131072:
            k = ids.shape[1]
            if k > 64 or (t.shape[1] <= 4 and (2 <= k <= 9 or k >= 24)):
                if hi - lo <= 128:
                    # Cached voting subsets indices without copying the
                    # coordinate tile. Even a few wide rows can pay off.
                    if deferred is not None:
                        same, classes = deferred
                        _write_unanimous(out, at[same], classes)
                        mixed = np.flatnonzero(~same)
                    if mixed is not None:
                        q, ids, at = q[mixed], ids[mixed], at[mixed]
                    return _cached_vote(t, q, ids, y, out, at)
            elif t.shape[1] > 4 and hi - lo <= 1022:
                return _enclose(t, q, ids, y, out, at, rows, hi)
        if mixed is None:
            if not reuse_rows:
                return False
            mixed = range(len(ids))
        # Keep the unanimous answers and reuse the gathered coordinates.
        for j in mixed:
            winner, scores = weighted_selected(rows[j], q[j], y[ids[j]], 2)
            out[at[j]] = (*scores, winner)
        return True
    if mixed is not None:
        rows, q, ids, at = rows[mixed], q[mixed], ids[mixed], at[mixed]
    shift = 53 - lo
    diff = np.ldexp(rows, shift).astype(np.int64)
    diff -= np.ldexp(q[:, None, :], shift).astype(np.int64)
    for i, ds, labels in zip(at, _exact_squares(diff), y[ids].tolist()):
        winner, scores = _lattice_vote(ds, labels)
        out[i] = (*scores, winner)
    return True


def _fp_check():
    """Require nearest-even binary64 and gradual underflow on this thread."""
    half = _EPS * .5
    # Use live operands, including both production and consumption of
    # subnormals. Check scalar and array operations before any screening.
    if (sys.float_info.radix != 2 or sys.float_info.mant_dig != 53
            or sys.float_info.min != _TINY or np.dtype(float).itemsize != 8
            or 1. + half != 1. or 1. + 1.5 * half != 1.0000000000000002
            or (_TINY * .5) * 2. != _TINY):
        raise RuntimeError("Checked KNN requires round-to-nearest and gradual underflow.")
    with np.errstate(under="ignore"):
        ties = 1. + np.array([half, 1.5 * half, 3. * half])
        tiny = np.array([_TINY]) * .5
        if (ties[0] != 1. or ties[1] != 1.0000000000000002
                or ties[2] != 1.0000000000000004 or (tiny * 2.)[0] != _TINY):
            raise RuntimeError("Checked KNN requires round-to-nearest and gradual underflow.")


def _squared_distances(q, t):
    """Direct binary64 differences, then a sum of their squares per pair.

    Keep scratch to at most _DISTANCE_TILE doubles or one feature vector.
    No dot-product identity, implicit distance algorithm or BLAS dispatch.
    Reduction order is immaterial to the bound below. A fused multiply-add
    also satisfies it because it removes one rounding from that term.
    """
    m, d = q.shape
    n = len(t)
    if d == 1:
        squared = np.subtract(q[:, :1], t[:, 0])
        return np.square(squared, out=squared)
    squared = np.empty((m, n))
    # Prefer complete training rows so the output of each tile is contiguous.
    # Separate vector operations avoid a short reduction for every pair.
    # For four coordinates the extra calls only pay off on larger tables.
    separate = d == 2 or (d == 4 and m * n >= 1024)
    pairs = _DISTANCE_TILE if separate else max(1, _DISTANCE_TILE // d)
    cols = min(n, pairs)
    rows = min(m, pairs // cols)
    work = np.empty((rows, cols) if separate else (rows, cols, d))
    for i in range(0, m, rows):
        probes = q[i:i + rows]
        for j in range(0, n, cols):
            points = t[j:j + cols]
            delta = work[:len(probes), :len(points)]
            target = squared[i:i + rows, j:j + cols]
            if separate:
                np.subtract(probes[:, :1], points[:, 0], out=target)
                np.square(target, out=target)
                for axis in range(1, d):
                    np.subtract(probes[:, axis:axis + 1], points[:, axis], out=delta)
                    np.square(delta, out=delta)
                    np.add(target, delta, out=target)
            else:
                np.subtract(probes[:, None, :], points, out=delta)
                np.einsum("ijk,ijk->ij", delta, delta, optimize=False, out=target)
    return squared


def _screen_pool(t, probe, pool, k):
    """Return certified neighbors in a close pool, or request direct search."""
    if len(pool) > 32:
        # No excluded point can tie at zero. The first k exact hits win.
        if (t[pool[:k]] == probe).all():
            return pool[:k]
        if not np.array_equal(t[pool[0]], t[pool[-1]]):
            return None
    rows = t[pool]
    if (rows == rows[0]).all():
        return pool[:k]
    if len(pool) > 32:
        return None
    delta = rows - probe
    direct = np.einsum("ij,ij->i", delta, delta, optimize=False)
    order = direct.argsort(kind="stable")
    a, b = direct[order[k - 1:k + 1]]
    # Same direct-distance bound as _portable.
    bound = 64 * (t.shape[1] + 4) * _EPS
    floor = 64 * (t.shape[1] + 1) * _TINY
    if b - a > bound * b + floor:
        return pool[order[:k]]
    if a == b:
        # Any point outside this band is strictly on its computed side
        # of the cutoff. A common score and identical coordinates inside
        # the band let the stable sort resolve the tie in training order.
        band = np.abs(direct - b) <= bound * direct.max() + floor
        if (direct[band] == b).all() and (rows[band] == rows[order[k]]).all():
            return pool[order[:k]]
    return None


def _screen_neighbors(q, t, k, tt, qq, cap, unresolved):
    """Certify a single tile with binary32 estimates and binary64 refinement."""
    d = t.shape[1]
    peak = cap.max()
    if cap.min() <= 2.**-38 or peak >= 2.**100:
        return None
    # Near the origin, even a small cluster at the minimum norm can
    # leave every query with a wide pool to check a second time.
    if qq.max() <= peak * 2.**-16:
        if np.count_nonzero(tt <= tt.min() + peak * 2.**-15) > 32:
            return None
    # Avoid a speculative pass when a large offset, outlier or many
    # repeated sites make the score error large relative to the spread.
    # Sampling only schedules work. All points still enter the search.
    sample = t[::len(t) // 64]
    delta = sample[1:] - sample[:-1]
    spread = np.einsum("ij,ij->i", delta, delta, optimize=False)
    if np.count_nonzero(spread < .001 * peak) >= 16:
        return None
    if np.count_nonzero(tt[1:128:2] == tt[:128:2]) >= 32:
        return None
    # Consecutive pairs miss shuffled copies and interleaved clusters.
    # Look for crowded squared norms too. On a common sphere, try a
    # partial norm to distinguish dispersed sites from repeated ones.
    step = len(t) // 256
    norms = np.sort(tt[::step])
    if np.count_nonzero(np.diff(norms) < peak * 2.**-15) >= 24:
        if norms[-1] - norms[0] > peak * 2.**-16 or qq.min() < peak * 2.**-16:
            return None
        section = t[::step, :d // 2]
        partial = np.sort(np.einsum("ij,ij->i", section, section, optimize=False))
        if np.count_nonzero(np.diff(partial) < peak * 2.**-15) >= 24:
            return None

    # Subtracting the query norm from every square distance leaves the
    # order unchanged. Bound the absolute error in ||t||^2 - 2 q.t.
    # The sum of absolute terms is <= 2 (||t||^2 + ||q||^2). Each term
    # passes through at most d+4 binary32 roundings, conversions included.
    # The cap bounds the norms up to binary64 rounding. With coordinates
    # below 2**51, even dropping a binary32 subnormal at each conversion
    # costs less than 2**-67 in the sum. Cover both endpoints, the
    # comparison and underflow. Never form inverse weights from estimates.
    points = t.T.astype(np.float32, order="C")
    scores = np.einsum("ik,kj->ij", (-2 * q).astype(np.float32), points, optimize=False)
    scores += tt.astype(np.float32)
    ids, left, right, safe = _boundary(scores, k)
    minimum = scores.min(axis=1)
    if not safe.all() or not np.isfinite(minimum).all():
        return None
    guard = 4 * (d + 5) * 2.**-23 * cap + 2.**-64
    ambiguous = right.astype(float) - left <= guard
    if ambiguous.any():
        pending = None
        # Include equality and round the upper limit outwards. Excluded
        # rows lose to at least k witnesses even under the full error bound.
        for j in np.flatnonzero(ambiguous):
            limit = np.nextafter(np.float32(left[j] + guard[j]), np.float32(np.inf))
            pool = np.flatnonzero(scores[j] <= limit)
            if len(pool) <= k or len(pool) > len(t) // 2:
                return None
            chosen = _screen_pool(t, q[j], pool, k)
            if chosen is not None:
                ids[j, :k] = chosen
                continue
            # Preserve every possible tie in training order for the
            # direct search without rescanning the already certified rows.
            if pending is None:
                pending = np.zeros(len(t), dtype=bool)
            pending[pool] = True
            safe[j] = False
        if pending is not None:
            if unresolved is None or pending.sum() > len(t) // 2:
                return None
            unresolved.append(pending)
    # Isolate possible cancellation for the integer voting grid. This
    # scheduling hint alone never establishes a hit or changes membership.
    near = minimum + qq <= guard
    return ids[:, :k], safe, near, []


def _coarse_boundary(q, t, k, *, info=None, unresolved=None, prepared=None, screen=False):
    """Certify each cutoff separately, including for a mixed query tile."""
    d = t.shape[1]
    if not (8 <= d <= 256 and len(t) >= 4096 and k <= 64 and len(q) >= 4):
        return None
    if prepared is None:
        tt = np.einsum("ij,ij->i", t, t, optimize=False)
        transposed = None
    else:
        tt, transposed = prepared
    qq = np.einsum("ij,ij->i", q, q, optimize=False)
    cap = qq + tt.max()
    if not np.isfinite(cap).all():
        return None
    if screen:
        result = _screen_neighbors(q, t, k, tt, qq, cap, unresolved)
        if result is not None:
            return result
        if len(q) >= 32 and d <= 16:
            transposed = t.T.copy()
    # For d <= 256, the total error in any reduction of d binary64
    # products is <= (d+1) eps sum(abs(products)) + 2 d tiny. This
    # includes subnormal intermediates. For a cross term, twice the
    # absolute-product sum is at most the sum N of the two squared norms.
    # Including two adds, scaling by two, and the two norm reductions
    # bounds the distance error by 8 (d+4) eps N + 16 d tiny. Also
    # N <= 2 cap + 8 d tiny, since cap uses computed norms. The gap
    # guard includes both endpoint errors, downward rounding of the
    # guard, and rounding of the subtraction. Uncertified tiles keep
    # the original direct path, including exact hits and ties.
    if transposed is None:
        estimates = np.einsum("ik,jk->ij", q, t, optimize=False)
    else:
        estimates = np.einsum("ik,kj->ij", q, transposed, optimize=False)
    estimates *= -2.
    estimates += tt
    estimates += qq[:, None]
    idx, a, b, finite = _boundary(estimates, k)
    guard = 128 * (d + 4) * _EPS * cap + 128 * d * _TINY
    # The bound is absolute. Cancellation can give a negative estimate
    # even for a nonzero distance. Require both extrema to be finite.
    minimum = estimates.min(axis=1)
    valid = finite & np.isfinite(minimum)
    hits = []
    safe = valid & (b - a > guard)
    if not safe.all():
        # A row beyond a+guard is strictly farther than at least k rows.
        # Keep equality. Small ambiguous sets can be ranked exactly here,
        # avoiding another scan of every feature of every training row.
        for j in np.flatnonzero(valid & ~safe):
            pool = np.flatnonzero(estimates[j] <= a[j] + guard[j])
            if len(pool) > 32 and len(pool) >= k and np.all(t[pool[:k]] == q[j]):
                # Outside rows cannot tie at zero. These are the first k
                # exact hits in training order, without sorting the pool.
                idx[j, :k] = pool[:k]
                hits.append(j)
                safe[j] = True
                if info is not None:
                    info["hits"] += 1
                continue
            # For negative minima, refine close competitors together
            # using direct distances, even when the pool is small.
            if minimum[j] < 0 or not k <= len(pool) <= 32:
                # Bound the direct pass by the union of all surviving rows.
                # If even one bound is missing, keep the full training set.
                if unresolved is not None:
                    if not unresolved:
                        unresolved.append(np.zeros(len(t), dtype=bool))
                    unresolved[0][pool] = True
                    if len(pool) < k:
                        unresolved[0][:] = True
                continue
            rows = t[pool]
            if np.all(rows == rows[0]):
                # Identical rows tie for every query. flatnonzero preserves order.
                idx[j, :k] = pool[:k]
            else:
                scale = max(nb._coordinate_scale(rows), nb._coordinate_scale(q[j:j + 1]))
                probe = nb._integer_coordinates(q[j], scale)
                def distance(index):
                    point = nb._integer_coordinates(t[index], scale)
                    return sum((x - z)**2 for x, z in zip(point, probe)), index
                idx[j, :k] = nsmallest(k, pool.tolist(), key=distance)
            if info is not None:
                info["exact_search"] += 1
            safe[j] = True
    if unresolved and (not valid.all() or np.count_nonzero(unresolved[0]) >= len(t) // 2):
        unresolved.clear()
    return (idx[:, :k], safe, minimum < 0, hits) if safe.any() or unresolved else None


def _boundary(squared, k):
    """Find both sides of the computed cutoff before certifying membership."""
    m, n = squared.shape
    finite = np.isfinite(squared.max(axis=1))
    min_rows = 16 if n >= 8192 or k == 1 else 8
    if m >= min_rows and n >= 4096 and k <= 64 and m * n <= _TILE and finite.all():
        return _grouped_boundary(squared, k, finite)
    if n < 8192 or k > 64 or not finite.all():
        idx = np.argpartition(squared, (k - 1, k), axis=1)
        r = np.arange(m)
        return idx, squared[r, idx[:, k - 1]], squared[r, idx[:, k]], finite

    # A subset's (k+1)st value is an upper bound on the full (k+1)st
    # value. Scan *all* computed distances and keep equality too. No
    # distributional assumption or claim about exact ranks is made here.
    sample = squared[:, ::n // 1024]
    limits = np.partition(sample, k, axis=1)[:, k]
    idx = np.empty((m, k + 1), dtype=np.intp)
    for i, (row, limit) in enumerate(zip(squared, limits)):
        keep = np.flatnonzero(row <= limit)
        if len(keep) > n // 2:
            idx[i] = np.argpartition(row, k)[:k + 1]
        else:
            idx[i] = keep[np.argpartition(row[keep], k)[:k + 1]]
    nearest = np.take_along_axis(squared, idx, axis=1)
    return idx, nearest[:, :k].max(axis=1), nearest[:, k], finite


def _grouped_boundary(squared, k, finite):
    # Keep the k+1 groups with smallest minima plus every tail element.
    # Each omitted element has k+1 distinct retained witnesses no larger
    # than itself. This preserves both cutoff values with multiplicity.
    # Membership still requires a strict gap or a review of all ties.
    m, n = squared.shape
    # Spread the remainder over the blocks to leave a short tail.
    # The stride is at least 256, so there are always more than k groups.
    blocks = n // (256 if k <= 8 else 512)
    stride, tail = divmod(n, blocks)
    cut = n - tail
    minima = squared[:, :cut].reshape(m, blocks, stride).min(axis=1)
    columns = np.argpartition(minima, k, axis=1)[:, :k + 1]
    groups = (np.arange(blocks) * stride)[:, None] + columns[:, None, :]
    keep = groups.reshape(m, -1)
    if tail:
        keep = np.concatenate((keep, np.broadcast_to(np.arange(cut, n), (m, tail))), axis=1)
    scores = np.take_along_axis(squared, keep, axis=1)
    at = np.argpartition(scores, k, axis=1)[:, :k + 1]
    ids = np.take_along_axis(keep, at, axis=1)
    nearest = np.take_along_axis(scores, at, axis=1)
    return ids, nearest[:, :k].max(axis=1), nearest[:, k], finite


def _weight_sums(squared, labels):
    """Compute class sums and mark rows with verified reciprocal residuals."""
    valid = (squared.min(axis=1) > 2.**-700) & (squared.max(axis=1) < 2.**700)
    pos = np.zeros(len(squared))
    neg = np.zeros(len(squared))
    if valid.any():
        use = slice(None) if valid.all() else np.flatnonzero(valid)
        s = squared[use]
        w = 1. / np.sqrt(s)
        # For admitted s the absolute distance floor is negligible compared
        # with eps*s. Require positive w and verify w**2*s directly rather
        # than assuming a particular reciprocal square-root implementation.
        # Two rounded products and this test imply |w**2*s - 1| <= 12 eps
        # in real arithmetic. Combining with the distance bound below gives
        # relative error < 4(d+6) eps in each positive weight. Adding at most
        # k nonnegative terms keeps each class error < 8(k+d+6) eps times
        # its computed sum. The guard covers both sums and its own rounding.
        valid[use] = np.all((w > 0) & (np.abs((w * w) * s - 1.) <= 8 * _EPS), axis=1)
        y = labels[use]
        pos[use] = (w * y).sum(axis=1)
        neg[use] = (w * (1 - y)).sum(axis=1)
    return valid, pos, neg


def _strict_margin(valid, pos, neg, k, d):
    guard = 64 * (k + d + 4) * _EPS * (pos + neg)
    return valid & (np.abs(pos - neg) > guard), pos > neg


def _margin(squared, labels, d):
    """Certify strict inverse winners only."""
    m, k = squared.shape
    if k + d > _SCREEN_LIMIT:
        return np.zeros(m, dtype=bool), np.zeros(m, dtype=bool)
    return _strict_margin(*_weight_sums(squared, labels), k, d)


def _full_margin(t, y, q, out, info):
    """Skip exact full votes only after a strict label proof for all n rows."""
    n, d = t.shape
    width = max(1, _DISTANCE_TILE // n)
    pending = np.ones(len(q), dtype=bool)
    for i in range(0, len(q), width):
        probes = q[i:i + width]
        # For n > _DISTANCE_TILE, accumulate nonnegative block sums before testing
        # the margin. This is another reduction order over n terms. A zero
        # or an invalid product in *any* block requires a full exact vote.
        for j in range(0, n, _DISTANCE_TILE):
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                squared = _squared_distances(probes, t[j:j + _DISTANCE_TILE])
            labels = np.broadcast_to(y[j:j + _DISTANCE_TILE], squared.shape)
            usable, ones, zeros = _weight_sums(squared, labels)
            if j == 0:
                valid, pos, neg = usable, ones, zeros
            else:
                valid &= usable
                pos += ones
                neg += zeros
            if not valid.any():
                break
        done, winners = _strict_margin(valid, pos, neg, n, d)
        pending[i:i + width] = ~done
        out[i:i + width, 2][done] = winners[done]
        info["margin"] += int(done.sum())
    return np.flatnonzero(pending)


def _count_votes(y, ids, k, at, out):
    for j, ones in zip(at, y[ids].sum(axis=1).tolist()):
        winner, scores = _counts(ones, k)
        out[j] = (*scores, winner)


def _verified_votes(t, y, q, k, ids, at, out, info):
    # Bound the temporary exact lattice per chunk.
    chunk = max(1, _TILE // (k * t.shape[1]))
    for start in range(0, len(ids), chunk):
        part = slice(start, start + chunk)
        reuse_rows = t.shape[1] == 4 and ids[part].size >= 64
        if not _lattice(t, q[part], ids[part], y, out, at[part], reuse_rows):
            for i, sel, z in zip(at[part], ids[part], q[part]):
                winner, scores = weighted_selected(t[sel], z, y[sel], 2)
                out[i] = (*scores, winner)
    info["exact_vote"] += len(ids)


def _refinement_training(t, y, k):
    # After k identical rows, every further copy has k earlier neighbors
    # at exactly the same distance for every query. Sample only to decide
    # whether sorting might pay off, then compare full row bytes. Signed
    # zeros can stay separate. Never change tie order or retained labels.
    n = len(t)
    # On small tables sorting can cost more than ranking when two
    # complete neighborhoods would already occupy most of the table.
    if n < 128 or n < (4 if n < 256 else 2) * k or t.shape[1] > _TILE // 64:
        return t, y, None
    keys = t.view(np.dtype((np.void, t.shape[1] * t.itemsize))).reshape(-1)
    sample = keys[::max(1, n // 63)][:64]
    if n >= 8192:
        # Include adjacent rows as well as spaced rows for periodic data.
        # A few full comparisons cost less than sorting a large table.
        # Preserve every spaced probe. Index zero belongs to both sets.
        probes = keys[1:32].tolist() + sample.tolist()
        distinct = set(probes)
        if len(distinct) == len(probes):
            return t, y, None
        if len(distinct) <= 8:
            keep = np.ones(n, dtype=bool)
            remaining = n
            for key in distinct:
                rows = np.flatnonzero(keys == np.void(key))
                remaining -= len(rows)
                keep[rows[k:]] = False
            if remaining <= k:
                return t[keep], y[keep], keep
    elif len(set(sample.tolist())) == len(sample):
        return t, y, None

    # Limit the temporary sorted row data. Each chunk can discard its
    # own excess copies independently. Consolidate across chunks when
    # the remaining rows fit the same bound.
    width = 2 * _TILE // t.shape[1]
    if width <= k:
        return t, y, None

    def excess(part):
        order = np.argsort(part, kind="stable")
        same = part[order[k:]] == part[order[:-k]]
        return order[k:][same]

    keep = np.ones(n, dtype=bool)
    for start in range(0, n, width):
        drop = excess(keys[start:start + width])
        keep[start + drop] = False
    if keep.all():
        return t, y, None
    if n > width and keep.sum() <= width:
        rows = np.flatnonzero(keep)
        keep[rows[excess(keys[rows])]] = False
    return t[keep], y[keep], keep


def _estimate_table_fits(n, m, d):
    return n * m <= _TILE and (n + m) * d <= _TILE


class _FoldOrder:
    """Reuse estimates within one fold, never a membership or a decision."""

    def __init__(self, *, share_estimates=True):
        self.share_estimates = share_estimates
        self._data = None
        self.setup_seconds = 0.0
        self._attempted = False

    def estimates(self, t, q):
        if not self.share_estimates or not _estimate_table_fits(len(t), len(q), t.shape[1]):
            return None
        if self._data is not None:
            train, query, squared, order = self._data
            if np.array_equal(t, train) and np.array_equal(q, query):
                return squared, order
            return None
        if self._attempted:
            return None
        from time import perf_counter

        self._attempted = True
        start = perf_counter()
        try:
            return self._prepare(t, q)
        except MemoryError:
            # Still verify each separate vote with the ordinary tile budget.
            return None
        finally:
            self.setup_seconds = perf_counter() - start

    def _prepare(self, t, q):
        # Work on private arrays so later changes cannot be attributed
        # to this computation. Both signs of zero give identical squares.
        train, query = t.copy(), q.copy()
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            squared = _squared_distances(query, train)
        if not np.isfinite(squared).all():
            return None
        order = np.argsort(squared, axis=1, kind="stable")
        self._data = train, query, squared, order
        return squared, order


def _frequent_sites(t):
    """Sample for repeated training locations on the short search path."""
    n = len(t)
    # Short blocks reduce aliasing with periodic data. Confirm
    # each occurrence on both axes before removing any copies.
    step = n // 32
    starts = np.arange(step // 2, n - 3, step)
    sample = t[(starts[:, None] + np.arange(4)).ravel()]
    sites = Counter(map(tuple, sample.tolist()))
    return [v for v, freq in sites.most_common(5) if freq >= 8]


def _trim_frequent(t, y, k):
    """Retain the earliest k rows at each frequent sampled location."""
    n = len(t)
    common = _frequent_sites(t)
    if not common:
        return t, y
    keep = np.ones(n, dtype=bool)
    for a, b in common:
        rows = np.flatnonzero((t[:, 0] == a) & (t[:, 1] == b))
        keep[rows[k:]] = False
    if np.count_nonzero(keep) > 15 * n // 16:
        return t, y
    rows = np.flatnonzero(keep)
    return np.take(t, rows, axis=0), y[rows]


def _sample_runs(t, k):
    n = len(t)
    # The samples only schedule the linear scan. A second stride
    # can detect runs interrupted at every point in the first sample.
    for step in (n // 64, n // 61):
        start = step // 2
        a, b = t[start:-k:step], t[start + k::step]
        if np.count_nonzero((a[:, 0] == b[:, 0]) & (a[:, 1] == b[:, 1])) >= 12:
            return True
    return False


def _trim_runs(t, y, k):
    """Keep the first k copies of each consecutive run, in original order."""
    if not _sample_runs(t, k):
        return t, y
    n = len(t)
    # Equal run numbers k positions apart prove that every intervening
    # row is identical. Matching just the two endpoints is insufficient.
    change = (t[1:, 0] != t[:-1, 0]) | (t[1:, 1] != t[:-1, 1])
    runs = np.empty(n, np.int32)
    runs[0] = 0
    np.cumsum(change, dtype=np.int32, out=runs[1:])
    keep = np.ones(n, dtype=bool)
    keep[k:] = runs[k:] != runs[:-k]
    if np.count_nonzero(keep) > 3 * n // 4:
        return t, y
    return t[keep], y[keep]


def _coarse_pool(t, q, mask, k, bound, floor):
    """Preserve ordered survivors, avoiding large training copies when possible."""
    if t.size <= _TILE:
        return mask, None
    rows = np.flatnonzero(mask)
    if rows[-1] - rows[0] + 1 == len(rows):
        return slice(rows[0], rows[-1] + 1), None
    d = t.shape[1]
    if len(rows) * d <= 2 * _TILE:
        return rows, None

    def survivors(squared):
        # Every discarded point has k strictly closer witnesses for
        # every probe under the direct bound used below. Keep equality.
        at = np.partition(squared, k - 1, axis=1)[:, k - 1, None]
        return (squared - at <= bound * squared + floor).any(axis=0)

    # A sample schedules the gather only. Broad ties rarely benefit from
    # a blocked pass. Exclusions require the full direct comparison.
    step = max(1, len(rows) // max(32, 4 * k))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        sample = _squared_distances(q, t[rows[::step]])
        if not np.isfinite(sample).all() or survivors(sample).sum() * 2 >= sample.shape[1]:
            return rows, None
        width = _TILE // d
        squared = np.empty((len(q), len(rows)))
        for start in range(0, len(rows), width):
            block = slice(start, start + width)
            squared[:, block] = _squared_distances(q, t[rows[block]])
        if np.isfinite(squared).all():
            keep = survivors(squared)
            if keep.sum() * 2 < len(rows):
                return rows[keep], squared[:, keep]
        return rows, squared


def _portable(t, y, q, k, weighted, out, info, labels_only, fold_order=None, *,
              _direct=False, _distances=None, _refine=None, _short=False, _shortened=False):
    n, d = t.shape
    if _short and len(q) >= 4:
        t, y = _trim_runs(t, y, k)
        if len(t) == n:
            t, y = _trim_frequent(t, y, k)
        if len(t) != n:
            info["duplicate_rows_removed"] = n - len(t)
            n = len(t)
    # For uniformly tiny coordinates one exact common scale avoids
    # recomputing bounds for each query. Every nonzero coordinate difference
    # is at least 2**-1074. Scaled squares stay normal and finite.
    if _short or _refine is not None:
        peak = float(np.max(np.abs(q)))
        if peak <= 2.**-500 and (np.abs(t[::max(1, n // 8)]) < 2.**-100).all(axis=1).any():
            # Keep distant probes on the centered comparison below.
            if peak * 2.**-32 <= max(t.max(), -t.min()) < 2.**-100:
                t, q = t * 2.**600, q * 2.**600
    if k == n:
        if weighted and k > 1:
            if labels_only and k + d <= _SCREEN_LIMIT:
                positions = _full_margin(t, y, q, out, info)
            else:
                positions = np.arange(len(q))
            if len(positions):
                _all(t, y, q, out, positions, info)
        else:
            winner, scores = _selected(None, y, None, n, False)
            out[:] = (*scores, winner)
        return

    if d > _SCREEN_LIMIT:
        _rank(t, y, q, k, weighted, out, np.arange(len(q)), info)
        return
    # Write D for an exact square distance and S for its finite estimate.
    # Under nearest-even, u = eps/2. A rounded subtraction contributes two
    # factors (1 +/- u) to its square, multiplication one, and a reduction
    # of d nonnegative terms at most d. A subnormal difference or sum is
    # exact on the binary64 grid. Allow one _TINY per underflowing product.
    # As d <= 2**24, (1+u)**(d+3) - 1 <= (d+3)*eps. Hence
    #   |D-S| <= (d+3)*eps*D + 2*d*_TINY
    #         <= 2*(d+3)*eps*S + 4*d*_TINY.
    # Upper and lower endpoints are increasing in S. Comparing the last
    # included and first excluded estimates therefore suffices. The guard
    # dominates both endpoint errors plus rounding in the comparison.
    # Partial neighborhoods above the two-coordinate index capacity
    # benefit from smaller distance and selection tiles on large fits.
    large = d == 2 and n >= 8192 and k > 64
    width = max(1, min(24 if large else 64, _TILE // n))
    estimates = None if fold_order is None else fold_order.estimates(t, q)
    screen = (8 <= d <= 32 and k <= 8 and 16 <= len(q) <= width
              and n >= 4096 and t.size <= _TILE)
    if screen and estimates is None and not _direct and (q[1:] == q[0]).all():
        # One identical batch needs just one vote. Keep shared fold
        # estimates and direct retries on their original paths.
        _portable(t, y, q[:1], k, weighted, out[:1], info, labels_only)
        out[1:] = out[0]
        info["reused"] += len(q) - 1
        return
    prepared = None
    if (not screen and estimates is None and not _direct and n >= 4096 and t.size <= _TILE
            and k <= 64 and 8 <= d <= 32 and len(q) >= (32 if d <= 16 else 128)):
        # The copy and training norms belong only to this vote. Keep
        # explicit binary64 reductions under the same coarse error bound.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            prepared = np.einsum("ij,ij->i", t, t, optimize=False), t.T.copy()
    recent = {} if large and len(q) > width else None
    memo = [] if _short or _refine is not None else None
    reduced = {} if _short and len(q) > width else None
    training = None
    bound = 64 * (d + 4) * _EPS
    floor = 64 * (d + 1) * _TINY
    for i in range(0, len(q), width):
        qq = q[i:i + width]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            unresolved_pool = []
            coarse = None if _direct or estimates is not None else _coarse_boundary(
                qq, t, k, info=info, unresolved=unresolved_pool, prepared=prepared, screen=screen)
            if coarse is not None:
                idx, safe, negative, hits = coarse
            elif estimates is None:
                squared = (_squared_distances(qq, t) if _distances is None
                           else _distances[i:i + len(qq)])
                idx, a, b, finite = _boundary(squared, k)
            else:
                squared, idx = (v[i:i + width] for v in estimates)
                rows = np.arange(len(qq))
                a, b = squared[rows, idx[:, k - 1]], squared[rows, idx[:, k]]
                finite = True
            if coarse is None:
                safe = finite & (b - a > bound * b + floor)
        if coarse is not None and hits and weighted and k > 1:
            # All k points match exactly. Counting their labels keeps
            # these rows out of the integer grid for unrelated votes.
            _count_votes(y, idx[hits], k, i + np.asarray(hits), out)
            pending = safe.copy()
            pending[hits] = False
            good = np.flatnonzero(pending)
        else:
            good = np.flatnonzero(safe)
        if len(good):
            ids = idx[good, :k]
            if weighted and k > 1:
                if labels_only:
                    if coarse is not None:
                        # _margin needs direct distances, never norm differences.
                        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                            delta = qq[good, None, :] - t[ids]
                            selected = np.einsum("ijk,ijk->ij", delta, delta, optimize=False)
                    else:
                        selected = squared[good[:, None], ids]
                    done, winners = _margin(selected, y[ids], d)
                    out[i + good[done], 2] = winners[done]
                    info["margin"] += int(done.sum())
                    good, ids = good[~done], ids[~done]
                if len(good):
                    if coarse is not None:
                        # Keep newly certified rows from forcing the rest
                        # of the batch off the common integer grid.
                        split = negative[good]
                        if split.any() and not split.all():
                            rows = good[split]
                            _verified_votes(t, y, qq[rows], k, ids[split], i + rows, out, info)
                            good, ids = good[~split], ids[~split]
                    _verified_votes(t, y, qq[good], k, ids, i + good, out, info)
            else:
                _count_votes(y, ids, k, i + good, out)
        if coarse is not None:
            # Only unresolved rows need direct distances. A direct call
            # cannot re-enter this branch. Never infer hits from a dot product.
            if not safe.all():
                uncertain = np.flatnonzero(~safe)
                resolved = np.empty((len(uncertain), 3))
                # For each unresolved query, excluded rows are strictly
                # farther than its kth neighbor. Boolean indexing preserves
                # training order, including exact cutoff ties.
                points, classes, distances = t, y, None
                probes = qq[uncertain]
                if unresolved_pool:
                    mask, distances = _coarse_pool(t, probes, unresolved_pool[0], k, bound, floor)
                    points, classes = t[mask], y[mask]
                _portable(points, classes, probes, k, weighted, resolved, info,
                          labels_only, _direct=True, _distances=distances)
                out[i + uncertain] = resolved
            continue
        # Squared distances can underflow to zero. Check coordinates and
        # take exact hits in training order, treating both signs of zero alike.
        for j in np.flatnonzero((~safe) & (a == 0)):
            if _short:
                hits = np.flatnonzero((t[:, 0] == qq[j, 0]) & (t[:, 1] == qq[j, 1]))
            else:
                possible = np.flatnonzero(squared[j] == 0)
                hits = possible[np.all(t[possible] == qq[j], axis=1)]
            if len(hits) >= k:
                winner, scores = _selected(None, y[hits[:k]], None, k, False)
                out[i + j] = (*scores, winner)
                safe[j] = True
                info["hits"] += 1
        unresolved = i + np.flatnonzero(~safe)
        if not len(unresolved):
            continue
        if large:
            # Constant-coordinate queries can have provably equal
            # distances even in a tile containing other probes.
            diagonal = q[unresolved, 0] == q[unresolved, 1]
            if diagonal.any() and _equal_distances(t, y, q, k, out, unresolved[diagonal], info):
                unresolved = unresolved[~diagonal]
                if not len(unresolved):
                    continue
        if _short:
            # Distinct probes on the full 2D table. Use the original
            # cutoff before sorting duplicates. Every pool keeps ties
            # in training order, so its first k copies still suffice.
            groups = _rank_pools(t, q, k, unresolved, (squared, a, i, None),
                                 keep_large=True, memo=memo, reduced=reduced)
            full = groups.pop(None, ())
            info["exact_search"] += len(unresolved) - len(full)
            _rank_groups(t, y, q, k, weighted, out, groups, info, refine=True, reduced=reduced)
            if not len(full):
                continue
            unresolved = np.asarray(full)
        if training is None:
            training = _refinement_training(t, y, k) if _refine is None else _refine(t)
        if recent is None:
            _rank(*training[:2], q, k, weighted, out, unresolved, info,
                  direct=(squared, a, i, training[2]), memo=memo if _refine is not None else None,
                  shortened=_shortened, coarse_pool=_direct)
            continue

        # The old box and dense windows were at most 32 and 64 rows.
        # Retain the last 64 different unresolved probes across tile
        # boundaries. Copy only after the first occurrence is resolved.
        unique, copies = [], []
        for row in unresolved:
            key = q[row].tobytes()
            first = recent.pop(key, None)
            if first is None:
                if len(recent) == 64:
                    del recent[next(iter(recent))]
                first = row
                unique.append(row)
            else:
                copies.append((row, first))
            recent[key] = first
        if unique:
            _rank(*training[:2], q, k, weighted, out, np.asarray(unique), info)
        for row, first in copies:
            out[row] = out[first]
        info["reused"] += len(copies)


def _short_search(t, y, q, k, weighted, out, info, labels_only, pending, index, *, owner=None):
    """Rank distinct unresolved probes once, including on a warm index."""
    def rank(probes, result):
        if index is None:
            return _portable(t, y, probes, k, weighted, result, info, labels_only, _short=True)
        return index(t, y, probes, k, weighted, result, info, labels_only, short=True, owner=owner)

    if len(q) == 1:
        return rank(q, out)

    def solve(ids):
        part = np.empty((len(ids), 3))
        rank(q[ids], part)
        out[ids] = part

    ids = np.arange(len(q)) if pending is None else np.asarray(pending)
    # Both signs of zero give the same distances. Normalize just the
    # comparison keys, leaving the actual first probe intact.
    if _reuse(np.where(q == 0, 0., q), ids, out, info, solve):
        return
    if pending is None:
        rank(q, out)
    else:
        solve(ids)


def _short_blocks(t, y, q, k, weighted, out, info, labels_only):
    """Bound retries when a long prediction cannot acquire a usable index."""
    for start in range(0, len(q), 32):
        rows = slice(start, start + 32)
        _short_search(t, y, q[rows], k, weighted, out[rows], info, labels_only, None, None)


def vote(train, encoded_y, query, k, weights, backend, *, labels_only=False, index=None,
         fold_order=None, fitted_head=None):
    """Return strict winners, both scores unless labels_only, and the actual route."""
    _fp_check()
    if (type(backend) is not str or backend != "portable"
            or weights is not None and (type(weights) is not str
                                       or weights not in ("uniform", "distance"))):
        raise ValueError("Unsupported checked KNN options.")
    if (any(type(a) not in (np.ndarray, np.memmap) for a in (train, encoded_y, query))
            or train.ndim != 2 or query.ndim != 2 or not len(query)
            or not train.shape[1] or query.shape[1] != train.shape[1]
            or any(a.dtype.kind != 'f' or a.dtype.itemsize > 8 for a in (train, query))
            or encoded_y.dtype.kind not in 'iu' or encoded_y.shape != (len(train),)
            or isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or not 1 <= int(k) <= len(train)):
        raise ValueError("Invalid checked KNN geometry or neighbor count.")
    k = int(k)
    t, q = (np.require(a, dtype=np.float64, requirements=['C', 'A', 'E'])
            for a in (train, query))
    y = np.require(encoded_y, dtype=np.int64, requirements=['C', 'A', 'E'])
    if not (np.isfinite(t).all() and np.isfinite(q).all() and 0 <= y.min() and y.max() <= 1):
        raise ValueError("Checked KNN requires finite coordinates and binary labels.")
    weighted = weights == "distance"
    info = dict(backend=backend, route="portable", reason=None, exact_search=0,
                exact_vote=0, reduced=0, cancelled=0, margin=0, hits=0, reused=0, equal_distance=0)
    out = np.empty((len(q), 3))
    search = _portable
    pending = None
    short = False
    owner = None
    if (index is None and fitted_head is not None and t.shape[1] == 2 and k <= 64
            and (4096 <= len(t) < 8192 or 65536 < len(t) <= 131072)
            and (fold_order is None or not fold_order.share_estimates or len(t) * len(q) > _TILE)):
        from ._checked_index import HitCounts, batch_index, compact_training, eligible_batch

        try:
            compact = compact_training(t, y, k, query=q, weighted=weighted,
                                       head=fitted_head if fold_order is None else None)
        except MemoryError:
            compact = None
        if type(compact) is HitCounts:
            # No query-specific selection becomes a cached training subset.
            pending = []
            for j, hit in enumerate(compact.votes):
                if hit is None:
                    pending.append(j)
                    continue
                winner, scores = _counts(*hit)
                out[j] = (*scores, winner)
            info["hits"] = len(q) - len(pending)
            if not pending:
                return out[:, 2].astype(np.intp), None if labels_only else out[:, :2].copy(), info
        elif compact is not None:
            info["duplicate_rows_removed"] = len(t) - len(compact[0])
            t, y = compact
            fold_order = None
        elif eligible_batch(len(t), 2, len(q), k, reuse=True):
            regular = eligible_batch(len(t), 2, len(q), k)
            index = batch_index(fitted_head, t, fold_order, build=regular, query=q)
            # Only a regular public batch can replace a stale snapshot.
            if fold_order is None and regular:
                owner = fitted_head
        # Group distinct probes before an upper search when they fit
        # in one block, including when optional setup failed.
        short = fold_order is None and len(t) > 65536 and len(q) <= 32
    if index is not None:
        from ._checked_index import Boxes

        if type(index) is Boxes:
            search = index
    if short:
        _short_search(t, y, q, k, weighted, out, info, labels_only, pending, index, owner=owner)
    elif owner is not None and index is not None:
        index(t, y, q, k, weighted, out, info, labels_only, owner=owner)
    elif owner is not None and len(t) > 65536:
        _short_blocks(t, y, q, k, weighted, out, info, labels_only)
    elif fold_order is None or search is not _portable:
        search(t, y, q, k, weighted, out, info, labels_only)
    else:
        _portable(t, y, q, k, weighted, out, info, labels_only, fold_order)
    return out[:, 2].astype(np.intp), None if labels_only else out[:, :2].copy(), info
