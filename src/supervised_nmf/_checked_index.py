"""Conservative box pruning for large two-coordinate portable searches."""

from dataclasses import dataclass
from math import isqrt
from weakref import WeakKeyDictionary

import numpy as np

from . import _checked_math as cm
from ._knn_execution import _class_field


# A fitted head owns neither a deferred index nor a reference to this table.
# The values contain no references back to their keys.
_deferred = WeakKeyDictionary()


def _identity_key(head):
    # Inspect the declarations without binding descriptors on the class.
    return (_class_field(type(head), "__eq__") is object.__eq__
            and _class_field(type(head), "__hash__") is object.__hash__)


@dataclass(frozen=True)
class _RetainedRows:
    geometry: bytes
    positions: bytes
    k: int


def eligible_batch(n, d, m, k, *, reuse=False):
    return d == 2 and k <= 64 and (
        4096 <= n < 8192 and m >= (32 if reuse else 80)
        or 65536 < n <= 131072 and m >= (1 if reuse else 28))


# Read native float64 coordinate pairs as tuples so dictionary keys
# use the same numeric equality as the scans, including signed zeros.
_SITE = np.dtype("f8,f8")


def _sample(t, positions=None):
    # Both spaced and adjacent probes matter for periodic data.
    keys = t.view(_SITE).reshape(-1)
    if positions is not None:
        return (keys[positions[::len(positions) // 63]].tolist()
                + keys[positions[1:32]].tolist())
    return keys[::len(t) // 63].tolist() + keys[1:32].tolist()


def _matches(t, key):
    a, b = key
    return np.flatnonzero((t[:, 0] == a) & (t[:, 1] == b))


def _frequent(t, positions=None):
    probes = _sample(t, positions)
    return (key for key in set(probes) if probes.count(key) >= 5)


def _retain(t, k, sample, minimum, known=None):
    keep = None
    for key in sample:
        # Both signs of zero give identical distances. Every discarded
        # row ties at least k earlier rows for every possible query.
        rows = known[key] if known and key in known else _matches(t, key)
        if len(rows) >= minimum:
            if keep is None:
                keep = np.ones(len(t), dtype=bool)
            keep[rows[k:]] = False
    return keep


@dataclass(frozen=True)
class HitCounts:
    votes: list[tuple[int, int] | None]


def _site_codes(t):
    # Drop the sign bits so both zeros agree. Rotate the second word by
    # half its width to distinguish common diagonal and transposed pairs.
    # Collisions only add candidates. Both coordinates are checked below.
    bits = t.view(np.uint64)
    x, y = bits[:, 0] << 1, bits[:, 1] << 1
    return x ^ (y << 32) ^ (y >> 32)


def _group_positions(t, missing, sample, k, minimum, known):
    """Keep at least the first k copies of each site, or all if fewer."""
    for axis in (0, 1):
        values = [key[axis] for key in missing]
        lo, hi = min(values), max(values)
        if not any(lo <= key[axis] <= hi for key in sample):
            column = t[:, axis]
            mask = (column >= lo) & (column <= hi)
            break
    else:
        # With few sites ordinary compaction is already cheap.
        if len(sample) <= 8:
            return None
        # Nearby nonmatches are common. One complete comparison can
        # reject the shortcut before forming codes for the whole table.
        key = missing[0]
        rows = known[key] = _matches(t, key)
        if len(rows) < minimum:
            return None
        if len(missing) == 1:
            return rows[:k]
        codes = _site_codes(np.asarray(missing))
        mask = np.isin(_site_codes(t), codes, kind="sort")
    positions = np.flatnonzero(mask)
    # A cold batch can have up to 27 queries. Even in a shorter batch
    # a cluster of this size can make a later miss expensive.
    if len(positions) > len(t) // 27:
        # An unsampled cluster can dominate the candidate rows. As in
        # ordinary compaction, only a complete equality check removes
        # copies. Keep the full result in case any query needs fallback.
        for key in _frequent(t, positions):
            if key not in known:
                known[key] = _matches(t, key)
            mask[known[key][k:]] = False
        positions = np.flatnonzero(mask)
        remaining = [key for key in missing if key not in known]
        budget = max(1, len(sample) // 2)
        if len(positions) * len(remaining) > len(t) * budget:
            return None
        # Avoid gathering a large subset for a few final comparisons.
        if len(positions) > len(t) // 8 and len(remaining) <= min(4, budget):
            for key in remaining:
                rows = known[key] = _matches(t, key)
                if len(rows) < minimum:
                    return None
    # Even if too few rows remain to settle every site, a small
    # subset can settle some votes without another full scan.
    if not len(positions):
        return None
    return positions


def _cold_hits(t, y, q, k, sample, known, weighted):
    """Keep votes determined by exact hits in this batch."""
    keys = q.view(_SITE).reshape(-1).tolist()
    counts = dict.fromkeys(keys)
    # An unsampled site can be a rare exact hit. Try these sites first
    # so a true miss can stop the shortcut before other full scans.
    missing = counts.keys() - sample
    # Bound speculation relative to the cost of ordinary compaction.
    # For larger groups try a wider prefix, then filter all sites together.
    limited = len(missing) > min(4, max(1, len(sample) // 2))
    first = t[:len(t) // 8 if limited else 4096]
    order = sorted(counts, key=sample.__contains__) if missing else counts
    positions = subset = None
    failed = False
    minimum = 1 if weighted else k
    for key in order:
        grouped = limited and key in missing
        if failed and not grouped:
            break
        if not grouped or positions is None:
            rows = _matches(first, key)
            if len(rows) >= k:
                counts[key] = int(y[rows[:k]].sum()), k
                continue
            if grouped:
                pending = [site for site in counts if site in missing and counts[site] is None]
                positions = _group_positions(t, pending, sample, k, minimum, known)
                if positions is None:
                    failed = True
                    break
        if key not in known:
            if grouped:
                if subset is None:
                    subset = t[positions]
                # Only sites already in known could have lost copies.
                # This list is complete and can serve ordinary compaction.
                known[key] = positions[_matches(subset, key)]
            else:
                known[key] = _matches(t, key)
        # Inverse weights exclude all nonhits once there is an exact
        # match. Uniform weighting needs the full neighborhood.
        rows = known[key][:k]
        if len(rows) < minimum:
            failed = True
            # After a miss finish only a small group. Across all its
            # sites this costs at most one table of row comparisons.
            if grouped and len(positions) * len(pending) <= len(t):
                continue
            break
        counts[key] = int(y[rows].sum()), len(rows)
    if failed:
        # A group check can locate a site before its turn in the loop.
        for key, rows in known.items():
            if key in counts and counts[key] is None and len(rows) >= minimum:
                rows = rows[:k]
                counts[key] = int(y[rows].sum()), len(rows)
    return HitCounts([counts[key] for key in keys])


def compact_training(t, y, k, *, head=None, query=None, weighted=False):
    """Return exact hit counts, a reduced training pair or no shortcut."""
    sample = set(_sample(t))
    remember = False
    known = hits = None
    if len(t) > 65536:
        queries = 0 if query is None else len(query)
        if len(sample) > 48:
            return None
        # Many full comparisons can dominate a short follow-up call.
        # Retained positions keep the ordinary batch threshold.
        # Labels come from this vote, and a larger k needs a fresh selection.
        if (head is not None and eligible_batch(len(t), 2, queries, k, reuse=True)
                and _identity_key(head)):
            saved = _deferred.get(head)
            # A stale index must not prevent compaction of the live rows.
            if saved is not None and _same_geometry(t, saved):
                if type(saved) is Boxes:
                    return None
                if k <= saved.k:
                    rows = np.frombuffer(saved.positions, np.int32)
                    return t[rows], y[rows]
            else:
                remember = eligible_batch(len(t), 2, queries, k)
        # Before many full comparisons, check a second spacing. Both
        # strides can share a factor with the data period, so also
        # extend the adjacent sample past the 48-site limit.
        if len(sample) > 8:
            keys = t.view(_SITE).reshape(-1)
            sample.update(keys[::len(t) // 257].tolist())
            sample.update(keys[32:64].tolist())
            if len(sample) > 48:
                return None
        if queries and not eligible_batch(len(t), 2, queries, k):
            known = {}
            hits = _cold_hits(t, y, query, k, sample, known, weighted)
            if None not in hits.votes:
                return hits
    elif len(sample) > 8:
        return None
    if known:
        sample.update(known)
    keep = _retain(t, k, sample, k + 1, known)
    if known is not None and keep is not None and np.count_nonzero(keep) > len(t) // 27:
        # A miss can precede a large cluster skipped by both original
        # strides. Sample the survivors once, in their own row order.
        for key in _frequent(t, np.flatnonzero(keep)):
            if key not in sample:
                keep[_matches(t, key)[k:]] = False
    if keep is not None and np.count_nonzero(keep) < len(t) // 8:
        if remember:
            rows = np.flatnonzero(keep).astype(np.int32)
            snapshot = _RetainedRows(t.tobytes(), rows.tobytes(), k)
            if _deferred.get(head) is saved:
                _deferred[head] = snapshot
            return t[rows], y[rows]
        return t[keep], y[keep]
    if head is not None and hits is not None and any(hits.votes):
        return hits
    return None


class _FullScan:
    """Keep preparation of a dense upper-band fallback local to one vote."""

    def __init__(self, t, y, k, *, multiple=False):
        self.t, self.y, self.k = t, y, k
        self.started = False
        self.training = None
        self.multiple = multiple
        self.recent = None

    def _reduce(self):
        # A large cluster among otherwise sparse sites can defeat the box
        # bound. Reduce it only for rejected probes. Other probes still
        # have the original index. Full comparisons decide every removal.
        keep = _retain(self.t, self.k, _frequent(self.t), len(self.t) // 32)
        if keep is not None:
            self.t, self.y = self.t[keep], self.y[keep]

    def _refine(self, points):
        if self.training is None:
            self.training = cm._refinement_training(self.t, self.y, self.k)
        if points is self.t:
            return self.training
        # An exact common power-of-two scaling preserves duplicate rows.
        # Apply the same mask in the units of this block's probes.
        _, labels, keep = self.training
        return (points if keep is None else points[keep]), labels, keep

    def __call__(self, q, weighted, out, info, labels_only):
        if not self.started:
            self.started = True
            if self.multiple:
                self.recent = {}
            try:
                self._reduce()
            except MemoryError:
                pass
        if self.recent is None:
            return self._scan(q, weighted, out, info, labels_only)

        # Each probe is already distinct within this block. Across blocks
        # the training set, labels, k and output mode are fixed for one vote.
        recent = self.recent
        fields = 2 if labels_only else slice(None)
        missing, keys = [], []
        for i, probe in enumerate(q):
            key = probe.tobytes()
            saved = recent.get(key)
            if saved is None:
                missing.append(i)
                keys.append(key)
            else:
                out[i, fields] = saved
        if len(missing) == len(q):
            self._scan(q, weighted, out, info, labels_only)
        else:
            info["reused"] += len(q) - len(missing)
            # Compact only within the original distance tiles. Shifting
            # probes into the next tile can mix disjoint candidate pools
            # and push a small integer batch over its work limit.
            width = min(64, cm._TILE // len(self.t))
            tiles = {}
            for i in missing:
                tiles.setdefault(i // width, []).append(i)
            for tile, rows in tiles.items():
                size = min(width, len(q) - tile * width)
                part = np.empty((len(rows), 3))
                self._scan(q[rows], weighted, part, info, labels_only,
                           shortened=size >= 4 and len(rows) < size)
                out[rows, fields] = part[:, fields]

        # Store completed answers independently of reusable output buffers.
        for i, key in zip(missing, keys):
            if len(recent) == 64:
                recent.pop(next(iter(recent)))
            recent[key] = out[i, fields].copy()

    def _scan(self, q, weighted, out, info, labels_only, *, shortened=False):
        cm._portable(self.t, self.y, q, self.k, weighted, out, info, labels_only,
                     _refine=self._refine, _shortened=shortened)


def _small_pool(t, y, q, k, weighted, out, probes, info, labels_only):
    """Try an exact grid on the retained rows, once per distinct query."""
    def resolve(rows):
        if cm._compact_vote(t, y, q, k, weighted, out, rows, info):
            info["exact_search"] += len(rows)
        else:
            part = np.empty((len(rows), 3))
            cm._portable(t, y, q[rows], k, weighted, part, info, labels_only)
            out[rows] = part

    if not cm._reuse(q, probes, out, info, resolve):
        resolve(probes)


def _early_batch(t, q):
    """Estimate whether a borderline prediction batch can repay setup."""
    if len(t) < 8192:
        if len(q) < 64:
            return False
    elif (len(q) < 24 or len(set(q.view(_SITE).ravel().tolist())) < 24
          or cm._sample_runs(t, 1) or cm._frequent_sites(t)):
        # Look for adjacent copies and for frequent scattered locations.
        # Preserve the short scan when it can trim large duplicate groups.
        return False

    # An index helps little when the training points are nearly equidistant
    # from a probe. Compare the sampled spread with the squared diagonal of
    # the sample and the distance rounding guard. This only schedules work.
    step = len(t) // 32
    sample = t[step // 2::step]
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        dx = q[:, :1] - sample[:, 0]
        dy = q[:, 1:] - sample[:, 1]
        d = dx * dx + dy * dy
        low, high = d.min(axis=1), d.max(axis=1)
        diagonal = np.ptp(sample[:, 0]) ** 2 + np.ptp(sample[:, 1]) ** 2
        useful = (high - low > diagonal / 8) & separated(low, high)
    return np.count_nonzero(useful) * 2 >= len(q)


def _same_geometry(t, saved):
    return np.array_equal(t.view(np.uint64).ravel(), np.frombuffer(saved.geometry, np.uint64))


def _refresh(head, t, saved):
    """Replace a stale snapshot only after a complete build."""
    try:
        replacement = Boxes.build(t)
        if (replacement is not None and replacement.matches(t)
                and _identity_key(head) and _deferred.get(head) is saved):
            _deferred[head] = replacement
            return replacement
    except MemoryError:
        pass
    return None


def batch_index(head, t, fold_order, *, build, query=None):
    """Use the original verified head even when a grid copies it to change k."""
    # Only identity keys. Avoid invoking custom comparisons or hashes.
    if not _identity_key(head):
        return None
    from time import perf_counter

    start = None
    try:
        index = _deferred.get(head)
        if (type(index) is _RetainedRows and fold_order is None and build
                and query is not None and not _same_geometry(t, index)):
            return _refresh(head, t, index)
        if index is None and (build or (fold_order is None and query is not None
                                        and _early_batch(t, query))):
            if fold_order is not None:
                start = perf_counter()
            index = Boxes.build(t)
            if index is not None:
                # Concurrent builders can publish only complete immutable
                # geometry. Every use checks all coordinates against t.
                index = _deferred.setdefault(head, index)
        return index if type(index) is Boxes else None
    except MemoryError:
        # Optional setup only. The full checked vote has its own tile budget.
        return None
    finally:
        if start is not None:
            fold_order.setup_seconds += perf_counter() - start


def separated(a, b):
    """Certify D(a) < D(b) using the portable d=2 squared-distance guard."""
    return b - a > (64 * 6 * cm._EPS) * b + 64 * 3 * cm._TINY


def axis_squares(z, lo, hi):
    # Nearest and farthest endpoint differences. Inside the closed interval
    # the nearest distance is zero. Each nonzero difference is one rounded
    # subtraction, just as for an ordinary distance between stored points.
    u, v = z - lo, hi - z
    near = np.minimum(u, v)
    np.minimum(near, 0., out=near)
    far = np.maximum(u, v)
    return np.square(near, out=near), np.square(far, out=far)


def squared(points, ids, q):
    x = points[ids, 0] - q[:, :1]
    y = points[ids, 1] - q[:, 1:]
    np.square(x, out=x)
    np.square(y, out=y)
    return np.add(x, y, out=x)


@dataclass(frozen=True, slots=True)
class Boxes:
    """Only immutable bytes and scalars survive construction. No label cache."""
    leaf: int
    geometry: bytes
    order: bytes
    bounds: bytes

    @classmethod
    def build(cls, train):
        cm._fp_check()
        n = len(train)
        leaf = 32 if n < 8192 else 64
        if (train.shape != (n, 2) or not 4096 <= n <= 131072
                or train.dtype.kind != 'f' or train.dtype.itemsize > 8):
            return None
        geometry = np.asarray(train, dtype=np.float64).tobytes()
        t = np.frombuffer(geometry, np.float64).reshape(-1, 2)
        if not np.isfinite(t).all():
            return None

        # Stripes start on cell boundaries. The last stripe and last cell
        # may be short. Sorting affects cell shape only, never tie breaking.
        stripe = isqrt(n // leaf) * leaf
        ids = np.argsort(t[:, 0])
        cut = n - n % stripe
        rows = ids[:cut].reshape(-1, stripe)
        positions = np.argsort(t[rows, 1], axis=1)
        positions += np.arange(0, cut, stripe)[:, None]
        rows[:] = ids[positions]
        del positions
        ids[cut:] = ids[cut:][np.argsort(t[ids[cut:], 1])]
        starts = np.arange(0, n, leaf)
        # Every cell lies within one y-sorted stripe, including the tail.
        ends = np.minimum(starts + leaf, n) - 1
        x = t[ids, 0]
        edges = (np.minimum.reduceat(x, starts), np.maximum.reduceat(x, starts),
                 t[ids[starts], 1], t[ids[ends], 1])
        del x
        order = np.full(len(starts) * leaf, -1, dtype=np.int32)
        order[:n] = ids
        return cls(leaf, geometry, order.tobytes(), np.asarray(edges).tobytes())

    def __reduce__(self):
        # Restore order and bounds from one source of truth on load.
        return Boxes.build, (self.points(),)

    def points(self):
        return np.frombuffer(self.geometry, np.float64).reshape(-1, 2)

    def matches(self, t):
        # Full equality, not a hash or object identity. The vote boundary
        # has already converted to ordinary contiguous native float64.
        return np.array_equal(t.view(np.uint64), self.points().view(np.uint64))

    def _eligible(self, n, counts):
        # Keep the same density and padded distance budgets for every row.
        limit = min(n // 3, cm._TILE // (2 * len(counts))) // self.leaf
        return (counts > 0) & (counts <= limit)

    def _cells(self, t, q, k):
        n, m = len(t), len(q)
        leaf = self.leaf
        cells = (n + leaf - 1) // leaf
        if k > 64 or m * max(cells, 2 * leaf) > cm._TILE:
            return None, None, "size"
        l, r, b, u = np.frombuffer(self.bounds, np.float64).reshape(4, cells)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            near, far = axis_squares(q[:, :1], l, r)
            low, high = axis_squares(q[:, 1:], b, u)
            near += low
            far += high
            finite = np.isfinite(far)
            unsafe = None
            if not finite.all():
                if n <= 65536:
                    return None, None, "nonfinite"
                # A remote probe can overflow the bounds even if its
                # neighbors in the same block can still use the index.
                unsafe = ~finite.all(axis=1)

            # For 33..64 neighbors in 32-row cells, the second smallest
            # far bound covers two disjoint full cells. Otherwise one
            # full cell suffices. A short last cell never supplies witnesses.
            full = far[:, :n // leaf]
            radius = full.min(axis=1) if k <= leaf else np.partition(full, 1, axis=1)[:, 1]
            # The exact nearest point of a closed box bounds every member
            # from below. Prune only if it is strictly beyond all k witnesses
            # even after both rounding errors. Therefore every possible tie
            # at the exact cutoff remains, including subnormal differences.
            keep = ~separated(radius[:, None], near)

        counts = keep.sum(axis=1)
        if unsafe is not None:
            keep[unsafe] = True
            counts[unsafe] = cells
            if unsafe.all():
                return keep, counts, "nonfinite"
        reason = "pruned" if self._eligible(n, counts).all() else "dense"
        return keep, counts, reason

    def _pack(self, keep, counts):
        ids = np.frombuffer(self.order, np.int32).reshape(-1, self.leaf)
        i, j = np.nonzero(keep)
        slots = np.arange(len(i)) - (counts.cumsum() - counts)[i]
        chosen = np.full((len(counts), int(counts.max()), self.leaf), -1, dtype=np.int32)
        chosen[i, slots] = ids[j]
        return chosen.reshape(len(counts), -1)

    def candidates(self, t, q, k):
        keep, counts, reason = self._cells(t, q, k)
        return (self._pack(keep, counts) if reason == "pruned" else None), reason

    def __call__(self, t, y, q, k, weighted, out, info, labels_only, *, short=False, owner=None):
        if k > 64:
            # This shared-grid head cannot use the box bounds. Keep the
            # full batch together, including a single count for uniform k=n.
            info["boxes"] = "size"
            return cm._portable(t, y, q, k, weighted, out, info, labels_only)
        if not self.matches(t):
            info["boxes"] = "stale"
            if owner is not None:
                replacement = _refresh(owner, t, self)
                if replacement is not None:
                    info["boxes_refreshed"] = True
                    return replacement(t, y, q, k, weighted, out, info, labels_only)
                if len(t) > 65536 and not short:
                    return cm._short_blocks(t, y, q, k, weighted, out, info, labels_only)
            return cm._portable(t, y, q, k, weighted, out, info, labels_only, _short=short)
        # Limit padding to each query block. One dense set of candidates
        # must not send unrelated blocks back to a full scan.
        block = 128 if self.leaf == 32 else 32
        # Full scans of rejected blocks share one training set within this
        # vote. Never share it with a pruned pool or another neighborhood.
        scan = _FullScan(t, y, k, multiple=len(q) > block) if len(t) > 65536 else None
        if len(q) <= block:
            return self._block(t, y, q, k, weighted, out, info, labels_only, scan)
        counts = {}
        width = refined = 0
        for start in range(0, len(q), block):
            rows = slice(start, start + block)
            self._block(t, y, q[rows], k, weighted, out[rows], info, labels_only, scan)
            reason = info["boxes"]
            counts[reason] = counts.get(reason, 0) + len(q[rows])
            width = max(width, info.pop("box_width", 0))
            refined += info.pop("box_refined", 0)
        info.update(boxes="blocked", box_rows=counts, box_width=width, box_refined=refined)

    def _block(self, t, y, q, k, weighted, out, info, labels_only, scan):
        keep, counts, reason = self._cells(t, q, k)
        info["boxes"] = reason
        if reason == "pruned":
            ids = self._pack(keep, counts)
            return self._pruned(ids, t, y, q, k, weighted, out, info, labels_only)
        if counts is None:
            return cm._portable(t, y, q, k, weighted, out, info, labels_only)

        def full(probes, result):
            if scan is None:
                return cm._portable(t, y, probes, k, weighted, result, info, labels_only)
            scan(probes, weighted, result, info, labels_only)

        if len(q) == 1:
            return full(q, out)
        # Group any remaining copies in a rejected block. Identical query bytes
        # give the same complete ranking and vote with this training set.
        first = {}
        source = [first.setdefault(row.tobytes(), i) for i, row in enumerate(q)]
        rows = np.fromiter(first.values(), dtype=np.intp)
        # Recheck the padding budget for the distinct rows. Reuse the
        # original conservative cell mask, including every possible tie.
        eligible = self._eligible(len(t), counts[rows])
        if not eligible.any() and len(rows) == len(q):
            return full(q, out)
        sparse, dense = rows[eligible], rows[~eligible]
        part = np.empty_like(out)
        if len(sparse):
            ids = self._pack(keep[sparse], counts[sparse])
            info["boxes"] = "pruned"
            self._pruned(ids, t, y, q[sparse], k, weighted, part[:len(sparse)], info, labels_only)
            out[sparse] = part[:len(sparse)]
        if len(dense):
            full(q[dense], part[:len(dense)])
            out[dense] = part[:len(dense)]
        if len(sparse) and len(dense):
            info["boxes"] = "split"
            info["split_index_rows"] = info.get("split_index_rows", 0) + len(sparse)
            info["split_dense_rows"] = info.get("split_dense_rows", 0) + len(dense)
        if len(rows) < len(q):
            out[:] = out[source]
            info["dense_copies"] = info.get("dense_copies", 0) + len(q) - len(rows)

    @staticmethod
    def _confirmed_hits(points, y, q, k, weighted, ids, d, unresolved, out, info):
        """Count exact hits in training order even when nonhits round to zero."""
        zero = unresolved[np.any(d[unresolved] == 0, axis=1)]
        if not len(zero):
            return zero, zero
        n = len(points)
        selected = np.where(d[zero] == 0, ids[zero], n)
        selected.partition(k - 1, axis=1)
        first = selected[:, :k]
        valid = first < n
        first[~valid] = 0
        # Every true hit has a zero estimate. If any earlier candidate
        # merely underflowed, leave this query to exact refinement.
        exact = np.all(~valid | np.all(points[first] == q[zero, None], axis=2), axis=1)
        counts = valid.sum(axis=1)
        # For inverse weights any true hit excludes all nonhits from the
        # vote. Uniform votes need a complete neighborhood.
        exact &= (counts > 0 if weighted else counts == k)
        done = zero[exact]
        ones = (y[first] * valid).sum(axis=1)
        for j, total, count in zip(done, ones[exact].tolist(), counts[exact].tolist()):
            winner, scores = cm._counts(total, count)
            out[j] = (*scores, winner)
        info["hits"] += len(done)
        return zero, done

    def _pruned(self, ids, t, y, q, k, weighted, out, info, labels_only):
        points = self.points()
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            d = squared(points, ids, q)
            if not np.isfinite(d).all():
                info["boxes"] = "nonfinite"
                return cm._portable(t, y, q, k, weighted, out, info, labels_only)
            d[ids < 0] = np.inf
            # Every probe retains a full cell. An infinite first excluded
            # estimate denotes padding and means every real row is selected.
            if d.shape[1] == k:
                safe = np.ones(len(q), dtype=bool)
                take = np.broadcast_to(np.arange(k), d.shape)
            else:
                order = np.argpartition(d, (k - 1, k), axis=1)
                i = np.arange(len(q))
                a, b = d[i, order[:, k - 1]], d[i, order[:, k]]
                safe = np.isinf(b) | separated(a, b)
                take = order[:, :k]
        info.update(box_width=ids.shape[1], box_refined=int((~safe).sum()))
        good = np.flatnonzero(safe)
        if len(good):
            sel = np.take_along_axis(ids[good], take[good], axis=1)
            if weighted and k > 1:
                if labels_only:
                    ds = np.take_along_axis(d[good], take[good], axis=1)
                    done, winners = cm._margin(ds, y[sel], 2)
                    out[good[done], 2] = winners[done]
                    info["margin"] += int(done.sum())
                    good, sel = good[~done], sel[~done]
                if len(good):
                    cm._verified_votes(points, y, q[good], k, sel, good, out, info)
            else:
                for j, ones in zip(good, y[sel].sum(axis=1).tolist()):
                    winner, scores = cm._counts(ones, k)
                    out[j] = (*scores, winner)
        unresolved = np.flatnonzero(~safe)
        if not len(unresolved):
            return
        if len(t) < 8192 or len(t) > 65536:
            zero, done = self._confirmed_hits(
                points, y, q, k, weighted, ids, d, unresolved, out, info)
            if len(done):
                safe[done] = True
                unresolved = np.flatnonzero(~safe)
                if not len(unresolved):
                    return
            if self.leaf == 32:
                # When many uniform votes still need more neighbors, one
                # full ranking per block can avoid fragmented tie pools.
                # The zero count only schedules work. At most 8191 * 64
                # estimates fit in each of these refinements.
                if (not weighted and len(unresolved) >= max(16, len(q) // 2)
                        and len(zero) >= len(unresolved)):
                    def rank(rows):
                        for start in range(0, len(rows), 64):
                            cm._rank(t, y, q, k, weighted, out, rows[start:start + 64], info)

                    # Identical probes can straddle the 64-query boundary.
                    if len(unresolved) <= 64 or not cm._reuse(q, unresolved, out, info, rank):
                        rank(unresolved)
                    return
            # Each unresolved row has at least k real entries no
            # farther in estimated distance than a. Retain every
            # potential cutoff tie before combining private pools.
            with np.errstate(under="ignore", invalid="ignore"):
                drop = separated(a[unresolved, None], d[unresolved])
            ids[unresolved] = np.where(drop, -1, ids[unresolved])

        # Restore original row order before any exact selection or hit
        # processing. All discarded rows are strictly beyond the exact cutoff.
        # Distinct probes can share the same unresolved cells. Identical
        # points tie for every probe, even for inverse weights at zero.
        groups = {}
        for j in unresolved:
            groups.setdefault(ids[j].tobytes(), []).append(j)
        pending = []
        for probes in groups.values():
            pool = ids[probes[0]]
            rows = pool[pool >= 0]
            if np.all(points[rows] == points[rows[0]]):
                first = np.sort(rows)[:k]
                winner, scores = cm._selected(None, y[first], None, k, False)
                out[probes] = (*scores, winner)
                info["equal_distance"] += len(probes)
            else:
                pending.append((probes, rows))
        # A fragmented block can lose batching in the exact refinement.
        # Unioning pools adds only rows previously proved strictly farther.
        # Keep this scheduling choice within one portable distance tile.
        if len(pending) >= 4:
            mask = np.zeros(len(t), dtype=bool)
            shared = []
            for probes, rows in pending:
                mask[rows] = True
                shared.extend(probes)
            work = np.count_nonzero(mask) * len(shared)
            if self.leaf == 32 and len(shared) <= 64 and work > 32768:
                # A few uncertain queries spread across a wide block can
                # multiply the exact ranking work. Each half still retains
                # every required row, in training order, within one tile.
                cut = (len(pending) + 1) // 2
                halves = []
                for group in (pending[:cut], pending[cut:]):
                    mask.fill(False)
                    part = []
                    for probes, rows in group:
                        mask[rows] = True
                        part.extend(probes)
                    halves.append((part, np.flatnonzero(mask)))
                pending = halves
            elif work <= cm._TILE:
                pending = [(shared, np.flatnonzero(mask))]
        for probes, rows in pending:
            rows = np.sort(rows)
            pool, labels = points[rows], y[rows]
            if (self.leaf == 32 and 64 <= len(rows) < 512 and len(probes) >= 4
                    and len(probes) * len(rows) <= 32768):
                _small_pool(pool, labels, q, k, weighted, out, np.asarray(probes), info, labels_only)
                continue
            part = np.empty((len(probes), 3))
            cm._portable(pool, labels, q[probes], k, weighted, part, info, labels_only)
            out[probes] = part
