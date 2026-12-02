# supervised-nmf 0.6.4

Version 0.6.4 improves prediction with a parallel Euclidean KNN tree and
fixes SPA projection with NumPy integer execution settings.

## Upgrading from 0.6.3

If your virtual environment uses `--system-site-packages`, version 0.6.3
could raise `ConcurrentOperationError` during prediction or calibration when
a warning class came from the shared base installation. You can retry the
same worker setting after upgrading. Where Python uses process-wide warning
filters, the package can now use Loky workers if ordinary imports resolve
the class to the same installed file. If an earlier package on the search
path shadows that file, the query can still raise `ConcurrentOperationError`
before dispatch. For ZIP entries on the import path, the check looks up
module names in the archive index without compiling their source.
Start a fresh process after changing the installation or
import path so that reused workers have the same imports as the caller.
[Prediction state and diagnostics](https://github.com/cheng338/supervised-nmf/blob/v0.6.4/docs/api.md#prediction-state-and-diagnostics)

Finish an in-progress checkpointed study with its original package and
environment. For a new study after upgrading, use a fresh checkpoint path
or comparison directory.
[Resuming a calibration search](https://github.com/cheng338/supervised-nmf/blob/v0.6.4/docs/api.md#resuming-a-calibration-search)

## Repeated predictions with a large fitted tree

With an inherited worker count such as `joblib.parallel_config(n_jobs=2)`,
the default Joblib transport can now share a temporary snapshot of a large
fitted tree across repeated queries. Before each reuse, the package compares
all four tree buffers byte for byte so that workers see in-place edits.
Workers perform scikit-learn's tree query, and the calling process computes
the vote. Explicit Joblib backend and transport settings still take precedence.

For a rank-two model with one million training rows and 100 query rows,
median warm prediction time with two inherited workers fell from 157.28 ms
to 13.73 ms on Windows AOCL and from 123.74 ms to 13.14 ms on physical Ubuntu
MKL. These measurements compare the source before and after the snapshot
change, with one native numerical thread per worker. All 684 paired case
records matched the reference labels and probabilities.

The first parallel call can still pay for process startup and creation of the
snapshot. The package retains a snapshot for the most recently used eligible
tree while it is alive. The million-row model used about 27 MiB of temporary
storage. One worker was faster for the small query batches in this comparison.

## SPA projection

SPA now uses Python integers internally for validated worker counts, block
sizes and native thread counts. Previously, fixed-width integer arithmetic
could omit the last rows of a large query, and a NumPy integer thread count
could raise an error at the native thread limiter. The estimators preserve the
parameter objects supplied by the caller. Their standard methods reuse each
converted count within an operation and validate it afresh on the next call.

When SPA uses a process pool, Joblib can send several blocks to one worker
in a single submission. Eligible in-memory projections have a block size of
at most 16 rows and at least eight blocks per worker. The solver processes
each block separately and returns coordinates in input order. With the
default 256-row block size, each block is submitted individually.

At ranks 1–8, the batched NNLS solver can represent each set of components
chosen for a solve in one byte. Grouping by that byte preserves the order of
the numerical solves. In a rank-two model fitted on 160 observations,
repeated prediction of a 48-row batch took 3.47% less time on Windows and
2.54% less on Ubuntu than the same implementation before the grouping change.
Both timings used one worker and one native thread. A rank-nine control,
which uses the wider grouping path, measured 1.43% slower on Windows and
0.35% slower on Ubuntu. Individual rank-nine comparisons varied in direction
on both systems.
