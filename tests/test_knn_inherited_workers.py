"""Public KNN predictions and calibration under inherited Joblib parallelism."""

from contextlib import contextmanager
import copyreg
import importlib.util
import os
from pathlib import Path
import pickle
import re
import site
import subprocess
import sys
from threading import Lock
from unittest.mock import patch
import warnings

import joblib
from joblib._parallel_backends import LokyBackend, ThreadingBackend
import numpy as np
import pytest
from sklearn import config_context
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline


pytestmark = pytest.mark.skipif(
    getattr(sys.flags, "context_aware_warnings", False),
    reason="Exercises the process-global warning filter configuration",
)


def samples():
    rng = np.random.default_rng(932)
    y = np.arange(48) % 2
    X = rng.uniform(.1, 1.5, (len(y), 6))
    X[:, :3] += .6 * y[:, None]
    X[0] = X[1]  # An exact duplicate with opposing class labels.
    return X, y


@contextmanager
def observe_scheduling():
    """Observe original Joblib calls and count real worker processes at submission."""
    configured, submitted = [], []
    initialize = joblib.Parallel._initialize_backend.__code__
    submit = LokyBackend.submit.__code__

    def observe(frame, event, result):
        if event == "return" and frame.f_code is initialize:
            configured.append((type(frame.f_locals["self"]._backend), result))
        elif event == "return" and frame.f_code is submit and result is not None:
            executor = frame.f_locals["self"]._workers
            submitted.append(tuple(executor._processes))

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        yield configured, submitted
    finally:
        sys.setprofile(previous)


def assert_process_width(observed, width):
    configured, submitted = observed
    assert configured and set(configured) == {(LokyBackend, width)}, configured
    assert len(submitted) >= width, submitted
    assert all(len(set(pids)) == width and os.getpid() not in pids for pids in submitted)


@contextmanager
def caller_state(**settings):
    with joblib.parallel_config(**settings), warnings.catch_warnings():
        warnings.filterwarnings("error", message="^inherited workers marker$", category=UserWarning)
        original = warnings.filters
        rules = list(original)
        # The actual ambient Joblib configuration object is restored on scope exit.
        config = joblib.parallel._backend.config
        requested = joblib.effective_n_jobs(None)
        try:
            yield requested
        finally:
            assert joblib.parallel._backend.config is config
            assert joblib.effective_n_jobs(None) == requested
            assert warnings.filters is original and original == rules
            with pytest.raises(UserWarning, match="inherited workers marker"):
                warnings.warn_explicit("inherited workers marker", UserWarning, "inherited-workers", 1, registry={})


def public_predictions():
    from supervised_nmf import NMFClassifier
    from supervised_nmf.evaluation import evaluate_classifier

    X, y = samples()
    Q = X[:12].copy()
    Q[2:] *= 1.07
    original_query = Q.copy()
    for settings, count in [({}, 2), ({"knn_normalization": "sd", "weights": "distance"}, -1)]:
        # Deserialize a fitted model with an inherited count, without refitting it
        # under any parallel configuration or attaching a scheduler to the model.
        model = pickle.loads(pickle.dumps(NMFClassifier(**settings).fit(X, y)))
        fitted = model.classifier_
        head = fitted.named_steps["knn"] if settings else fitted
        assert head._fit_method == "kd_tree" and head.n_jobs is None
        coordinates = model.transform(Q)
        # Independent public sklearn control includes the fitted scaler, when present.
        with joblib.parallel_config(backend="loky", n_jobs=2):
            labels = fitted.predict(coordinates)
            probabilities = fitted.predict_proba(coordinates)
        with caller_state(n_jobs=count) as width:
            with observe_scheduling() as observed:
                np.testing.assert_array_equal(model.predict(Q), labels)
            if width > 1:
                assert_process_width(observed, width)
            np.testing.assert_array_equal(model.predict_proba(Q), probabilities)
            if settings:
                with config_context(enable_metadata_routing=True), observe_scheduling() as routed:
                    np.testing.assert_array_equal(model.predict_proba(Q), probabilities)
                if width > 1:
                    assert_process_width(routed, width)
            combined = model.predict_with_probabilities(Q)
            np.testing.assert_array_equal(combined[0], labels)
            np.testing.assert_array_equal(combined[1], probabilities)
            assert model.score(Q, y[:len(Q)]) == np.mean(labels == y[:len(Q)])
            report = evaluate_classifier(model, Q, y[:len(Q)])
            assert report["status"] == "valid"
            np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
            np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])
            np.testing.assert_array_equal(model.predict(Q), labels)
            assert model.classifier_ is fitted and head.n_jobs is None
        np.testing.assert_array_equal(Q, original_query)


def calibration(directory):
    from supervised_nmf import NMFClassifier
    from supervised_nmf.evaluation import calibration_search
    from supervised_nmf.study import calibration_knn_grid

    X, y = samples()
    first, second = np.split(np.arange(len(X)), 2)
    folds = [(first, second), (second, first)]
    model = NMFClassifier(screening="none", weights="distance", knn_normalization="sd", random_state=9)
    counts = [1, 5]
    reference = []
    for k in counts:
        scores = []
        for train, validation in folds:
            fitted = clone(model).set_params(n_neighbors=k).fit(X[train], y[train])
            assert fitted.classifier_.named_steps["knn"]._fit_method == "kd_tree"
            with joblib.parallel_config(backend="loky", n_jobs=2):
                predictions = fitted.classifier_.predict(fitted.transform(X[validation]))
            scores.append(np.mean(y[validation] == predictions))
        reference.append(scores)
    winner = int(np.argmax(np.mean(reference, axis=1)))
    grid = {"n_neighbors": counts}
    with caller_state(n_jobs=2):
        with observe_scheduling() as ordinary_schedule:
            ordinary = calibration_search(model, grid, X, y, cv=2, folds=folds, refit=False).report
        assert_process_width(ordinary_schedule, 2)
        with observe_scheduling() as shared_schedule:
            shared = calibration_knn_grid(model, grid, X, y, cv=2, folds=folds, checkpoint_dir=directory)
        assert_process_width(shared_schedule, 2)
    assert ordinary["selected_candidate_index"] == shared["ranked_candidate_indices"][0] == winner
    for report in (ordinary, shared):
        assert report["selected_parameters"] == {"n_neighbors": counts[winner]}
        assert len(report["candidates"]) == len(counts)
        for candidate, expected in zip(report["candidates"], reference):
            assert candidate["valid"]
            assert [fold["score"] for fold in candidate["folds"]] == expected


def explicit_controls():
    from supervised_nmf import ConcurrentOperationError, NMFClassifier
    from supervised_nmf.evaluation import evaluate_classifier

    X, y = samples()
    model = NMFClassifier(screening="none", random_state=9).fit(X, y)
    Q = X[:12]
    labels = model.predict(Q)
    head = model.classifier_
    with caller_state(backend="threading", n_jobs=2), observe_scheduling() as observed:
        with pytest.raises(ConcurrentOperationError):
            model.predict(Q)
    assert observed == ([], []) and head.n_jobs is None

    for hint in ({"require": "sharedmem"}, {"prefer": "threads"}):
        with caller_state(n_jobs=2, **hint) as width, observe_scheduling() as observed:
            assert width == 1  # Stock Joblib resets its default when it switches to threads.
            np.testing.assert_array_equal(model.predict(Q), labels)
        assert not observed[1]

    head.set_params(n_jobs=2)
    with caller_state(n_jobs=2), observe_scheduling() as observed:
        with pytest.raises(ConcurrentOperationError):
            model.predict(Q)
    assert observed == ([], []) and head.n_jobs == 2
    with caller_state(backend="loky", n_jobs=2), observe_scheduling() as observed:
        np.testing.assert_array_equal(model.predict(Q), labels)
    assert_process_width(observed, 2)

    # A custom callback has its own identity, warning, and scheduling semantics.
    head.set_params(n_jobs=None)
    calls = []

    def combined(rows):
        calls.append(rows)
        return head.predict(rows), head.predict_proba(rows)

    head.predict_with_probabilities = combined
    with caller_state(n_jobs=2), observe_scheduling() as observed:
        with pytest.raises(ConcurrentOperationError):
            evaluate_classifier(head, model.transform(Q), y[:len(Q)])
    assert calls == [] and observed == ([], [])


@contextmanager
def rejected_before_dispatch():
    from supervised_nmf import ConcurrentOperationError

    with observe_scheduling() as observed, pytest.raises(ConcurrentOperationError):
        yield
    assert observed == ([], [])


def process_inputs():
    from supervised_nmf import NMFClassifier

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    head = model.classifier_
    assert head._fit_method == "kd_tree"
    calls = []

    class ChangedCount(int):
        def __reduce_ex__(self, protocol):
            calls.append("count")
            return int, (1,)

    def reduce_tree(self, *args):
        calls.append("tree")
        raise AssertionError("Changed tree reducer ran")

    class LocalWarning(UserWarning):
        # Cloudpickle cannot transfer this local class by value.
        lock = Lock()

    with caller_state(n_jobs=2):
        with patch.object(head, "n_neighbors", ChangedCount(head.n_neighbors)), rejected_before_dispatch():
            model.predict(X[:8])
        for method in ("__reduce__", "__reduce_ex__"):
            with patch.object(type(head._tree), method, reduce_tree), rejected_before_dispatch():
                model.predict(X[:8])
        for array_type in (np.ndarray, type(np.dtype(np.float64))):
            with patch.dict(copyreg.dispatch_table, {array_type: reduce_tree}), rejected_before_dispatch():
                model.predict(X[:8])
        for category in (None, LocalWarning):
            with warnings.catch_warnings():
                warnings.resetwarnings()
                if category is not None:
                    warnings.simplefilter("ignore", category)
                with rejected_before_dispatch():
                    model.predict(X[:8])
    assert calls == []


def library_filters():
    from joblib.externals.loky.backend import reduction
    from numpy.exceptions import ComplexWarning
    from scipy.special import SpecialFunctionWarning
    from sklearn import exceptions
    from scipy.stats import ConstantInputWarning
    from sklearn.exceptions import InconsistentVersionWarning
    from supervised_nmf import NMFClassifier

    class Other:
        pass

    def reduce_other(value):
        raise AssertionError("Unrelated reducer was called")

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    expected = model.predict(X[:8])
    with caller_state(n_jobs=2), warnings.catch_warnings(), patch.dict(copyreg.dispatch_table, {Other: reduce_other}):
        warnings.simplefilter("error", InconsistentVersionWarning)
        warnings.simplefilter("ignore", ConstantInputWarning)
        warnings.simplefilter("error", ComplexWarning)
        warnings.simplefilter("error", SpecialFunctionWarning)
        with caller_state(n_jobs=1), observe_scheduling() as serial:
            np.testing.assert_array_equal(model.predict(X[:8]), expected)
        assert all(width == 1 for _, width in serial[0]) and not serial[1]
        with observe_scheduling() as observed:
            np.testing.assert_array_equal(model.predict(X[:8]), expected)
        assert_process_width(observed, 2)
        serializer = sys.modules[reduction._LokyPickler.__base__.__module__]
        serializer.register_pickle_by_value(exceptions)
        try:
            with rejected_before_dispatch():
                model.predict(X[:8])
        finally:
            serializer.unregister_pickle_by_value(exceptions)


def shared_site_filters(directory):
    from multiprocessing import process
    import py_compile
    from zipfile import ZipFile

    from supervised_nmf import NMFClassifier
    from supervised_nmf._knn_execution import _installed_warning_module

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    query = X[:8]
    expected = model.classifier_.predict(model.transform(query))
    active, base = directory / "venv", directory / "base"

    def site_root(prefix):
        return next(Path(p) for p in site.getsitepackages([str(prefix)]) if Path(p) != prefix)

    local_root, shared_root = site_root(active), site_root(base)
    local_root.mkdir(parents=True)
    package = shared_root / "sample_warning_package"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "categories.py").write_text("class SampleWarning(UserWarning): pass\n", encoding="utf-8")

    # Model PEP 405 startup using real directories and the standard importers.
    # Both prefixes are disposable, even when pytest itself runs in a local-only venv.
    with pytest.MonkeyPatch.context() as layout:
        for name in ("prefix", "exec_prefix"):
            layout.setattr(sys, name, str(active))
        for name in ("base_prefix", "base_exec_prefix"):
            layout.setattr(sys, name, str(base))
        layout.setattr(site, "PREFIXES", [str(active), str(base)])
        layout.setattr(sys, "path", [str(local_root), str(shared_root), *sys.path])
        module = importlib.import_module("sample_warning_package.categories")
        assert Path(module.__file__) == package / "categories.py"
        assert _installed_warning_module(module, module.__name__)
        with pytest.MonkeyPatch.context() as relative:
            relative.chdir(base)
            relative.setattr(sys, "path", [str(shared_root.relative_to(base))])
            assert _installed_warning_module(module, module.__name__)
        with caller_state(n_jobs=2), warnings.catch_warnings(), observe_scheduling() as observed:
            warnings.resetwarnings()
            warnings.simplefilter("error", module.SampleWarning)
            np.testing.assert_array_equal(model.predict(X[:8]), expected)
        assert_process_width(observed, 2)

        with patch.object(sys, "path", [item for item in sys.path if item != str(shared_root)]):
            assert not _installed_warning_module(module, module.__name__)
        with patch.object(site, "PREFIXES", [str(active)]):
            assert not _installed_warning_module(module, module.__name__)

        builtin_shadow = shared_root / "gc.py"
        builtin_shadow.touch()
        spec = importlib.util.spec_from_file_location("gc", builtin_shadow)
        assert not _installed_warning_module(importlib.util.module_from_spec(spec), "gc")

        # A worker would select a same-name source even if importing it fails.
        # A namespace portion yields to the regular package in the base installation.
        package_member = f"{package.name}/__init__.py"
        module_member = f"{package.name}.py"
        archive_cases = [
            ("invalid-package", package_member, "if :\n", True),
            ("invalid-module", module_member, "if :\n", True),
            ("invalid-escape", package_member, r"value = '\q'", True),
            ("valid-package", package_member, "raise AssertionError('ZIP shadow executed')\n", True),
            ("unrelated", "unrelated.py", "if :\n", False),
            ("namespace", f"{package.name}/", "", False),
        ]
        for label, member, content, shadows in archive_cases:
            archive = directory / f"{label}.zip"
            with ZipFile(archive, "w") as z:
                z.writestr(member, content)
            with patch.object(sys, "path", [str(archive), *sys.path]), caller_state(n_jobs=2):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.resetwarnings()
                    # An invalid escape can warn as DeprecationWarning or SyntaxWarning.
                    warnings.simplefilter("always")
                    warnings.simplefilter("error", module.SampleWarning)
                    if shadows:
                        with rejected_before_dispatch():
                            model.predict(query)
                    else:
                        with observe_scheduling() as observed:
                            np.testing.assert_array_equal(model.predict(query), expected)
                        assert_process_width(observed, 2)
                assert not caught, (label, [str(item.message) for item in caught])

        archive = directory / "prefixed.zip"
        bytecode = directory / "shadow.pyc"
        py_compile.compile(str(package / "__init__.py"), cfile=str(bytecode), doraise=True)
        with ZipFile(archive, "w") as z:
            z.write(bytecode, f"nested/{package.name}.pyc")
        with patch.object(sys, "path", [str(archive / "nested"), *sys.path]):
            assert not _installed_warning_module(module, module.__name__)

        with patch.object(sys, "path", ["", str(shared_root)]), patch.object(process, "ORIGINAL_DIR", str(local_root)):
            assert _installed_warning_module(module, module.__name__)

        # No second categories.py is needed. A fresh worker would select this
        # top-level package and could no longer import the loaded warning class.
        shadow = local_root / package.name
        shadow.mkdir()
        (shadow / "__init__.py").write_text("raise AssertionError('shadow imported')\n", encoding="utf-8")
        importlib.invalidate_caches()
        assert not _installed_warning_module(module, module.__name__)
        if os.name == "posix":
            # The kernel cannot traverse a missing component, even before '..'.
            missing = str(shared_root / "missing" / "..")
            with patch.object(sys, "path", [missing, str(local_root), str(shared_root)]):
                spec = importlib.machinery.PathFinder.find_spec(package.name, sys.path)
                assert Path(spec.origin) == shadow / "__init__.py"
                assert not _installed_warning_module(module, module.__name__)
        with patch.object(sys, "path", ["", str(shared_root)]), patch.object(process, "ORIGINAL_DIR", str(local_root)):
            assert not _installed_warning_module(module, module.__name__)
        with warnings.catch_warnings():
            warnings.resetwarnings()
            warnings.simplefilter("error", module.SampleWarning)
            with caller_state(n_jobs=2), rejected_before_dispatch():
                model.predict(X[:8])


def plugin_filters(directory):
    from supervised_nmf import NMFClassifier

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    directory.mkdir()
    path = directory / "application_plugin.py"
    path.write_text("class PluginWarning(UserWarning):\n    pass\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("application_plugin", path)
    plugin = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: plugin}):
        spec.loader.exec_module(plugin)
        with caller_state(n_jobs=2), warnings.catch_warnings():
            warnings.simplefilter("ignore", plugin.PluginWarning)
            with rejected_before_dispatch():
                model.predict(X[:8])


def regex_filters():
    from supervised_nmf import NMFClassifier

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    calls = []

    def pattern_reducer(pattern):
        calls.append(pattern)
        raise AssertionError("Application regex reducer ran during task transport")

    with caller_state(n_jobs=2), patch.dict(copyreg.dispatch_table, {re.Pattern: pattern_reducer}):
        with rejected_before_dispatch():
            model.predict(X[:8])
    assert calls == []


def regex_reconstruction():
    from supervised_nmf import NMFClassifier

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    expected = model.predict(X[:8])
    with caller_state(n_jobs=2):
        for pattern in (r"[[]", r"[a&&b]", r"[a~~b]", r"[a||b]", r"[a-z--]"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                warnings.filterwarnings("ignore", message=pattern)
                with rejected_before_dispatch():
                    model.predict(X[:8])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"warning (one|two)\[[0-9]+\]")
            with observe_scheduling() as observed:
                np.testing.assert_array_equal(model.predict(X[:8]), expected)
            assert_process_width(observed, 2)


def pickle_filters():
    import __main__
    from supervised_nmf import NMFClassifier

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    category = type("ApplicationWarning", (UserWarning,), {"__module__": "__main__"})
    with patch.object(__main__, "ApplicationWarning", category, create=True), caller_state(n_jobs=2), warnings.catch_warnings():
        warnings.simplefilter("ignore", category)
        with rejected_before_dispatch():
            model.predict(X[:8])


def redirected_backend():
    from supervised_nmf import ConcurrentOperationError, NMFClassifier

    X, y = samples()
    model = NMFClassifier().fit(X, y)
    expected = model.predict(X[:8])
    original = joblib.parallel_config._check_backend
    calls = []

    def redirect(self, backend, inner_max_num_threads, **params):
        if type(backend) is str and backend == "loky":
            calls.append(backend)
            backend = ThreadingBackend()
        return original(self, backend, inner_max_num_threads, **params)

    with caller_state(n_jobs=2), patch.object(joblib.parallel_config, "_check_backend", redirect):
        with observe_scheduling() as observed:
            try:
                actual = model.predict(X[:8])
            except ConcurrentOperationError:
                assert observed == ([], [])
            else:
                np.testing.assert_array_equal(actual, expected)
                assert_process_width(observed, 2)
    assert calls == []


def changed_pipeline():
    # Install a class wrapper before the package can capture Pipeline's methods.
    assert "supervised_nmf" not in sys.modules
    X, y = samples()
    calls = []

    def probability_wrapper(self, rows):
        calls.append(len(rows))
        return np.tile([.125, .875], (len(rows), 1))

    with patch.object(Pipeline, "predict_proba", probability_wrapper):
        from supervised_nmf import ConcurrentOperationError, NMFClassifier

        model = NMFClassifier(knn_normalization="sd").fit(X, y)
        with caller_state(n_jobs=2), observe_scheduling() as observed:
            try:
                actual = model.predict_proba(X[:8])
            except ConcurrentOperationError:
                assert calls == []
            else:
                assert calls == [8]
                np.testing.assert_array_equal(actual, np.tile([.125, .875], (8, 1)))
        assert observed == ([], [])


def serial_reuse(directory):
    from supervised_nmf import NMFClassifier
    from supervised_nmf.study import calibration_knn_grid

    X, y = samples()
    first, second = np.split(np.arange(len(y)), 2)

    def routes(path):
        report = calibration_knn_grid(
            KNeighborsClassifier(algorithm="kd_tree"), {"n_neighbors": [1, 3]}, X, y,
            cv=2, folds=[(first, second), (second, first)], checkpoint_dir=path,
        )
        return [(fold["neighbor_query_reuse"]["shared_query_attempted"], fold["score"])
                for candidate in report["candidates"] for fold in candidate["folds"]]

    baseline = routes(directory / "before")
    assert len(baseline) == 4 and all(shared for shared, score in baseline)
    model = NMFClassifier().fit(X, y)
    with caller_state(n_jobs=2), observe_scheduling() as observed:
        model.predict(X[:8])
    assert_process_width(observed, 2)
    assert routes(directory / "after") == baseline


def large_tree_transport():
    from joblib.externals.loky.backend import reduction
    from supervised_nmf import NMFClassifier, _tree_transport

    rng = np.random.default_rng(729)
    X = rng.random((65_537, 2)) + .125
    y = (X[:, 0] > X[:, 1]).astype(np.int64)
    model = NMFClassifier(screening="none").fit(X, y)
    rows = X[:24].copy()
    coordinates = model.transform(rows)
    head = model.classifier_
    tree = head._tree
    with caller_state(backend="loky", n_jobs=2):
        reference = head.predict(coordinates)
    with caller_state(n_jobs=2), observe_scheduling() as observed:
        np.testing.assert_array_equal(model.predict(rows), reference)
        first = _tree_transport._SNAPSHOTS[tree]
        np.testing.assert_array_equal(model.predict(rows), reference)
        assert _tree_transport._SNAPSHOTS[tree] is first
    assert_process_width(observed, 2)
    assert np.unique(reference).size == 2
    # A fitted tree exposes its index buffer. Even when its identity is
    # unchanged the next prediction must use its current contents.
    indices = tree.get_arrays()[1]
    indices.fill(int(np.flatnonzero(y == 1)[0]))
    with caller_state(backend="loky", n_jobs=2):
        expected = head.predict_proba(coordinates)
    with caller_state(n_jobs=2):
        np.testing.assert_array_equal(model.predict_proba(rows), expected)
        assert _tree_transport._SNAPSHOTS[tree] is not first
    assert np.all(expected[:, 1] == 1)
    _tree_transport._SNAPSHOTS.pop(tree)
    with caller_state(n_jobs=2, max_nbytes=None):
        np.testing.assert_array_equal(model.predict_proba(rows), expected)
        assert tree not in _tree_transport._SNAPSHOTS
    method_type = type(tree.query)
    native_reducer = reduction._dispatch_table[method_type]
    reduced = []

    def record(method):
        if method.__self__ is tree and method.__name__ == "query":
            reduced.append(method.__self__)
        return native_reducer(method)

    with patch.dict(reduction._dispatch_table, {method_type: record}), caller_state(n_jobs=2):
        np.testing.assert_array_equal(model.predict_proba(rows), expected)
        assert len(reduced) >= 2 and tree not in _tree_transport._SNAPSHOTS


@pytest.mark.parametrize("case", ["public_predictions", "calibration", "explicit_controls", "large_tree_transport",
                                  "process_inputs", "library_filters", "shared_site_filters", "plugin_filters", "regex_filters",
                                  "regex_reconstruction", "pickle_filters", "redirected_backend",
                                  "changed_pipeline", "serial_reuse"])
def test_inherited_tree_workers(case, tmp_path):
    import supervised_nmf

    # Serializing native sklearn tasks populates process-global class caches.
    # Isolate these cases from other tests of the supported dependency bindings.
    # Bound -1 without replacing CPU-count or scheduler functions.
    script = (
        "import runpy, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "case = sys.argv[3]; fn = runpy.run_path(sys.argv[2])[case]; "
        "fn(Path(sys.argv[4])) if case in ('calibration', 'serial_reuse', 'plugin_filters', 'shared_site_filters') else fn()"
    )
    env = dict(os.environ, LOKY_MAX_CPU_COUNT="2")
    if case == "large_tree_transport":
        env.pop("JOBLIB_TEMP_FOLDER", None)
    if case == "pickle_filters":
        env["LOKY_PICKLER"] = "pickle"
    src = Path(supervised_nmf.__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-I", "-B", "-c", script, str(src), str(Path(__file__).resolve()),
                    case, str(tmp_path / "shared")], env=env, check=True, timeout=180)
