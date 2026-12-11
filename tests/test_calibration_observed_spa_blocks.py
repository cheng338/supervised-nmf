"""Calibrate SPA on the coordinates returned by the requested projection workers."""

from copy import deepcopy
import json
import mmap
import os
import sys
import tempfile
import warnings
from contextlib import ExitStack
from unittest.mock import patch

from joblib import effective_n_jobs
from joblib.externals.loky import ProcessPoolExecutor, get_reusable_executor
import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from supervised_nmf import NMFClassifier, evaluation, _projection
from supervised_nmf.search import calibration_rank_search
from supervised_nmf.study import calibration_knn_grid


@pytest.fixture
def fresh_projection_workers():
    # Each scenario starts with a known warning history. Other tests may
    # intentionally issue a convergence warning in Joblib's reusable pool.
    get_reusable_executor(max_workers=2, reuse=True).shutdown(wait=True)
    try:
        yield
    finally:
        get_reusable_executor(max_workers=2, reuse=True).shutdown(wait=True)


def _worker_observation_control(mode):
    from sklearn.decomposition import NMF
    from supervised_nmf import _nnls, _projection_coverage

    X, _ = calibration_data(4)
    design = np.ascontiguousarray(X[:2].T)
    args = (design, X, "scipy", None, 256, 1)
    kernel = _nnls.nnls
    emitted = []
    shown = []

    def numerical_call(*args, **kwargs):
        if not emitted:
            emitted.append(True)
            NMF(n_components=2, init="random", solver="mu", random_state=11,
                max_iter=1, tol=1e-4).fit(X)
        return kernel(*args, **kwargs)

    def display(message, category, *args, **kwargs):
        shown.append(category.__name__)

    with ExitStack() as contexts:
        contexts.enter_context(warnings.catch_warnings())
        if mode in ("error", "ignore"):
            warnings.simplefilter(mode, ConvergenceWarning)
        if mode == "message_ignore":
            warnings.filterwarnings("ignore", message="Maximum number of iterations.*")
        if mode == "custom_display":
            contexts.enter_context(patch.object(warnings, "showwarning", display))
        original_filters = tuple(warnings.filters)
        original_hook = warnings.showwarning
        if mode != "quiet":
            contexts.enter_context(patch.object(_nnls, "nnls", numerical_call))
        try:
            coords, clean = _projection_coverage._worker_result(_projection._QR_STANDARD_BLOCK, *args)
            result = (clean, coords.shape)
        except ConvergenceWarning:
            result = ("raised", None)
        assert warnings.showwarning is original_hook and tuple(warnings.filters) == original_filters
    return result, len(emitted), shown, os.getpid()


def test_numerical_worker_observation_preserves_warning_actions():
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    modes = ["quiet", "warn", "error", "ignore", "custom_display", "message_ignore"]
    # Keep deliberately warned workers out of the pool used for ordinary calibration.
    with ProcessPoolExecutor(max_workers=1) as pool:
        rows = list(pool.map(_worker_observation_control, modes))
    assert all(pid != os.getpid() for _, _, _, pid in rows)
    assert [emitted for _, emitted, _, _ in rows] == [0, 1, 1, 1, 1, 1]
    assert [result for result, _, _, _ in rows] == [
        (True, (4, 2)), (False, (4, 2)), ("raised", None), (False, (4, 2)),
        (False, (4, 2)), (False, (4, 2)),
    ]
    assert rows[4][2] == ["ConvergenceWarning"]


def _observe_worker_sequence():
    import sys
    from types import ModuleType
    from supervised_nmf import _projection_coverage as coverage

    class Proxy:
        @property
        def __class__(self):
            raise AssertionError("A warning check inspected an unrelated proxy")

    class Module(ModuleType):
        @property
        def __dict__(self):
            raise AssertionError("A warning check invoked a module descriptor")

    X, _ = calibration_data(4)
    args = (np.ascontiguousarray(X[:2].T), X, "scipy", None, 256, 1)
    # Instrument inside the numerical scope, after admission. This avoids
    # coupling the test to SciPy's private kernel names across supported releases.
    original = _projection._QR_STANDARD_BLOCK
    registry = {}
    marker = Module("spa_worker_test_origin")
    marker.__warningregistry__ = registry
    standard = warnings._showwarnmsg
    observed = []
    displays = []

    def numerical(*args):
        observed.append(warnings._showwarnmsg is not standard)
        with patch.object(warnings, "showwarning", lambda msg, kind, *a, **kw: displays.append(kind.__name__)):
            warnings.warn_explicit("repeat this warning", category, "nnls-test", 1,
                                   module=marker.__name__, registry=registry)
        return original(*args)

    with (patch.dict(sys.modules, {marker.__name__: marker, "spa_proxy": Proxy()}),
          patch.object(_projection, "_QR_STANDARD_BLOCK", numerical)):
        outputs = []
        for category in (UserWarning, UserWarning, ConvergenceWarning, ConvergenceWarning):
            coords, clean = coverage._worker_result(numerical, *args)
            outputs.append(clean)
            np.testing.assert_array_equal(coords, original(*args))
        assert warnings._showwarnmsg is standard
    return outputs, observed, displays, os.getpid()


def test_real_worker_observation_preserves_repeated_delivery():
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    # Use a separate executor so prior tests cannot seed its warning history.
    with ProcessPoolExecutor(max_workers=1) as pool:
        outcomes, observed, displays, pid = pool.submit(_observe_worker_sequence).result()
    assert pid != os.getpid()
    assert outcomes == [True, True, False, False]
    assert observed == [True, True, True, False]
    assert displays == ["UserWarning", "ConvergenceWarning"]


def _registered_provider_repeat(warm_controller):
    import sys
    from threadpoolctl import LibController, register
    from supervised_nmf import _projection_coverage

    history = {}
    calls = []

    def issue():
        warnings.warn_explicit("thread limiter warning", ConvergenceWarning, "provider", 1,
                               module="spa_limiter", registry=history)

    class Provider(LibController):
        user_api = "blas"
        internal_api = "spa_test"
        # Attach to an already loaded, nonnumerical library. Native BLAS
        # and OpenMP limits continue to use their ordinary controllers.
        filename_prefixes = ((f"python{sys.version_info.major}{sys.version_info.minor}",)
                             if os.name == "nt" else ("libc.so", "libc-", "ld-musl-", "libc.musl-"))

        def get_version(self):
            return "fixture"

        def get_num_threads(self):
            return 1

        def set_num_threads(self, count):
            calls.append(count)
            issue()

    register(Provider)
    if warm_controller:
        _projection._native_controller()
    issue()
    assert history.get(("thread limiter warning", ConvergenceWarning, 1))
    design = np.eye(2)
    rows = np.array([[1., .25], [.5, 1.]])
    coordinates, clean = _projection_coverage._worker_result(
        _projection._QR_STANDARD_BLOCK, design, rows, "scipy", None, 256, 1)
    return coordinates, clean, len(calls)


@pytest.mark.parametrize("warm", [False, True])
def test_registered_numerical_provider_cannot_qualify_its_private_warning_history(warm):
    import sys
    if sys.platform not in ("linux", "win32"):
        pytest.skip("The fixture requires the Linux C library or the Windows Python DLL")
    with ProcessPoolExecutor(max_workers=1) as pool:
        coords, clean, calls = pool.submit(_registered_provider_repeat, warm).result()
    assert calls > 0
    assert clean is False
    np.testing.assert_array_equal(coords, [[1., .25], [.5, 1.]])


def calibration_data(rows):
    X = np.tile([[1., .1, .3], [.2, 1., .6], [.8, .3, .4], [.4, .8, .5]], (rows // 4, 1))
    return X, np.tile([0, 1, 0, 1], rows // 4)


def model(workers):
    return NMFClassifier(n_components=2, solver="spa", screening="none", classifier="knn",
                         n_neighbors=1, projection_workers=workers, projection_batch_size=256,
                         projection_native_threads=1, random_state=7)


@pytest.mark.parametrize("rows,folds", [(512, 2), (1024, 2)], ids=["refit-only", "training-and-validation"])
def test_calibration_keeps_qualified_worker_model(tmp_path, rows, folds, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(rows)
    grid = {"n_neighbors": [1, 3]}
    settings = dict(cv=folds, threads=1, seed=17)
    serial = evaluation.calibration_search(model(1), grid, X, y, **settings)
    path = tmp_path / "calibration.json"
    without_refit = evaluation.calibration_search(model(2), grid, X, y, refit=False,
                                                  checkpoint_path=path, **settings)
    assert without_refit.estimator is None
    assert without_refit.report["selected_parameters"] == serial.report["selected_parameters"]
    assert evaluation.load_calibration_report(path) == without_refit.report
    path = tmp_path / "refit.json"
    result = evaluation.calibration_search(model(2), grid, X, y, checkpoint_path=path, **settings)
    assert type(result.estimator) is NMFClassifier and result.estimator.projection_workers == 2
    assert result.report["selected_candidate_index"] == serial.report["selected_candidate_index"] == 0
    assert result.report["coverage_selection_reason"] is None and not result.report["is_fallback"]
    assert result.report["provisional_score_leader"] is None
    expected = "worker_observed" if rows == 1024 else "no_handoff_observed"
    for report in (result.report, without_refit.report):
        for candidate, reference in zip(report["candidates"], serial.report["candidates"], strict=True):
            for actual, baseline in zip(candidate["folds"], reference["folds"], strict=True):
                assert actual["status"] == "valid" and actual["score"] == baseline["score"] == 1
                assert actual["projection_warning_coverage"] == dict(training=expected, validation=expected)
    attempts = result.report["final_fit_attempts"]
    assert len(attempts) == 1 and attempts[0]["status"] == "valid"
    assert attempts[0]["projection_warning_coverage"] == {"training": "worker_observed"}
    assert result.estimator.training_projection_worker_warning_coverage_ == "worker_observed"
    np.testing.assert_array_equal(result.estimator.predict(X[:32]), serial.estimator.predict(X[:32]))
    np.testing.assert_array_equal(result.estimator.predict_proba(X[:32]), serial.estimator.predict_proba(X[:32]))
    resumed = evaluation.calibration_search(model(2), grid, X, y, checkpoint_path=path, **settings)
    assert resumed.report["selected_candidate_index"] == result.report["selected_candidate_index"]

    # A report written by the earlier policy cannot claim evidence from numerical workers.
    if rows == 512:
        return  # Only the refit used worker observations in this case.
    disguised = deepcopy(without_refit.report)
    disguised["identity"]["projection_warning_policy"] = "observed-spa-dispatch-v1"
    disguised["fingerprint"] = evaluation._digest(disguised["identity"])
    disguised["checkpoint_sha256"] = evaluation._digest({k: v for k, v in disguised.items() if k != "checkpoint_sha256"})
    path.write_text(json.dumps(disguised, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="require the SPA block observation policy"):
        evaluation.load_calibration_report(path)


@pytest.fixture(scope="module")
def mapped_spa_reference():
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    rng = np.random.default_rng(826)

    def sample(rows):
        features = rng.uniform(.1, 1.1, (rows, 7))
        labels = np.arange(rows) % 2
        features[labels == 1, :2] += 2
        return features, labels

    training, labels = sample(1024)
    held_out, held_out_labels = sample(512)
    return _serial_spa_reference(training, labels, held_out, held_out_labels)


def _serial_spa_reference(training, labels, held_out, held_out_labels):
    template = model(1).set_params(knn_n_jobs=1, random_state=75)
    reference = evaluation.calibration_search(template, {"n_neighbors": [3]}, training, labels,
                                              cv=2, refit=True, threads=1)
    assert type(reference.estimator) is NMFClassifier and reference.estimator.projection_workers == 1
    reference_scores = [row["score"] for row in reference.report["candidates"][0]["folds"]]
    assert reference_scores == [1., 1.]
    expected_labels = reference.estimator.predict(held_out)
    expected_proba = reference.estimator.predict_proba(held_out)
    np.testing.assert_array_equal(expected_labels, held_out_labels)
    return training, labels, held_out, reference, expected_labels, expected_proba


def _assert_spa_refit_matches_serial(features, reference_data):
    _, labels, held_out, reference, expected_labels, expected_proba = reference_data
    template = model(2).set_params(knn_n_jobs=1, random_state=75)
    result = evaluation.calibration_search(template, {"n_neighbors": [3]}, features, labels,
                                           cv=2, refit=True, threads=1)
    report = result.report
    folds = report["candidates"][0]["folds"]
    reference_scores = [row["score"] for row in reference.report["candidates"][0]["folds"]]
    assert [row["score"] for row in folds] == reference_scores
    assert all(row["status"] == "valid" for row in folds)
    assert all(row["projection_warning_coverage"] == {
        "training": "worker_observed", "validation": "worker_observed"} for row in folds)
    assert report["selected_parameters"] == reference.report["selected_parameters"] == {"n_neighbors": 3}
    assert report["is_fallback"] is False
    attempt, = report["final_fit_attempts"]
    assert attempt["status"] == "valid"
    assert attempt["projection_warning_coverage"] == {"training": "worker_observed"}
    assert type(result.estimator) is NMFClassifier and result.estimator.projection_workers == 2
    assert result.estimator.training_projection_worker_warning_coverage_ == "worker_observed"
    np.testing.assert_allclose(result.estimator.training_coordinates_, reference.estimator.training_coordinates_,
                               rtol=2e-11, atol=2e-11)
    np.testing.assert_array_equal(result.estimator.classes_, reference.estimator.classes_)
    np.testing.assert_array_equal(result.estimator.predict(held_out), expected_labels)
    np.testing.assert_array_equal(result.estimator.predict_proba(held_out), expected_proba)


@pytest.mark.parametrize("layout", ["r", "r+", "c", "bytes-path", "int-offset", "numpy-offset",
                                    "unrelated-reducer", "temporary-file"])
def test_mapped_spa_calibration_matches_owned_serial_refit(tmp_path, fresh_projection_workers, mapped_spa_reference,
                                                          layout, monkeypatch):
    training = mapped_spa_reference[0]
    path = tmp_path / "training"
    mode = layout if layout in ("r+", "c") else "r"
    with (tempfile.TemporaryFile(dir=tmp_path) if layout == "temporary-file" else path.open("w+b")) as backing:
        if layout in ("int-offset", "numpy-offset", "unrelated-reducer", "temporary-file"):
            prefix = b"" if layout == "temporary-file" else b"12345678"
            backing.write(prefix + training.tobytes())
            backing.flush()
            source = backing if layout == "temporary-file" else path
            numpy_metadata = layout in ("numpy-offset", "unrelated-reducer")
            offset = np.int64(len(prefix)) if numpy_metadata else len(prefix)
            file_mode = np.str_(mode) if numpy_metadata else mode
            mapped = np.memmap(source, dtype=training.dtype, mode=file_mode, shape=training.shape, offset=offset)
        else:
            # Reopening a copy-on-write mapping by filename loses private changes.
            np.save(backing, np.zeros_like(training) if mode == "c" else training)
            backing.flush()
            mapped = np.load(os.fsencode(path) if layout == "bytes-path" else path, mmap_mode=mode, allow_pickle=False)
            if mode == "c":
                mapped[:] = training
        backing.seek(0)
        original_file = backing.read()
        if layout == "unrelated-reducer":
            import copyreg

            def unrelated_reducer(value):
                pytest.fail("The calibration used an unrelated integer reducer")

            monkeypatch.setitem(copyreg.dispatch_table, np.int8, unrelated_reducer)
        _assert_spa_refit_matches_serial(mapped, mapped_spa_reference)
        np.testing.assert_array_equal(mapped, training)
        assert mapped.flags.writeable == (mode != "r")
        backing.seek(0)
        assert backing.read() == original_file


def _mapped_training_view(backing, layout, mode, shape, dtype, offset):
    rows, width = shape
    if layout == "memmap-window":
        base = np.memmap(backing, mode=mode, shape=rows * width, dtype=dtype, offset=offset)
        view = np.lib.stride_tricks.sliding_window_view(base, width)[::width]
    else:
        # The arrays retain the mapping, including the frombuffer memoryview.
        # Its lifetime follows those references even if a failed assertion retains a traceback.
        access = mmap.ACCESS_COPY if mode == "c" else mmap.ACCESS_READ
        region = mmap.mmap(backing.fileno(), 0, access=access)
        if layout == "stdlib-ndarray":
            base = view = np.ndarray(shape, buffer=region, dtype=dtype, offset=offset)
        else:
            base = np.frombuffer(region, count=rows * width, dtype=dtype, offset=offset)
            view = base.reshape(shape)
    return base, view


@pytest.mark.parametrize("layout", ["stdlib-ndarray", "stdlib-frombuffer", "memmap-window"])
@pytest.mark.parametrize("mode", ["r", "c"], ids=["read-only", "copy-on-write"])
def test_mapped_view_spa_refit(tmp_path, fresh_projection_workers, mapped_spa_reference, layout, mode):
    training = mapped_spa_reference[0]
    prefix = b"12345678"
    original_file = prefix + (bytes(training.nbytes) if mode == "c" else training.tobytes()) + b"trailer"
    with (tmp_path / "signal").open("w+b") as backing:
        backing.write(original_file)
        backing.flush()
        base, view = _mapped_training_view(backing, layout, mode, training.shape, training.dtype, len(prefix))
        assert np.shares_memory(view, base)
        expected_writeable = mode == "c" and layout != "memmap-window"
        assert view.flags.writeable == expected_writeable
        if mode == "c":
            # Only the live mapping contains the training signal.
            base[...] = training.reshape(base.shape)
        np.testing.assert_array_equal(view, training)
        _assert_spa_refit_matches_serial(view, mapped_spa_reference)
        np.testing.assert_array_equal(view, training)
        np.testing.assert_array_equal(base, training.reshape(base.shape))
        assert view.flags.writeable == expected_writeable and base.flags.writeable == (mode == "c")
        backing.seek(0)
        assert backing.read() == original_file
        del view, base


def test_owned_sliding_view_spa_refit(fresh_projection_workers, mapped_spa_reference):
    training = mapped_spa_reference[0]
    base = training.flatten()
    width = training.shape[1]
    view = np.lib.stride_tricks.sliding_window_view(base, width)[::width]
    assert np.shares_memory(base, view) and not view.flags.writeable
    _assert_spa_refit_matches_serial(view, mapped_spa_reference)
    np.testing.assert_array_equal(view, training)
    np.testing.assert_array_equal(base, training.ravel())
    assert not view.flags.writeable and base.flags.writeable


@pytest.mark.parametrize("mapped", [False, True], ids=["owned", "mapped-copy-on-write"])
def test_overlapping_sliding_view_spa_refit(tmp_path, fresh_projection_workers, mapped_spa_reference, mapped):
    training, labels, held_out, _, held_labels, _ = mapped_spa_reference
    width = training.shape[1]

    def windows(data):
        # Alternating low and high values in feature 0 retain the class signal.
        signal = np.concatenate([data[:, 0], data[:width - 1, 0]])
        return signal, np.lib.stride_tricks.sliding_window_view(signal, width)

    base, view = windows(training)
    _, held_view = windows(held_out)
    original = base.copy()
    if mapped:
        path = tmp_path / "signal"
        path.write_bytes(bytes(base.nbytes))
        base = np.memmap(path, dtype=base.dtype, shape=base.shape, mode="c")
        base[:] = original
        view = np.lib.stride_tricks.sliding_window_view(base, width)
    assert np.shares_memory(view[0], view[1]) and not view.flags.writeable
    reference = _serial_spa_reference(view.copy(), labels, held_view.copy(), held_labels)
    _assert_spa_refit_matches_serial(view, reference)
    np.testing.assert_array_equal(base, original)
    assert not view.flags.writeable and base.flags.writeable
    if mapped:
        assert path.read_bytes() == bytes(base.nbytes)


def test_worker_only_solver_callback_remains_provisional(tmp_path, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(768)
    parent = os.getpid()

    class WarningSolver(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            pid = os.getpid()
            if pid != parent and type(other) is str and other == "auto":
                (tmp_path / str(pid)).touch()
                warnings.warn("custom projection warning", ConvergenceWarning)
            return str.__eq__(self, other)

    # Attach the custom solver inside the computation. Its live output directory
    # cannot form a reusable calibration parameter identity.
    def custom_block(design, rows, solver, *args):
        return _projection._QR_STANDARD_BLOCK(design, rows, WarningSolver("scipy"), *args)

    monkeypatch.setattr(_projection, "_project_block", custom_block)
    result = evaluation.calibration_search(model(2), {}, X, y, refit=False, cv=3, threads=1)
    assert {int(path.name) for path in tmp_path.iterdir()} - {parent}
    assert result.report["selected_candidate_index"] is None
    assert result.report["coverage_selection_reason"] == "insufficient_cv_warning_coverage"
    for row in result.report["candidates"][0]["folds"]:
        assert row["status"] == "provisional_worker_warning_coverage" and row["score"] == 1
        assert row["projection_warning_coverage"] == {"training": "incomplete", "validation": "no_handoff_observed"}


@pytest.mark.parametrize("staged", [False, True], ids=["shared-knn", "rank-search"])
def test_shared_and_staged_search_reuse_worker_observations(tmp_path, staged, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(768)
    settings = dict(cv=3, threads=1, checkpoint_dir=tmp_path)
    search = calibration_rank_search if staged else calibration_knn_grid
    grid = {"n_components": [2], "n_neighbors": [1, 3]}
    if staged:
        settings["max_expansions"] = 0
    first = search(model(2), grid, X, y, **settings)
    assert first["selected_parameters"] == {"n_components": 2, "n_neighbors": 1}
    assert first["coverage_selection_reason"] is None and first["provisional_score_leader"] is None
    for candidate in first["candidates"]:
        for fold in candidate["folds"]:
            assert fold["score"] == 1 and fold["status"] == "valid"
            assert fold["projection_warning_coverage"] == {"training": "worker_observed", "validation": "no_handoff_observed"}
    second = search(model(2), grid, X, y, **settings)
    assert second["new_representation_fits"] == 0
    assert second["candidates"] == first["candidates"]


def _check_first_windows_provider_discovery():
    import threadpoolctl

    controller_type = threadpoolctl.ThreadpoolController
    flag = "_windows_module_apis_configured"
    # A site startup hook may have configured ctypes already. Re-arm only the
    # memo in this disposable worker so the real Win32 enumeration runs cold.
    if flag in vars(controller_type):
        delattr(controller_type, flag)
    from supervised_nmf._projection_providers import observable_native_providers

    assert observable_native_providers(None, None)
    controller = controller_type()
    assert vars(controller_type)[flag] is True
    assert observable_native_providers(controller, os.getpid())
    with patch.object(controller_type, "info", lambda self: []):
        assert not observable_native_providers(controller, os.getpid())
    assert observable_native_providers(controller, os.getpid())


def test_first_windows_discovery_keeps_ordinary_provider_eligible():
    import threadpoolctl

    if (os.name != "nt" or threadpoolctl.__version__ != "3.8.0"
            or threadpoolctl.dllist is not None):
        pytest.skip("Requires threadpoolctl 3.8.0 native Win32 enumeration")
    with ProcessPoolExecutor(max_workers=1) as pool:
        pool.submit(_check_first_windows_provider_discovery).result()


def _numpy_error_callback_block(mode, worker):
    from contextlib import nullcontext
    from supervised_nmf import _projection_coverage
    from supervised_nmf.classifier import _record_warnings

    rows = np.tile(np.eye(2), (16, 1))
    args = (np.eye(2), rows, "batched", None, 256, 1)
    block = _projection._QR_STANDARD_BLOCK
    # Warm the same numerical path before seeding its private warning registry.
    # Import-time filter changes would otherwise invalidate that registry.
    if worker:
        _, ordinary_clean = _projection_coverage._worker_result(block, *args)
    else:
        block(*args)
        ordinary_clean = None

    registry = {}
    events = []
    message = "SPA NumPy underflow callback"

    def issue():
        warnings.warn_explicit(message, ConvergenceWarning, "numpy-mode", 1,
                               module="spa_numpy_mode", registry=registry)

    def handle(text, *args):
        events.append(text)
        if len(events) == 1:
            issue()

    class Logger:
        write = staticmethod(handle)

    handler = handle if mode == "call" else Logger()
    with (nullcontext() if worker else warnings.catch_warnings(record=True)) as replayed:
        if not worker:
            warnings.simplefilter("default", ConvergenceWarning)
        issue()
        assert registry.get((message, ConvergenceWarning, 1))
        if not worker:
            replayed.clear()
        # At zero cross-product entries the batched tolerance is 1e-12
        # times the smallest normal float. This invokes the real NumPy hook.
        with np.errstate(under=mode, call=handler):
            if worker:
                coords, clean = _projection_coverage._worker_result(block, *args)
                recorded = None
            else:
                coords, recorded = _record_warnings(lambda: block(*args))
                assert recorded == (message,)
                assert [str(w.message) for w in replayed if w.category is ConvergenceWarning] == [message]
                clean = None
    assert events and all("underflow" in text.lower() for text in events)
    np.testing.assert_array_equal(coords, rows)
    return dict(pid=os.getpid(), ordinary_clean=ordinary_clean, clean=clean,
                callback_visits=len(events), recorded=recorded)


def _numpy_error_callback_pair(mode):
    serial = _numpy_error_callback_block(mode, False)
    with ProcessPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(_numpy_error_callback_block, mode, True).result()
    assert serial["pid"] != worker["pid"]
    assert serial["callback_visits"] == worker["callback_visits"]
    return dict(mode=mode, serial=serial, worker=worker)


@pytest.mark.parametrize("mode", ["call", "log"])
def test_numpy_error_callback_keeps_worker_coverage_incomplete(mode, record_testsuite_property):
    pair = _numpy_error_callback_pair(mode)
    record_testsuite_property("spa_numpy_error_" + mode, json.dumps(pair, sort_keys=True))
    assert pair["worker"]["clean"] is False, pair


def _monitored_spa_block(mode, worker):
    from contextlib import nullcontext
    from inspect import unwrap
    import sys
    from scipy.optimize import nnls
    from supervised_nmf import _projection_coverage
    from supervised_nmf.classifier import _record_warnings

    block = _projection._project_block
    released = mode.startswith("released")
    function = {"released_nested": unwrap(nnls), "released_unlisted": unwrap(np.asarray_chkfinite)}.get(mode, block)
    if not hasattr(function, "__code__"):
        return {"unavailable": True}
    code = function.__code__
    rows = np.array([[1., .25], [.5, 1.]])
    args = (np.eye(2), rows, "scipy", None, 256, 1)
    # Warm the numerical imports before priming the private warning registry.
    if worker:
        _, ordinary_clean = _projection_coverage._worker_result(block, *args)
    else:
        block(*args)
        ordinary_clean = None

    monitor = sys.monitoring
    tool = next(i for i in reversed(range(6)) if monitor.get_tool(i) is None)
    event = monitor.events.PY_START
    registry = {}
    message = "SPA monitored numerical block"
    visits = []

    def issue():
        warnings.warn_explicit(message, ConvergenceWarning, "spa-monitor", 7,
                               module="spa_monitor", registry=registry)

    def on_start(started_code, offset):
        if started_code is not code and mode == "released_global":
            return
        assert started_code is code
        visits.append(offset)
        if len(visits) == 1:
            issue()

    with (nullcontext() if worker else warnings.catch_warnings(record=True)) as log:
        if not worker:
            warnings.simplefilter("default", ConvergenceWarning)
        issue()
        assert registry.get((message, ConvergenceWarning, 7))
        primed_version = registry["version"]
        if not worker:
            assert [str(w.message) for w in log] == [message]
            log.clear()
        monitor.use_tool_id(tool, "SPA projection test")
        try:
            monitor.register_callback(tool, event, on_start)
            if mode == "released_global":
                monitor.set_events(tool, event)
            else:
                monitor.set_local_events(tool, code, event)
            if released:
                monitor.free_tool_id(tool)
                assert monitor.get_tool(tool) is None
            assert monitor.get_events(tool) == (event if mode == "released_global" else 0)
            assert monitor.get_local_events(tool, code) == (0 if mode == "released_global" else event)
            assert sys.gettrace() is None and sys.getprofile() is None
            if worker:
                coords, clean = _projection_coverage._worker_result(block, *args)
                recorded = None
                assert registry["version"] == primed_version
            else:
                coords, recorded = _record_warnings(lambda: block(*args))
                assert recorded == (message,)
                assert [(w.category, str(w.message)) for w in log] == [(ConvergenceWarning, message)]
                clean = None
        finally:
            if monitor.get_tool(tool) is None:
                monitor.use_tool_id(tool, "clean up released SPA projection test")
            monitor.set_events(tool, 0)
            monitor.set_local_events(tool, code, 0)
            monitor.register_callback(tool, event, None)
            monitor.free_tool_id(tool)
    np.testing.assert_array_equal(coords, rows)
    if worker:
        _, restored = _projection_coverage._worker_result(block, *args)
        assert restored is True
    assert visits
    return dict(pid=os.getpid(), clean=clean, ordinary_clean=ordinary_clean, coordinates=coords.tolist(),
                callback_visits=len(visits), code_name=code.co_qualname, released=released,
                recorded=recorded, replayed=None if worker else len(log))


def _monitored_spa_pair(mode):
    # A separate disposable interpreter for each path keeps their registries independent.
    with ProcessPoolExecutor(max_workers=1) as caller, ProcessPoolExecutor(max_workers=1) as remote:
        serial = caller.submit(_monitored_spa_block, mode, False).result()
        worker = remote.submit(_monitored_spa_block, mode, True).result()
    if serial.get("unavailable") or worker.get("unavailable"):
        pytest.skip("The installed numerical function has no Python code object")
    assert serial["pid"] != worker["pid"] and serial["coordinates"] == worker["coordinates"]
    assert serial["callback_visits"] == worker["callback_visits"]
    return dict(mode=mode, serial=serial, worker=worker)


@pytest.mark.parametrize("mode", ["local", "released_global", "released_nested", "released_unlisted"])
def test_locally_monitored_spa_block_retains_warning_gap(mode, record_testsuite_property):
    import sys
    if not hasattr(sys, "monitoring"):
        pytest.skip("Requires the CPython monitoring API")
    if mode.startswith("released") and sys.version_info >= (3, 14):
        pytest.skip("CPython 3.14 clears events and callbacks when a tool releases its ID")
    result = _monitored_spa_pair(mode)
    record_testsuite_property("spa_monitoring_" + mode, json.dumps(result, sort_keys=True))
    assert result["worker"]["ordinary_clean"] is True
    if mode != "released_unlisted":
        assert result["worker"]["clean"] is False, result
    # A freed tool can still execute on a dependency outside the documented
    # entry checks. Record the outcome without requiring an implementation
    # to overlook the warning.


def test_worker_declines_unreadable_monitoring_state(monkeypatch):
    import sys
    from supervised_nmf import _projection_coverage
    if not hasattr(sys, "monitoring"):
        pytest.skip("Requires the CPython monitoring API")

    def unavailable(*args):
        raise AssertionError("The observer invoked an application replacement")

    monkeypatch.setattr(sys.monitoring, "get_local_events", unavailable)
    assert _projection_coverage._unmonitored_projection(_projection._project_block) is False


@pytest.mark.parametrize(("module_name", "member"), [
    ("joblib.parallel", "BatchedCalls"),
    ("joblib.externals.loky.process_executor", "_CallItem"),
    ("joblib.externals.loky.backend", "reduction"),
])
@pytest.mark.parametrize("unavailable", ["missing", "invalid"])
def test_missing_joblib_detail_leaves_parallel_spa_coordinates_available(monkeypatch, module_name, member, unavailable):
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    qualify = _projection._observable_projection_job
    inspected = []

    def qualify_with_missing_detail(block, args, kwargs, *, in_worker):
        # Mask only the first qualification, before the first batch is sent.
        # Joblib itself needs these names when it serializes the actual jobs.
        if inspected:
            return False
        with monkeypatch.context() as masked:
            module = sys.modules.get(module_name)
            if unavailable == "invalid" and module is not None:
                masked.setattr(module, member, None, raising=False)
            elif module is not None:
                masked.delattr(module, member, raising=False)
            if unavailable == "missing" and member == "reduction":
                masked.setitem(sys.modules, module_name + ".reduction", None)
            result = qualify(block, args, kwargs, in_worker=in_worker)
        inspected.append(result is False)
        return result

    monkeypatch.setattr(_projection, "_observable_projection_job", qualify_with_missing_detail)
    rows = np.tile([[1., .25], [.5, 1.]], (256, 1))
    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(np.eye(2), rows, solver="scipy", workers=2,
                                              batch_size=256, native_threads=1, maxiter=None)
    np.testing.assert_array_equal(coordinates, rows)
    assert inspected == [True]
    assert receipt.state == "incomplete"


@pytest.mark.parametrize("metadata", ["missing", "none", "nonmodule", "pickler-parent", "detached-module"])
def test_optional_serializer_metadata_through_projection(metadata, tmp_path, monkeypatch, fresh_projection_workers):
    from types import ModuleType
    from joblib import parallel
    from joblib.externals.loky import backend
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    design = np.eye(2)
    expected = np.tile([[1., .25], [.5, 1.]], (256, 1))
    rows = expected
    if metadata == "detached-module":
        path = tmp_path / "rows.npy"
        np.save(path, expected)
        rows = np.asarray(np.load(path, mmap_mode="r"))
    args = (design, rows, "scipy", None, 256, 1)

    def project():
        return _projection.project_rows(design, rows, solver="scipy", workers=2,
                                        batch_size=256, native_threads=1, maxiter=None)

    def observed(state):
        with _projection_warning_coverage(observe_stock=True) as receipt:
            np.testing.assert_array_equal(project(), expected)
        assert receipt.state == state

    observed("worker_observed")  # Start the actual queue with its stock serializer.
    reduction = backend.reduction
    with monkeypatch.context() as masked:
        if metadata == "missing":
            masked.delattr(backend, "reduction")
        elif metadata == "pickler-parent":
            class Parent(reduction.get_loky_pickler()):
                __module__ = []

            class TaskPickler(Parent):
                pass

            masked.setattr(reduction, "_LokyPickler", TaskPickler)
        elif metadata == "detached-module":
            # Both public lookup paths now agree, but the queue still calls
            # the original dumps function, whose globals contain this reducer.
            detached = ModuleType(reduction.__name__)
            vars(detached).update(vars(reduction))
            sent = []

            def reduce_batch(batch):
                for function, block_args, _ in batch.items:
                    sent.append((function is _projection._project_block, block_args[0] is design,
                                 np.shares_memory(block_args[1], rows)))
                return batch.__reduce__()

            masked.setattr(reduction, "_dispatch_table", {**reduction._dispatch_table,
                                                          parallel.BatchedCalls: reduce_batch})
            masked.setattr(backend, "reduction", detached)
            masked.setitem(sys.modules, reduction.__name__, detached)
        else:
            masked.setattr(backend, "reduction", None if metadata == "none" else len)
        np.testing.assert_array_equal(project(), expected)
        observed("incomplete")
        if metadata == "detached-module":
            assert sent == [(True, True, True)] * 4  # Two original blocks on each call.
        assert _projection._observable_projection_job(_projection._project_block, args, {}, in_worker=False) is False
    observed("worker_observed")


@pytest.fixture
def warm_projection_transport(tmp_path, fresh_projection_workers):
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    expected = np.tile([[1., .25], [.5, 1.]], (256, 1))
    path = tmp_path / "rows.npy"
    np.save(path, expected)
    rows = np.asarray(np.load(path, mmap_mode="r"))
    design = np.eye(2)

    def project():
        return _projection.project_rows(design, rows, solver="scipy", workers=2,
                                        batch_size=256, native_threads=1, maxiter=None)

    with _projection_warning_coverage(observe_stock=True) as warm:
        np.testing.assert_array_equal(project(), expected)
    assert warm.state == "worker_observed"
    sent = []

    def reduce_batch(batch):
        for function, args, _ in batch.items:
            sent.append((function is _projection._project_block, args[0] is design,
                         np.shares_memory(args[1], rows)))
        return batch.__reduce__()

    def check_original_transport():
        np.testing.assert_array_equal(project(), expected)
        assert sent == [(True, True, True)] * 2
        sent.clear()
        with _projection_warning_coverage(observe_stock=True) as observed:
            np.testing.assert_array_equal(project(), expected)
        assert (observed.state, sent) == ("incomplete", [(True, True, True)] * 2)

    yield reduce_batch, check_original_transport
    with _projection_warning_coverage(observe_stock=True) as restored:
        np.testing.assert_array_equal(project(), expected)
    assert restored.state == "worker_observed"


def test_warm_projection_queue_after_serializer_modules_are_reimported(monkeypatch, warm_projection_transport):
    from importlib import import_module
    from joblib import parallel
    from joblib.externals.loky import backend

    reduce_batch, check_original_transport = warm_projection_transport
    old_queues, old_reduction = backend.queues, backend.reduction
    with monkeypatch.context() as changed:
        changed.setitem(old_reduction._dispatch_table, parallel.BatchedCalls, reduce_batch)
        for module in (old_queues, old_reduction):
            changed.delattr(backend, module.__name__.rsplit(".", 1)[-1])
            changed.delitem(sys.modules, module.__name__)
        # Reimport the installed modules together, leaving the running feeder
        # on its original function globals and its original reducer table.
        queues = import_module(old_queues.__name__)
        assert queues is backend.queues and queues is not old_queues
        assert backend.reduction is not old_reduction
        assert queues.dumps is backend.reduction.dumps and queues.dumps is not old_queues.dumps
        check_original_transport()

    assert backend.queues is sys.modules[old_queues.__name__] is old_queues
    assert backend.reduction is sys.modules[old_reduction.__name__] is old_reduction


def test_warm_projection_queue_with_detached_feeder_reducers(monkeypatch, warm_projection_transport):
    from joblib import parallel
    from joblib.externals.loky import reusable_executor

    reduce_batch, check_original_transport = warm_projection_transport
    queue = reusable_executor._executor._call_queue
    assert queue._thread.is_alive()
    feeder_reducers = queue._reducers
    with monkeypatch.context() as changed:
        # The live feeder retains the original dict after the queue attribute changes.
        changed.setattr(queue, "_reducers", feeder_reducers.copy())
        changed.setitem(feeder_reducers, parallel.BatchedCalls, reduce_batch)
        check_original_transport()


@pytest.mark.parametrize("mode", ["dict", "descriptor"])
def test_warm_projection_queue_with_pickler_dispatch_table(mode, monkeypatch, warm_projection_transport):
    from joblib import parallel
    from joblib.externals.loky.backend import reduction

    reduce_batch, check_original_transport = warm_projection_transport
    pickler = reduction.get_loky_pickler()
    inherited = pickler.__base__.dispatch_table
    assert "dispatch_table" not in vars(pickler) and parallel.BatchedCalls not in inherited
    table = {**inherited, parallel.BatchedCalls: reduce_batch}

    class InstanceTable:
        def __get__(self, instance, owner):
            # Loky reads the table from its pickler instance during construction.
            assert instance is not None
            return table

    with monkeypatch.context() as changed:
        changed.setattr(pickler, "dispatch_table", table if mode == "dict" else InstanceTable())
        check_original_transport()


def test_warm_projection_queue_with_reimported_pickler_constructor(monkeypatch, warm_projection_transport):
    from importlib import import_module
    from joblib import parallel
    from joblib.externals.loky import backend

    reduce_batch, check_original_transport = warm_projection_transport
    old = backend.reduction
    pickler = old.get_loky_pickler()
    with monkeypatch.context() as changed:
        changed.setitem(old._dispatch_table, parallel.BatchedCalls, reduce_batch)
        changed.delattr(backend, "reduction")
        changed.delitem(sys.modules, old.__name__)
        current = import_module(old.__name__)
        assert current is backend.reduction and current is not old
        assert current.get_loky_pickler().__base__ is pickler.__base__
        assert parallel.BatchedCalls not in current._dispatch_table
        # The warm feeder uses the current dumps. Its selected pickler still
        # merges the reducers from the module that defined its constructor.
        changed.setattr(backend.queues, "dumps", current.dumps)
        changed.setattr(current, "_LokyPickler", pickler)
        assert current.get_loky_pickler().__init__.__globals__ is vars(old)
        check_original_transport()


def test_unknown_serializer_metadata_preserves_projection_pickling_error(monkeypatch, fresh_projection_workers):
    from pickle import PicklingError
    from joblib.externals.loky import backend
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")

    class Unpicklable:
        def __reduce__(self):
            raise TypeError("unpicklable projection argument")

    rows = np.tile([[1., .25], [.5, 1.]], (256, 1))
    settings = dict(solver="scipy", workers=2, batch_size=256, native_threads=1)
    np.testing.assert_array_equal(_projection.project_rows(np.eye(2), rows, maxiter=None, **settings), rows)
    monkeypatch.setattr(backend, "reduction", None)
    with _projection_warning_coverage(observe_stock=True) as receipt, pytest.raises(PicklingError) as error:
        _projection.project_rows(np.eye(2), rows, maxiter=Unpicklable(), **settings)
    assert "unpicklable projection argument" in str(error.value.__cause__)
    assert receipt.state == "incomplete"


def test_observed_spa_blocks_keep_mapped_view_order(tmp_path, fresh_projection_workers):
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    original = np.arange(1600 * 3, dtype=np.float64).reshape(1600, 3) + 1.
    path = tmp_path / "rows.npy"
    for values in (original, np.asfortranarray(original)):
        np.save(path, values)
        mapped = np.load(path, mmap_mode="r")
        view = np.asarray(mapped)[1400:100:-2, ::-1]
        with _projection_warning_coverage(observe_stock=True) as receipt:
            coordinates = _projection.project_rows(np.eye(3), view, solver="scipy", workers=2,
                                                   batch_size=256, native_threads=1, maxiter=None)
        np.testing.assert_array_equal(coordinates, values[1400:100:-2, ::-1])
        assert receipt.state == "worker_observed"
        del view, mapped


def test_mapped_calibration_respects_custom_path_transport(tmp_path, monkeypatch):
    import copyreg
    from pathlib import PurePath

    path = tmp_path / "rows.npy"
    np.save(path, np.eye(2))
    mapped = np.load(path, mmap_mode="r")
    arguments = (np.eye(2), np.asarray(mapped), "scipy", None, 256, 1)

    class CustomFilename:
        def __fspath__(self):
            pytest.fail("Qualification evaluated a custom filename")

    def custom_reducer(value):
        pytest.fail("Qualification invoked a registered reducer")

    with monkeypatch.context() as changed:
        changed.setattr(mapped, "filename", CustomFilename())
        assert not _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)
    if "_raw_paths" in vars(PurePath):
        class FilenameText(str):
            def __reduce__(self):
                pytest.fail("Qualification serialized a custom path component")

        with monkeypatch.context() as changed:
            changed.setattr(mapped, "filename", type(path)(FilenameText(str(path))))
            assert not _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)
    monkeypatch.setitem(copyreg.dispatch_table, type(mapped.filename), custom_reducer)
    assert not _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)


def test_mapped_calibration_declines_custom_lookup_without_invoking_it(tmp_path, monkeypatch):
    path = tmp_path / "rows.npy"
    np.save(path, np.eye(2))
    mapped = np.load(path, mmap_mode="r")
    arguments = (np.eye(2), np.asarray(mapped), "scipy", None, 256, 1)

    def unexpected(*args):
        pytest.fail("Mapping qualification invoked a custom lookup")

    class CustomMetadata(dict):
        get = unexpected

    with monkeypatch.context() as changed:
        changed.setattr(mapped, "__dict__", CustomMetadata(vars(mapped)))
        assert not _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)

    for name in ("base", "filename", "__getattribute__"):
        with monkeypatch.context() as changed:
            changed.setattr(np.memmap, name, unexpected if name == "__getattribute__" else property(unexpected),
                            raising=False)
            assert not _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)


def test_mapped_calibration_preserves_scalar_metadata_transport(tmp_path, monkeypatch):
    import copyreg

    path = tmp_path / "rows"
    path.write_bytes(b"12345678" + np.eye(2).tobytes())
    mapped = np.memmap(path, dtype=np.float64, shape=(2, 2), mode=np.str_("r"), offset=np.int64(8))
    arguments = (np.eye(2), np.asarray(mapped), "scipy", None, 256, 1)

    def eligible():
        return _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)

    def unexpected(*args):
        pytest.fail("Qualification invoked application serialization")

    class CustomOffset(int):
        __radd__ = unexpected

    with monkeypatch.context() as changed:
        changed.setattr(mapped, "offset", CustomOffset(8))
        assert not eligible()
    with monkeypatch.context() as changed:
        changed.delattr(mapped, "filename")
        assert not eligible()
    for cls in (np.int64, type(np.dtype(np.int64)), np.str_, type(np.dtype(np.str_))):
        with monkeypatch.context() as changed:
            changed.setitem(copyreg.dispatch_table, cls, unexpected)
            assert not eligible()


@pytest.mark.parametrize("displacement", [0, 8, 2**31])
def test_mapped_offset_transport_matches_numpy_scalar_promotion(displacement):
    # Represent a block after a 2 GiB boundary without mapping a 2 GiB file.
    for code in "?" + np.typecodes["AllInteger"]:
        offset = np.dtype(code).type(1)
        try:
            transported = displacement + offset
        except OverflowError:
            expected = ()
        else:
            expected = (type(transported), type(transported.dtype))
        assert _projection._mapped_offset_types(displacement, offset) == expected, code


def test_mapped_offset_uses_low_address_of_reversed_block(tmp_path, monkeypatch):
    path = tmp_path / "strided"
    rows = np.arange(64, dtype=np.float64)
    path.write_bytes(b"12345678" + rows.tobytes())
    mapped = np.memmap(path, dtype=rows.dtype, mode="r", offset=np.int64(8), shape=(16, 4))
    block = np.asarray(mapped)[9:2:-2, 3:0:-1]
    observed = []
    original = _projection._mapped_offset_types

    def record(displacement, offset):
        observed.append(displacement)
        return original(displacement, offset)

    monkeypatch.setattr(_projection, "_mapped_offset_types", record)
    arguments = (np.eye(3), block, "scipy", None, 256, 1)
    prepared = _projection._observable_projection_job(_projection._project_block, arguments, {}, in_worker=False)
    assert observed == [(3 * 4 + 1) * rows.itemsize]
    np.testing.assert_array_equal(prepared[1], block)


def test_mapped_offset_preserves_reducer_for_reversed_root(tmp_path, monkeypatch):
    import copyreg

    path = tmp_path / "reversed-root"
    path.write_bytes(bytes(4096))
    mapped = np.memmap(path, dtype=np.float64, mode="r", offset=np.uint32(2048), shape=(64, 2))
    # The map starts before the first row. Reversing the root's row stride
    # keeps all its elements inside the mapping on both hosts.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Setting the strides.*", category=DeprecationWarning)
        mapped.strides = (-16, 8)
    block = np.asarray(mapped)[4:8]
    # Root's lowest address is row 63. The block's lowest address is row 7.
    transported = (63 - 7) * 16 + mapped.offset

    def unexpected(*args):
        pytest.fail("Qualification invoked a registered offset reducer")

    monkeypatch.setitem(copyreg.dispatch_table, type(transported), unexpected)
    args = (np.eye(2), block, "scipy", None, 256, 1)
    assert not _projection._observable_projection_job(_projection._project_block, args, {}, in_worker=False)


def test_mapped_spa_preserves_registered_loky_filename_reducer(tmp_path, monkeypatch, fresh_projection_workers):
    from joblib import parallel, register_parallel_backend
    from joblib._parallel_backends import LokyBackend
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    path = tmp_path / "registered-backend.npy"
    rows = np.tile([[1., .25], [.5, 1.]], (256, 1))
    np.save(path, rows)
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    mapped.filename = path  # Exercise a Path reducer on all supported NumPy versions.
    calls = []

    def reduce_filename(filename):
        calls.append(filename)
        return str, (os.fspath(filename),)

    def factory(**options):
        return LokyBackend(forward_reducers={type(path): reduce_filename}, **options)

    # The factory returns a real LokyBackend with a queue-specific reducer.
    monkeypatch.setattr(parallel, "BACKENDS", parallel.BACKENDS.copy())
    register_parallel_backend("loky", factory)
    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(np.eye(2), np.asarray(mapped), solver="scipy",
                                               workers=2, batch_size=256, native_threads=1, maxiter=None)
    assert path in calls
    np.testing.assert_array_equal(coordinates, rows)
    assert receipt.state == "incomplete"


def test_large_copy_on_write_spa_blocks_use_private_values(tmp_path, monkeypatch, fresh_projection_workers):
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    batch, width = 256, 513
    path = tmp_path / "rows.npy"
    np.save(path, np.zeros((2 * batch, width)))
    mapped = np.load(path, mmap_mode="c")
    index = np.arange(2 * batch)
    expected = np.column_stack((index + 1., 2. * batch - index))
    mapped[:, :2] = expected
    assert mapped[:batch].nbytes > 1024**2
    # The design selects the first two features, so their nonnegative values
    # are the unique NNLS solution for every row, including both block edges.
    design = np.eye(width, 2)

    # Keep the real Joblib backend alive through inspection of its temporary
    # files. No serializer, worker function, or warning hook is replaced.
    temp_folder = tmp_path / "joblib"
    temp_folder.mkdir()
    monkeypatch.setenv("JOBLIB_TEMP_FOLDER", str(temp_folder))
    run_jobs = _projection._run_projection_jobs

    def inspect_transport(parallel, jobs):
        with parallel:
            result = run_jobs(parallel, jobs)
            assert any(p.is_file() and p.stat().st_size > 1024**2 for p in temp_folder.rglob("*"))
            return result

    monkeypatch.setattr(_projection, "_run_projection_jobs", inspect_transport)
    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(design, np.asarray(mapped), solver="scipy", workers=2,
                                               batch_size=batch, native_threads=1, maxiter=None)
    np.testing.assert_array_equal(coordinates, expected)
    assert receipt.state == "worker_observed"
    assert not np.any(np.load(path, allow_pickle=False))


def _spa_window_holder(window):
    owner = window
    while type(owner) is np.ndarray:
        owner = owner.base
    if type(owner).__name__ != "DummyArray":
        pytest.skip("This NumPy layout does not use a stride-view holder")
    return owner


@pytest.mark.parametrize("change", ["base", "__getattr__", "__getattribute__", "__class__",
                                    "instance-dict", "non-string-key", "opaque-base", "missing-base"])
def test_spa_window_eligibility_declines_changed_holder_without_callbacks(change, monkeypatch):
    data = np.arange(12, dtype=np.float64)
    window = np.lib.stride_tricks.sliding_window_view(data, 2)
    holder = _spa_window_holder(window)
    args = (np.eye(2), window, "scipy", None, 256, 1)

    def unexpected(*args):
        pytest.fail("Stride-view qualification invoked application code")

    class Metadata(dict):
        get = unexpected

    class OpaqueOwner:
        base = property(unexpected)
        __class__ = property(unexpected)

    state = vars(holder)
    if change == "instance-dict":
        monkeypatch.setattr(holder, "__dict__", Metadata(state))
    elif change == "non-string-key":
        # A dict lookup can call a stored key's equality on a hash collision.
        class Key:
            def __hash__(self):
                return hash("base")

            __eq__ = unexpected

        monkeypatch.setattr(holder, "__dict__", {Key(): data})
    elif change == "opaque-base":
        monkeypatch.setitem(state, "base", OpaqueOwner())
    elif change == "missing-base":
        monkeypatch.delitem(state, "base")
    elif change == "__class__":
        # type.__setattr__ reserves this name for metaclass assignment. Bind a
        # holder defined with the property, as it would appear to a consumer
        # importing NumPy after that class was customized.
        class AlteredHolder:
            __class__ = property(unexpected)

        original_type = type(holder)
        monkeypatch.setattr(sys.modules[original_type.__module__], "DummyArray", AlteredHolder)
        object.__dict__["__class__"].__set__(holder, AlteredHolder)
    else:
        replacement = property(unexpected) if change == "base" else unexpected
        monkeypatch.setattr(type(holder), change, replacement, raising=False)
    assert _projection._observable_projection_job(_projection._project_block, args, {}, in_worker=False) is False


def test_spa_window_eligibility_terminates_on_cyclic_base(monkeypatch):
    data = np.arange(12, dtype=np.float64)
    window = np.lib.stride_tricks.sliding_window_view(data, 2)
    holder = _spa_window_holder(window)
    args = (np.eye(2), window, "scipy", None, 256, 1)
    # The data allocation stays alive while a public view points back to itself
    # through its mutable NumPy holder. Bound inspection so a regression fails
    # promptly on both Windows and Linux.
    monkeypatch.setitem(vars(holder), "base", window)
    read_base = _projection._window_base
    visits = 0

    def bounded_read(owner):
        nonlocal visits
        visits += 1
        assert visits <= 8, "Stride-view eligibility kept following a base cycle"
        return read_base(owner)

    monkeypatch.setattr(_projection, "_window_base", bounded_read)
    assert _projection._observable_projection_job(_projection._project_block, args, {}, in_worker=False) is False


@pytest.mark.parametrize("layout", ["owned-window", "stdlib-ndarray", "stdlib-frombuffer"])
def test_spa_value_transport_keeps_original_view_and_ignores_holder_reducers(layout, monkeypatch):
    import copyreg

    data = np.arange(12, dtype=np.float64)
    with ExitStack() as stack:
        if layout == "owned-window":
            rows = np.lib.stride_tricks.sliding_window_view(data, 2)[::-1]
            transport_owner = type(_spa_window_holder(rows))
        else:
            region = stack.enter_context(mmap.mmap(-1, data.nbytes))
            region[:] = data.tobytes()
            if layout == "stdlib-ndarray":
                rows = np.ndarray((6, 2), dtype=data.dtype, buffer=region)[::-1]
                transport_owner = mmap.mmap
            else:
                rows = np.frombuffer(region, dtype=data.dtype).reshape(6, 2)[::-1]
                transport_owner = memoryview

        def unexpected(value):
            pytest.fail("Joblib transports the array values without serializing this owner")

        monkeypatch.setitem(copyreg.dispatch_table, transport_owner, unexpected)
        args = (np.eye(2), rows, "scipy", None, 256, 1)
        prepared = _projection._observable_projection_job(_projection._project_block, args, {}, in_worker=False)
        try:
            assert prepared and prepared[0] is args[0] and prepared[1] is rows
        finally:
            # Release the frombuffer view's export before closing the region.
            del prepared, args, rows


@pytest.mark.parametrize("mapped", [False, True], ids=["owned-window", "mapped-window"])
def test_transient_loky_factory_keeps_original_projection_jobs(mapped, tmp_path, monkeypatch,
                                                               fresh_projection_workers):
    from joblib import parallel, register_parallel_backend
    from joblib._parallel_backends import LokyBackend
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    expected = np.tile([[1., .25], [.5, 1.]], (256, 1))
    flat = expected.reshape(-1)
    if mapped:
        filename = tmp_path / "training.npy"
        np.save(filename, flat)
        flat = np.load(filename, mmap_mode="r")
    rows = np.lib.stride_tricks.sliding_window_view(flat, 2)[::2]
    factories = []
    sent = []

    def reduce_batch(batch):
        for function, args, _ in batch.items:
            sent.append((function is _projection._project_block, np.shares_memory(args[1], rows)))
        return batch.__reduce__()

    def factory(**options):
        factories.append(True)
        register_parallel_backend("loky", LokyBackend)
        return LokyBackend(forward_reducers={parallel.BatchedCalls: reduce_batch}, **options)

    monkeypatch.setattr(parallel, "BACKENDS", parallel.BACKENDS.copy())
    register_parallel_backend("loky", factory)
    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(np.eye(2), rows, solver="scipy", workers=2,
                                               batch_size=256, native_threads=1, maxiter=None)
    np.testing.assert_array_equal(coordinates, expected)
    assert factories == [True]
    assert sent == [(True, True), (True, True)]
    assert receipt.state == "incomplete"


@pytest.mark.parametrize("custom", [False, True], ids=["stock", "custom"])
def test_sequential_loky_downgrade_records_no_projection_handoff(custom, monkeypatch):
    from joblib import Parallel, parallel_config
    from joblib._parallel_backends import LokyBackend
    from supervised_nmf._projection_coverage import _projection_warning_coverage, _run_projection_jobs

    class CallerBackend(LokyBackend):
        def configure(self, **options):
            return 1

    if custom:
        from joblib import parallel
        monkeypatch.setitem(parallel.BACKENDS, "loky", CallerBackend)

    rows = np.eye(2)
    args = (rows, rows, "scipy", None, 256, 1)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        with _projection_warning_coverage(observe_stock=True) as receipt:
            result = _run_projection_jobs(Parallel(n_jobs=2 if custom else 1), [(_projection._project_block, args, {})])
    np.testing.assert_array_equal(result[0], rows)
    assert receipt.state == "no_handoff_observed"


@pytest.mark.parametrize("mapped", [False, True], ids=["owned", "private-mapping"])
def test_loky_idle_timeout_preserves_projection_observation(mapped, tmp_path, monkeypatch,
                                                            fresh_projection_workers):
    from joblib import parallel, register_parallel_backend
    from joblib._parallel_backends import LokyBackend
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    expected = np.tile([[1., .25], [.5, 1.]], (256, 1))
    if mapped:
        path = tmp_path / "private.npy"
        np.save(path, np.zeros_like(expected))
        mapping = np.load(path, mmap_mode="c")
        mapping[:] = expected
        rows = np.asarray(mapping)
    else:
        rows = expected

    selected = []

    def factory(**options):
        backend = LokyBackend(idle_worker_timeout=60, **options)
        selected.append(backend)
        return backend

    monkeypatch.setattr(parallel, "BACKENDS", parallel.BACKENDS.copy())
    register_parallel_backend("loky", factory)
    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(np.eye(2), rows, solver="scipy", workers=2,
                                               batch_size=256, native_threads=1, maxiter=None)
    np.testing.assert_array_equal(coordinates, expected)
    assert len(selected) == 1 and selected[0].backend_kwargs["idle_worker_timeout"] == 60
    assert receipt.state == "worker_observed"
    if mapped:
        assert not np.any(np.load(path, allow_pickle=False))


def test_global_loky_batch_reducer_sees_original_mapped_projection(tmp_path, monkeypatch,
                                                                   fresh_projection_workers):
    from joblib import parallel
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    path = tmp_path / "mapped.npy"
    expected = np.tile([[1., .25], [.5, 1.]], (256, 1))
    np.save(path, expected)
    rows = np.asarray(np.load(path, mmap_mode="r"))
    design = np.eye(2)
    sent = []

    def reduce_batch(batch):
        for function, args, _ in batch.items:
            sent.append((function is _projection._project_block, args[0] is design,
                         np.shares_memory(args[1], rows)))
        return batch.__reduce__()

    # This registration applies to the serializer used by a stock Loky queue.
    monkeypatch.setattr(reduction, "_dispatch_table", reduction._dispatch_table.copy())
    reduction.register(parallel.BatchedCalls, reduce_batch)
    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(design, rows, solver="scipy", workers=2,
                                               batch_size=256, native_threads=1, maxiter=None)
    np.testing.assert_array_equal(coordinates, expected)
    assert sent == [(True, True, True), (True, True, True)]
    assert receipt.state == "incomplete"


def test_unrelated_reducer_key_preserves_original_projection_jobs(monkeypatch, fresh_projection_workers):
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _DispatchedBlock, _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")

    class CollidingKey(type):
        def __hash__(cls):
            return hash(_DispatchedBlock)

        def __eq__(cls, other):
            if other is _DispatchedBlock:
                raise AssertionError("Observation compared its wrapper with an unrelated reducer key")
            return cls is other

    class Unrelated(metaclass=CollidingKey):
        pass

    def unexpected(value):
        raise AssertionError("The original projection never serializes this type")

    def project(values):
        return _projection.project_rows(np.eye(2), values, solver="scipy", workers=2,
                                        batch_size=256, native_threads=1, maxiter=None)

    rows = np.tile([[1., .25], [.5, 1.]], (256, 1))
    with _projection_warning_coverage(observe_stock=True) as stock:
        np.testing.assert_array_equal(project(rows), rows)
    assert stock.state == "worker_observed"
    with monkeypatch.context() as changed:
        changed.setattr(reduction, "_dispatch_table", reduction._dispatch_table.copy())
        reduction.register(Unrelated, unexpected)
        np.testing.assert_array_equal(project(rows), rows)
        with _projection_warning_coverage(observe_stock=True) as receipt:
            np.testing.assert_array_equal(project(rows), rows)
        assert receipt.state == "incomplete"
        rows[-1, 0] = np.nan
        with _projection_warning_coverage(observe_stock=True), pytest.raises(ValueError, match="finite values"):
            project(rows)


def test_detached_cloudpickle_namespace_cannot_hide_by_value_registration(monkeypatch):
    from types import ModuleType
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._neighbors import _stock_task_reducers
    from supervised_nmf._projection_coverage import _DispatchedBlock

    source = sys.modules[reduction.get_loky_pickler().__base__.__module__]
    watched = sys.modules[_DispatchedBlock.__module__]
    assert _stock_task_reducers((_DispatchedBlock,), ())
    monkeypatch.setattr(source, "_PICKLE_BY_VALUE_MODULES", source._PICKLE_BY_VALUE_MODULES.copy())
    source.register_pickle_by_value(watched)
    assert not _stock_task_reducers((_DispatchedBlock,), ())

    detached = ModuleType(source.__name__)
    vars(detached).update(vars(source))
    detached._PICKLE_BY_VALUE_MODULES = set()
    monkeypatch.setitem(sys.modules, source.__name__, detached)
    # The real Pickler still reads its original function globals.
    assert source._is_registered_pickle_by_value(watched)
    assert not _stock_task_reducers((_DispatchedBlock,), ())


def _exercise_nested_backend_reducer(level, selected, directory):
    from joblib import parallel
    from joblib._parallel_backends import SequentialBackend, ThreadingBackend
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    active, _ = parallel.get_active_backend()
    assert active.nesting_level == level
    if level:
        assert type(active) is ThreadingBackend
    used = ThreadingBackend if level == 0 else SequentialBackend
    unused = SequentialBackend if level == 0 else ThreadingBackend
    markers = []
    row = np.arange(512, dtype=np.float64)
    rows = np.column_stack((row, row[::-1]))

    def project():
        with _projection_warning_coverage(observe_stock=True) as receipt:
            coords = _projection.project_rows(np.eye(2), rows, solver="scipy", workers=2,
                                              batch_size=256, native_threads=1, maxiter=None)
        np.testing.assert_array_equal(coords, rows)
        return receipt.state

    def reconstruct(backend_class, nesting_level, marker):
        # Joblib reconstructs the nested backend while unpickling its batch,
        # before it invokes any numerical block inside that batch.
        assert warnings._showwarnmsg.__name__ == "_showwarnmsg"
        with warnings.catch_warnings(record=True) as delivered:
            warnings.warn_explicit("nested backend reconstruction", ConvergenceWarning,
                                   "nested-backend", 1, registry=None)
        message, = delivered
        assert message.category is ConvergenceWarning and str(message.message) == "nested backend reconstruction"
        marker.write_text(str(os.getpid()), encoding="ascii")
        return backend_class(nesting_level=nesting_level)

    def reduce_backend(backend):
        assert type(backend) is used and backend.nesting_level == level + 1
        marker = directory / f"reconstruction-{len(markers)}"
        markers.append(marker)
        return reconstruct, (type(backend), backend.nesting_level, marker)

    before = project()
    with patch.object(reduction, "_dispatch_table", reduction._dispatch_table.copy()):
        reduction.register(used if selected else unused, reduce_backend)
        changed = project()
    restored = project()
    children = [int(marker.read_text(encoding="ascii")) for marker in markers]
    return os.getpid(), children, (before, changed, restored)


@pytest.fixture(params=[0, 1], ids=["first-level", "deeper"])
def nested_projection(request, tmp_path, fresh_projection_workers):
    from joblib import Parallel, delayed, parallel_config

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    level = request.param

    def run(selected):
        if level:
            # An outer Loky task gives the inner project_rows call Joblib's
            # genuine level-one backend. Its own Loky batches then carry a
            # SequentialBackend into a second generation of worker processes.
            with parallel_config(backend="loky", inner_max_num_threads=1):
                result, = Parallel(n_jobs=2)([delayed(_exercise_nested_backend_reducer)(level, selected, tmp_path)])
            assert result[0] != os.getpid()
        else:
            result = _exercise_nested_backend_reducer(level, selected, tmp_path)
        caller, children, states = result
        assert all(child != caller and child != os.getpid() for child in children)
        return children, states

    return run


def test_nested_loky_backend_reducer_preserves_warning_coverage(nested_projection):
    children, states = nested_projection(True)
    assert children
    assert states == ("worker_observed", "incomplete", "worker_observed")


def test_unused_nested_loky_backend_reducer_preserves_observation(nested_projection):
    children, states = nested_projection(False)
    assert children == []
    assert states == ("worker_observed", "worker_observed", "worker_observed")


def test_nested_backend_reconstruction_keeps_spa_refit_provisional(tmp_path, monkeypatch, fresh_projection_workers):
    from joblib._parallel_backends import ThreadingBackend
    from joblib.externals.loky.backend import reduction

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    parent_pids = []

    def restore_backend(nesting_level):
        # The nested backend is reconstructed before Joblib calls the numerical block.
        with warnings.catch_warnings(record=True) as delivered:
            warnings.simplefilter("always", ConvergenceWarning)
            warnings.warn_explicit("nested backend reconstruction", ConvergenceWarning,
                                   "spa-nested-backend", 1, registry={})
        assert [record.category for record in delivered] == [ConvergenceWarning]
        (tmp_path / f"worker-{os.getpid()}").touch()
        return ThreadingBackend(nesting_level=nesting_level)

    def reduce_backend(backend):
        parent_pids.append(os.getpid())
        return restore_backend, (backend.nesting_level,)

    monkeypatch.setitem(reduction._dispatch_table, ThreadingBackend, reduce_backend)
    # Each fold uses 256 rows per phase. Only the first candidate's 512-row refit dispatches.
    X, y = calibration_data(512)
    result = evaluation.calibration_search(model(2), {"projection_workers": [2, 1]}, X, y,
                                           cv=2, threads=1, seed=17)
    worker_pids = {int(path.name.removeprefix("worker-")) for path in tmp_path.glob("worker-*")}
    assert set(parent_pids) == {os.getpid()}
    assert worker_pids and os.getpid() not in worker_pids

    parallel, serial = result.report["candidates"]
    serial_scores = [fold["score"] for fold in serial["folds"]]
    assert [fold["score"] for fold in parallel["folds"]] == serial_scores == [1., 1.]
    assert parallel["valid"] and serial["valid"]
    attempts = result.report["final_fit_attempts"]
    assert [entry["status"] for entry in attempts] == ["provisional_worker_warning_coverage", "valid"]
    first, second = attempts
    assert first["projection_warning_coverage"] == {"training": "incomplete"}
    assert second["projection_warning_coverage"] == {"training": "no_handoff_observed"}
    assert result.report["selected_candidate_index"] == 1
    assert result.estimator.projection_workers == 1


def _record_nested_reconstruction_warning(marker):
    assert warnings._showwarnmsg.__name__ == "_showwarnmsg"
    with warnings.catch_warnings(record=True) as delivered:
        warnings.warn_explicit("reconstructed nested transport", ConvergenceWarning,
                               "nested-transport", 1, registry=None)
    assert [item.category for item in delivered] == [ConvergenceWarning]
    with open(marker, "x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))


def _restore_nested_class(module, qualified_name, marker):
    from importlib import import_module

    cls = import_module(module)
    for part in qualified_name.split("."):
        cls = getattr(cls, part)
    if marker is not None:
        _record_nested_reconstruction_warning(marker)
    return cls


def _project_nested_transport(design, rows):
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    with _projection_warning_coverage(observe_stock=True) as receipt:
        coordinates = _projection.project_rows(design, rows, solver="scipy", workers=2,
                                               batch_size=256, native_threads=1, maxiter=None)
    np.testing.assert_array_equal(coordinates, rows)
    return receipt.state


def test_nested_backend_class_reducer_preserves_warning_coverage(tmp_path, monkeypatch, fresh_projection_workers):
    from abc import ABCMeta
    from joblib._parallel_backends import ThreadingBackend
    from joblib.externals.loky.backend import reduction

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    markers = []

    def reduce_class(cls):
        marker = None
        if cls is ThreadingBackend:
            marker = tmp_path / f"backend-class-{len(markers)}"
            markers.append(marker)
        # Passing the class itself back to the pickler would recurse.
        return _restore_nested_class, (cls.__module__, cls.__qualname__, os.fspath(marker) if marker else None)

    row = np.arange(512, dtype=np.float64)
    rows = np.column_stack((row, row[::-1]))
    design = np.eye(2)
    assert _project_nested_transport(design, rows) == "worker_observed"
    with monkeypatch.context() as changed:
        changed.setitem(reduction._dispatch_table, ABCMeta, reduce_class)
        state = _project_nested_transport(design, rows)
    assert markers and all(int(marker.read_text(encoding="ascii")) != os.getpid() for marker in markers)
    assert _project_nested_transport(design, rows) == "worker_observed"
    assert state == "incomplete"


def _restore_late_nested_backend(marker, level):
    from joblib._parallel_backends import ThreadingBackend

    _record_nested_reconstruction_warning(marker)
    return ThreadingBackend(nesting_level=level)


@pytest.mark.parametrize("change", ["instance-submit", "batch-initializer"])
def test_later_nested_backend_replacement_preserves_original_projection(change, tmp_path, monkeypatch,
                                                                       fresh_projection_workers):
    from joblib import parallel, register_parallel_backend
    from joblib._parallel_backends import LokyBackend, ThreadingBackend

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    row = np.arange(512, dtype=np.float64)
    source = tmp_path / "rows.npy"
    np.save(source, np.column_stack((row, row[::-1])))
    rows = np.asarray(np.load(source, mmap_mode="r", allow_pickle=False))
    design = np.eye(2)
    marker = tmp_path / "second-batch"
    batches = []

    class WarnOnLoad:
        def __reduce__(self):
            return _restore_late_nested_backend, (os.fspath(marker), 1)

    def inspect_batch(batch):
        assert type(batch._backend) is ThreadingBackend and batch._backend.nesting_level == 1
        batches.append([(fn is _projection._project_block, args[0] is design, np.shares_memory(args[1], rows))
                        for fn, args, _ in batch.items])
        if len(batches) == 2:
            batch._backend = WarnOnLoad()

    def factory(**options):
        backend = LokyBackend(**options)
        stock_submit = backend.submit

        def submit(batch, callback=None):
            inspect_batch(batch)
            return stock_submit(batch, callback=callback)

        backend.submit = submit
        return backend

    stock_init = parallel.BatchedCalls.__init__

    def init(batch, *args, **kwargs):
        stock_init(batch, *args, **kwargs)
        inspect_batch(batch)

    assert _project_nested_transport(design, rows) == "worker_observed"
    with monkeypatch.context() as changed:
        if change == "instance-submit":
            changed.setattr(parallel, "BACKENDS", parallel.BACKENDS.copy())
            register_parallel_backend("loky", factory)
        else:
            changed.setattr(parallel.BatchedCalls, "__init__", init)
        state = _project_nested_transport(design, rows)
    assert int(marker.read_text(encoding="ascii")) != os.getpid()
    assert _project_nested_transport(design, rows) == "worker_observed"
    assert state == "incomplete"
    assert batches == [[(True, True, True)], [(True, True, True)]]


def test_mixed_nested_batches_preserve_order_and_incomplete_coverage(tmp_path, monkeypatch,
                                                                    fresh_projection_workers):
    from joblib import Parallel, parallel, parallel_config
    from joblib._parallel_backends import SequentialBackend
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _projection_warning_coverage, _run_projection_jobs

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    disk = np.arange(1024, dtype=np.float64).reshape(512, 2)
    path = tmp_path / "mixed.npy"
    np.save(path, disk)
    rows = np.asarray(np.load(path, mmap_mode="c", allow_pickle=False))
    rows += 2048
    design = np.eye(2)
    marker = tmp_path / "sequential-reconstruction"
    replies = []

    def reconstruct(level):
        _record_nested_reconstruction_warning(marker)
        return SequentialBackend(nesting_level=level)

    def reduce_sequential(backend):
        assert backend.nesting_level == 2
        return reconstruct, (backend.nesting_level,)

    with _projection_warning_coverage(observe_stock=True) as receipt:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            pool = Parallel(n_jobs=2, batch_size=1, pre_dispatch=1)

            def jobs():
                yield _projection._project_block, (design, rows[:256], "scipy", None, 256, 1), {}
                # With one job prefetched this iterator resumes after the first
                # result. The unmodified selector now creates a SequentialBackend.
                assert pool.n_completed_tasks == 1 and pool._backend.nesting_level == 0
                pool._backend.nesting_level = 1
                yield _projection._project_block, (design, rows[256:], "scipy", None, 256, 1), {}

            # Read the completed worker replies in Joblib's ordered retrieval loop.
            # The selector, batch builder, submit method and worker code remain stock.
            get_result = parallel.BatchCompletionCallBack.get_result

            def read_result(tracker, timeout):
                values = get_result(tracker, timeout)
                if tracker.parallel is pool:
                    only, = values
                    replies.append((type(only) is tuple and only[-1] is True, type(only) is np.ndarray))
                return values

            with monkeypatch.context() as changed:
                changed.setitem(reduction._dispatch_table, SequentialBackend, reduce_sequential)
                changed.setattr(parallel.BatchCompletionCallBack, "get_result", read_result)
                first, second = _run_projection_jobs(pool, jobs())
        # Qualified mapped transport sends private values. The original raw
        # Joblib task reopens the file, independently identifying the second path.
        np.testing.assert_array_equal(first, rows[:256])
        np.testing.assert_array_equal(second, disk[256:])
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), disk)
        assert replies == [(True, False), (False, True)]
        assert int(marker.read_text(encoding="ascii")) != os.getpid()
        assert receipt.state == "incomplete"
        assert _project_nested_transport(design, rows) == "worker_observed"
    assert receipt.state == "incomplete"


def _one_mapped_projection(tmp_path):
    path = tmp_path / "one-job.npy"
    np.save(path, np.arange(512, dtype=np.float64).reshape(256, 2))
    return np.eye(2), np.asarray(np.load(path, mmap_mode="r", allow_pickle=False))


def _run_one_mapped_projection(pool, design, rows, observe):
    from supervised_nmf._projection_coverage import _projection_warning_coverage, _run_projection_jobs

    job = (_projection._project_block, (design, rows, "scipy", None, 256, 1), {})
    if observe:
        with _projection_warning_coverage(observe_stock=True) as receipt:
            coordinates, = _run_projection_jobs(pool, [job])
        state = receipt.state
    else:
        coordinates, = pool([job])
        state = None
    np.testing.assert_array_equal(coordinates, rows)
    return state


def _original_mapped_job(items, design, rows):
    (block, arguments, _), = items
    return (block is _projection._project_block, arguments[0] is design, arguments[1] is rows)


def _restore_complete_loky_batch(cls, state, marker):
    _record_nested_reconstruction_warning(marker)
    batch = object.__new__(cls)
    vars(batch).update(state)
    batch._reducer_callback = None
    return batch


@pytest.mark.parametrize("reducer_mode", ["native-reduction", "full-state"])
def test_rotating_executor_preserves_projection_transport(reducer_mode, tmp_path, fresh_projection_workers):
    from concurrent.futures import ThreadPoolExecutor
    from joblib import Parallel, delayed, parallel, parallel_config
    from joblib._parallel_backends import LokyBackend
    from joblib.executor import get_memmapping_executor
    from joblib.externals.loky import reusable_executor

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    design, rows = _one_mapped_projection(tmp_path)
    forwarded = []
    native_callbacks = []
    field_records = []
    expected_ids = []
    markers = []

    class RebuildBackend:
        def __reduce__(self):
            marker = tmp_path / f"replacement-worker-{len(markers)}"
            markers.append(marker)
            return _restore_late_nested_backend, (os.fspath(marker), 1)

    def reduce_replacement_batch(batch):
        forwarded.append(_original_mapped_job(batch.items, design, rows))
        # Preserve Joblib's real reducer callback and original numerical jobs.
        callback = batch._reducer_callback
        native_callbacks.append(callback.__code__.co_freevars == ("self",)
                                and [id(callback), id(callback.__closure__[0].cell_contents)] == expected_ids[:2])
        if reducer_mode == "full-state":
            # An application can copy the whole state rather than delegate to
            # Joblib's five-argument constructor. Keep every provider field.
            state = vars(batch).copy()
            state.pop("_reducer_callback")()
            field_records.append((tuple(sorted(state)), id(state["_pickle_cache"]) == expected_ids[2],
                                  state["_size"], state["_n_jobs"], type(state["_backend"]).__name__))
            marker = tmp_path / f"complete-state-worker-{len(markers)}"
            markers.append(marker)
            return _restore_complete_loky_batch, (type(batch), state, os.fspath(marker))
        constructor, (items, (_, jobs), callback, cache) = batch.__reduce__()
        return constructor, (items, (RebuildBackend(), jobs), callback, cache)

    if reducer_mode == "full-state":
        # Establish native transport through this same reducer before the race.
        with parallel_config(backend="loky", inner_max_num_threads=1,
                             forward_reducers={parallel.BatchedCalls: reduce_replacement_batch}):
            native = Parallel(n_jobs=2)

            def original_jobs():
                expected_ids[:] = [id(native._reducer_callback), id(native), id(native._pickle_cache)]
                yield _projection._project_block, (design, rows, "scipy", None, 256, 1), {}

            coordinates, = native(original_jobs())
        np.testing.assert_array_equal(coordinates, rows)
        assert forwarded == [(True, True, True)] and native_callbacks == [True]
        assert len(markers) == 1 and int(markers[0].read_text(encoding="ascii")) != os.getpid()
        ordinary_fields, = field_records
        assert ordinary_fields[1:] == (True, 1, None, "ThreadingBackend")
        forwarded.clear()
        native_callbacks.clear()
        field_records.clear()

    with (parallel_config(backend="loky", inner_max_num_threads=1),
          Parallel(n_jobs=2, batch_size=1) as pool, ThreadPoolExecutor(max_workers=1) as coordinator):
        old = pool._backend._workers
        warm_pid, = pool([delayed(os.getpid)()])
        assert warm_pid != os.getpid() and old._executor_manager_thread is not None
        assert _run_one_mapped_projection(pool, design, rows, True) == "worker_observed"
        request = []
        locked = []
        submit_code = LokyBackend.submit.__code__

        def rotate():
            return get_memmapping_executor(
                2, forward_reducers={parallel.BatchedCalls: reduce_replacement_batch},
                env=pool._backend._prepare_worker_env(2), context_id=pool._id)

        def at_submit(frame, event, value):
            if (event == "call" and frame.f_code is submit_code
                    and frame.f_locals["self"] is pool._backend):
                # Only IDs enter the replacement reducer's closure. The live
                # Parallel object contains locks and cannot be sent to a child.
                expected_ids[:] = [id(pool._reducer_callback), id(pool), id(pool._pickle_cache)]
                if request:
                    return
                # At entry to native submission the observation adapter has
                # already decided which task to send. Run a real singleton
                # rotation on a separate thread. If admission and submission
                # share Loky's lock, the first task legitimately uses the old queue.
                locked.append(old._submit_resize_lock._is_owned())
                request.append(coordinator.submit(rotate))
                if not locked[0]:
                    request[0].result(timeout=60)

        def run():
            previous = sys.getprofile()
            try:
                sys.setprofile(at_submit)
                return _run_one_mapped_projection(pool, design, rows, True)
            finally:
                sys.setprofile(previous)

        race = run()
        replacement = request[0].result(timeout=60)
        assert old._flags.shutdown and pool._backend._workers is old
        assert reusable_executor._executor is replacement and old is not replacement
        first = list(forwarded)
        # Always execute a second call through the warmed, now-stale handle.
        # Loky itself forwards it to the replacement queue's private reducer.
        stale = run()
    assert forwarded[len(first):] == [(True, True, True)] and stale == "incomplete"
    assert native_callbacks == [True] * len(forwarded)
    if reducer_mode == "full-state":
        assert field_records == [ordinary_fields] * len(forwarded)
    assert markers and all(int(marker.read_text(encoding="ascii")) != os.getpid() for marker in markers)
    if first:
        assert first == [(True, True, True)] and race == "incomplete"
    else:
        assert locked == [True] and race in ("worker_observed", "incomplete")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        assert _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, True) == "worker_observed"


@pytest.mark.parametrize("hook", ["setattr", "len"])
def test_mutable_batch_provider_keeps_original_projection(hook, tmp_path, monkeypatch, fresh_projection_workers):
    from joblib import Parallel, parallel, parallel_config

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    design, rows = _one_mapped_projection(tmp_path)
    seen = []
    markers = []
    stock_len = parallel.BatchedCalls.__len__
    dispatch_code = Parallel._dispatch.__code__

    class RebuildBackend:
        def __reduce__(self):
            marker = tmp_path / f"provider-worker-{len(markers)}"
            markers.append(marker)
            return _restore_late_nested_backend, (os.fspath(marker), 1)

    def set_attribute(batch, name, value):
        if name == "items":
            seen.append(_original_mapped_job(value, design, rows))
            if "items" in vars(batch):
                # Native construction assigns items once. Reassigning a clone
                # after its copied state is present has different provider effects.
                vars(batch)["_backend"] = RebuildBackend()
        object.__setattr__(batch, name, value)

    def length(batch):
        if sys._getframe(1).f_code is dispatch_code:
            seen.append(_original_mapped_job(batch.items, design, rows))
            batch._backend = RebuildBackend()
        return stock_len(batch)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        with monkeypatch.context() as changed:
            if hook == "setattr":
                changed.setattr(parallel.BatchedCalls, "__setattr__", set_attribute)
            else:
                changed.setattr(parallel.BatchedCalls, "__len__", length)
            _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, False)
            ordinary = list(seen), len(markers)
            seen.clear()
            state = _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, True)
        assert _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, True) == "worker_observed"
    assert all(int(marker.read_text(encoding="ascii")) != os.getpid() for marker in markers)
    assert ordinary == ([(True, True, True)], int(hook == "len"))
    assert (seen, len(markers) - ordinary[1]) == ordinary and state == "incomplete"


def test_provider_serialization_callback_keeps_original_projection(tmp_path, monkeypatch, fresh_projection_workers):
    from joblib import Parallel, parallel, parallel_config, register_parallel_backend
    from joblib._parallel_backends import LokyBackend

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    design, rows = _one_mapped_projection(tmp_path)
    calls = []
    markers = []

    class CacheValue:
        def __reduce__(self):
            marker = tmp_path / f"cache-worker-{len(markers)}"
            markers.append(marker)
            return _record_nested_reconstruction_warning, (os.fspath(marker),)

    def factory(**options):
        backend = LokyBackend(**options)
        native_start = backend.start_call

        def start():
            native_start()
            pool = backend.parallel
            original = pool._reducer_callback

            def callback():
                # The callback is invoked by the feeder from BatchedCalls.__reduce__.
                # Only after qualification does it populate the transmitted cache.
                batch = sys._getframe(1).f_locals["self"]
                assert batch._reducer_callback is callback and batch._pickle_cache is pool._pickle_cache
                original()
                assert backend._workers._temp_folder_manager._current_context_id == pool._id
                calls.append(_original_mapped_job(batch.items, design, rows))
                pool._pickle_cache["warning on load"] = CacheValue()

            pool._reducer_callback = callback

        backend.start_call = start
        return backend

    with monkeypatch.context() as changed:
        changed.setattr(parallel, "BACKENDS", parallel.BACKENDS.copy())
        register_parallel_backend("loky", factory)
        with parallel_config(backend="loky", inner_max_num_threads=1):
            _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, False)
            state = _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        assert _run_one_mapped_projection(Parallel(n_jobs=2), design, rows, True) == "worker_observed"
    assert len(markers) == 2 and all(int(marker.read_text(encoding="ascii")) != os.getpid() for marker in markers)
    assert calls == [(True, True, True), (True, True, True)] and state == "incomplete"


def _restore_backend_property(marker, getter, setter, deleter, doc):
    _record_nested_reconstruction_warning(marker)
    return property(getter, setter, deleter, doc)


@pytest.mark.parametrize("registration_mode", ["active", "unused", "by-value"])
def test_concurrent_backend_reducer_registration_preserves_projection(registration_mode, tmp_path, monkeypatch,
                                                                      fresh_projection_workers):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from joblib import Parallel, parallel_config
    from joblib._parallel_backends import SequentialBackend, ThreadingBackend
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _projection_warning_coverage, _run_projection_jobs

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    disk = np.arange(1024, dtype=np.float64).reshape(512, 2)
    path = tmp_path / "late-registration.npy"
    np.save(path, disk)
    rows = np.asarray(np.load(path, mmap_mode="c", allow_pickle=False))
    rows += 2048
    design = np.eye(2)
    jobs = [(_projection._project_block, (design, block, "scipy", None, 256, 1), {})
            for block in (rows[:256], rows[256:])]
    incoming, submitted, release = Event(), Event(), Event()
    markers = []
    backends = sys.modules[ThreadingBackend.__module__]
    serializer = sys.modules[reduction.get_loky_pickler().__base__.__module__]

    class FeederGate:
        def __reduce__(self):
            # This argument belongs to an independent, ordinary executor
            # request. While here, its single feeder cannot start the next dump.
            incoming.set()
            if not release.wait(60):
                raise RuntimeError("Timed out waiting for reducer registration")
            return int, (17,)

    def reduce_backend(backend):
        assert type(backend) is ThreadingBackend and backend.nesting_level == 1
        marker = tmp_path / f"late-worker-{len(markers)}"
        markers.append(marker)
        return _restore_late_nested_backend, (os.fspath(marker), backend.nesting_level)

    def reduce_property(value):
        arguments = value.fget, value.fset, value.fdel, value.__doc__
        if value is not vars(backends.ParallelBackendBase)["supports_timeout"]:
            return property, arguments
        marker = tmp_path / f"property-worker-{len(markers)}"
        markers.append(marker)
        return _restore_backend_property, (os.fspath(marker), *arguments)

    def register():
        try:
            assert submitted.wait(60)
            if registration_mode == "by-value":
                serializer.register_pickle_by_value(backends)
            else:
                kind = ThreadingBackend if registration_mode == "active" else SequentialBackend
                reduction.register(kind, reduce_backend)
        finally:
            release.set()

    def observed(pool, payload):
        with _projection_warning_coverage(observe_stock=True) as receipt:
            values = _run_projection_jobs(pool, payload)
        return np.vstack(values), receipt.state

    with (parallel_config(backend="loky", inner_max_num_threads=1),
          Parallel(n_jobs=2, batch_size=1, pre_dispatch="all") as pool):
        workers = pool._backend._workers
        # Distinguish the original mapped transport from qualified value transport.
        np.testing.assert_array_equal(np.vstack(pool(jobs)), disk)
        stock, clean = observed(pool, jobs)
        np.testing.assert_array_equal(stock, rows)
        assert clean == "worker_observed"
        gate = workers.submit(int, FeederGate())
        try:
            assert incoming.wait(60)
            before = workers._queue_count

            def submit_pair():
                yield from jobs
                # Joblib fills two one-item batches, submits both, then resumes
                # this generator. The feeder is still reducing the gate request.
                assert pool.n_dispatched_batches == 2 and workers._queue_count == before + 2
                submitted.set()

            with monkeypatch.context() as changed, ThreadPoolExecutor(max_workers=1) as registrar:
                changed.setattr(reduction, "_dispatch_table", reduction._dispatch_table.copy())
                if registration_mode == "by-value":
                    changed.setattr(serializer, "_PICKLE_BY_VALUE_MODULES", serializer._PICKLE_BY_VALUE_MODULES.copy())
                    # This class property only enters the pickle if the real
                    # nested backend class is reconstructed by value.
                    reduction.register(property, reduce_property)
                registration = registrar.submit(register)
                try:
                    got, state = observed(pool, submit_pair())
                finally:
                    submitted.set()
                    release.set()
                registration.result(timeout=60)
            assert gate.result(timeout=60) == 17
        finally:
            release.set()
    workers.shutdown(wait=True)
    # Start a fresh stock pool after restoring the real registration table.
    with (parallel_config(backend="loky", inner_max_num_threads=1),
          Parallel(n_jobs=2, batch_size=1, pre_dispatch="all") as restored):
        assert restored._backend._workers is not workers
        stock, clean = observed(restored, jobs)
    np.testing.assert_array_equal(stock, rows)
    assert clean == "worker_observed"
    active = registration_mode != "unused"
    assert len(markers) == (2 if active else 0)
    assert all(int(marker.read_text(encoding="ascii")) != os.getpid() for marker in markers)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), disk)
    np.testing.assert_array_equal(got, disk if active else rows)
    assert state == ("incomplete" if active else "worker_observed")


def test_executor_base_submit_preserves_changed_projection_batch(tmp_path, monkeypatch, fresh_projection_workers):
    from joblib import Parallel, parallel, parallel_config
    from joblib._parallel_backends import ThreadingBackend
    from joblib.externals.loky.process_executor import ProcessPoolExecutor as LokyExecutor
    from supervised_nmf._projection_coverage import _projection_warning_coverage, _run_projection_jobs

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    design, rows = _one_mapped_projection(tmp_path)
    changed_rows = rows + 73
    job = (_projection._project_block, (design, rows, "scipy", None, 256, 1), {})
    stock_submit = LokyExecutor.submit
    seen = []
    markers = []

    class Payload:
        def __init__(self, backend):
            self.backend = backend

        def __reduce__(self):
            marker = tmp_path / f"submit-worker-{len(markers)}"
            markers.append((self.backend, marker))
            if self.backend:
                return _restore_late_nested_backend, (os.fspath(marker), 1)
            return _record_nested_reconstruction_warning, (os.fspath(marker),)

    with (parallel_config(backend="loky", inner_max_num_threads=1),
          Parallel(n_jobs=2, batch_size=1) as pool):
        assert _run_one_mapped_projection(pool, design, rows, True) == "worker_observed"

        def submit(executor, batch, *args, **kwargs):
            assert executor is pool._backend._workers and type(batch) is parallel.BatchedCalls
            assert type(batch._backend) is ThreadingBackend and batch._pickle_cache is pool._pickle_cache
            seen.append((_original_mapped_job(batch.items, design, rows),
                         batch._reducer_callback is pool._reducer_callback))
            (fn, arguments, options), = batch.items
            batch.items[0] = fn, (arguments[0], changed_rows, *arguments[2:]), options
            batch._backend = Payload(True)
            batch._pickle_cache["base submit"] = Payload(False)
            return stock_submit(executor, batch, *args, **kwargs)

        with monkeypatch.context() as changed:
            changed.setattr(LokyExecutor, "submit", submit)
            ordinary, = pool([job])
            with _projection_warning_coverage(observe_stock=True) as receipt:
                actual, = _run_projection_jobs(pool, [job])
        assert _run_one_mapped_projection(pool, design, rows, True) == "worker_observed"
    np.testing.assert_array_equal(ordinary, changed_rows)
    np.testing.assert_array_equal(actual, ordinary)
    np.testing.assert_array_equal(rows, np.arange(512, dtype=np.float64).reshape(256, 2))
    assert sorted(kind for kind, _ in markers) == [False, False, True, True]
    assert all(int(marker.read_text(encoding="ascii")) != os.getpid() for _, marker in markers)
    assert (receipt.state, seen) == ("incomplete", [((True, True, True), True)] * 2)


def test_completed_mapped_projection_releases_inputs_before_next_submission(tmp_path, fresh_projection_workers):
    import gc
    from contextlib import nullcontext
    from threading import Event
    from weakref import ref
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    values = np.arange(1024, dtype=np.float64).reshape(512, 2)
    path = tmp_path / "released.npy"
    np.save(path, values)

    def submit(observe):
        design = np.eye(2)
        mapping = np.load(path, mmap_mode="r", allow_pickle=False)
        rows = np.asarray(mapping)
        pending = {"design", "mapping", "rows"}
        released = Event()

        def watch(name, array):
            def dropped(_):
                pending.remove(name)
                if not pending:
                    released.set()
            return ref(array, dropped)

        inputs = {name: watch(name, array) for name, array in
                  (("design", design), ("mapping", mapping), ("rows", rows))}
        with (_projection_warning_coverage(observe_stock=True) if observe else nullcontext()) as receipt:
            actual = _projection.project_rows(design, rows, solver="scipy", workers=2,
                                              batch_size=256, native_threads=1, maxiter=None)
        np.testing.assert_array_equal(actual, values)
        if observe:
            assert receipt.state == "worker_observed"
        return released, inputs

    enabled = gc.isenabled()
    gc.disable()
    try:
        for observe in (False, True):
            released, inputs = submit(observe)
            # Allow an outstanding Joblib completion callback to unwind while
            # its feeder remains idle. Another dump could refresh frame locals
            # and conceal a retained reference to the previous task.
            assert released.wait(10), [name for name, handle in inputs.items() if handle() is not None]
            assert all(handle() is None for handle in inputs.values())
        np.save(path, values[:3])
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), values[:3])
    finally:
        if enabled:
            gc.enable()


def test_completed_async_projection_releases_task_and_result(fresh_projection_workers):
    import asyncio
    import gc
    from contextlib import nullcontext
    from weakref import ref
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")

    class Result:
        pass

    async def project(observe):
        rows = np.arange(1024, dtype=np.float64).reshape(512, 2)
        with (_projection_warning_coverage(observe_stock=True) if observe else nullcontext()) as receipt:
            coordinates = _projection.project_rows(np.eye(2), rows, solver="scipy", workers=2,
                                                   batch_size=256, native_threads=1, maxiter=None)
        np.testing.assert_array_equal(coordinates, rows)
        if observe:
            assert receipt.state == "worker_observed"
        return Result()

    async def check():
        loop = asyncio.get_running_loop()
        for observe in (False, True):
            child = asyncio.create_task(project(observe))
            value = await child
            task_ref, result_ref = ref(child), ref(value)
            del child, value
            # Let asyncio release the current wakeup callback. Give a finishing
            # Joblib callback time to unwind while the loop and workers stay live.
            await asyncio.sleep(0)
            deadline = loop.time() + 5
            while (task_ref() is not None or result_ref() is not None) and loop.time() < deadline:
                await asyncio.sleep(.01)
            assert (task_ref() is None, result_ref() is None) == (True, True), observe

    enabled = gc.isenabled()
    gc.disable()
    try:
        asyncio.run(check())
    finally:
        if enabled:
            gc.enable()


def test_frozen_path_reducer_preserves_fitted_spa_transport(tmp_path, monkeypatch, fresh_projection_workers):
    import builtins
    from contextlib import nullcontext
    from joblib import cpu_count
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _projection_warning_coverage

    if cpu_count() < 2 or effective_n_jobs(2) < 2:
        pytest.skip("Two effective CPUs and Loky workers required")

    # Each numerical block has both labels. Swapping axes in the first block
    # flips only the two short-vector predictions, with no nearest-neighbor ties
    # between labels. Labels stay aligned with the original training row order.
    unit = np.eye(2)
    training = np.vstack((np.tile(unit, (128, 1)), np.tile(4 * unit, (128, 1))))
    labels = np.tile([0, 1], 256)
    query = np.vstack((unit, 4 * unit))
    primary, alternate = tmp_path / "primary.dat", tmp_path / "alternate.dat"
    training.tofile(primary)
    training[:, ::-1].tofile(alternate)
    mapping = np.memmap(str(primary), mode="r", dtype=training.dtype, shape=training.shape)
    rows = np.asarray(mapping)
    prepare = _projection._observable_projection_job
    ordinary_import = builtins.__import__
    path_type = type(primary)

    def fit(mode):
        calls, changes = [], []
        mapping.filename = primary if mode in ("native", "registered_at_entry") else str(primary)

        def reduce_path(value):
            calls.append(value)
            # Only the first serializer sees our reducer. Later batches take
            # their own snapshots from the now-restored live registration.
            reduction._dispatch_table.pop(path_type, None)
            return str, (str(alternate),)

        def change_filename(value):
            mapping.filename = value
            del reduction._dispatch_table[path_type]
            changes.append(value)

        def import_during_prepare(name, globals=None, locals=None, fromlist=(), level=0):
            if (not changes and globals is vars(_projection) and fromlist == ("_nnls",)
                    and sys._getframe(1).f_code is prepare.__code__
                    and sys._getframe(1).f_locals.get("in_worker") is False):
                change_filename(primary)
            return ordinary_import(name, globals, locals, fromlist, level)

        def prepare_with_change(block, args, kwargs, *, in_worker):
            if not in_worker and mode == "registered_at_entry" and path_type in reduction._dispatch_table:
                # A previously ineligible job must bypass this hook entirely.
                change_filename(str(primary))
            values = prepare(block, args, kwargs, in_worker=in_worker)
            if not in_worker and mode == "after_prepare" and not changes:
                change_filename(primary)
            return values

        estimator = NMFClassifier(solver="spa", n_components=2, screening="none",
                                  classifier="knn", n_neighbors=1, knn_n_jobs=1,
                                  projection_solver="scipy", projection_workers=2,
                                  projection_batch_size=256, projection_native_threads=1)
        scope = nullcontext() if mode == "native" else _projection_warning_coverage(observe_stock=True)
        with monkeypatch.context() as patch:
            patch.setattr(reduction, "_dispatch_table", reduction._dispatch_table.copy())
            if mode != "clean":
                reduction.register(path_type, reduce_path)
            if mode == "during_prepare":
                patch.setattr(builtins, "__import__", import_during_prepare)
            if mode in ("registered_at_entry", "after_prepare"):
                patch.setattr(_projection, "_observable_projection_job", prepare_with_change)
            with scope as receipt:
                estimator.fit(rows, labels)
        assert changes == ([primary] if mode in ("during_prepare", "after_prepare") else [])
        assert calls == ([] if mode == "clean" else [primary])
        expected_state = "worker_observed" if mode == "clean" else "incomplete"
        assert estimator.training_projection_worker_warning_coverage_ == expected_state
        if receipt is not None:
            assert receipt.state == expected_state
        return estimator

    try:
        clean = fit("clean")
        np.testing.assert_array_equal(clean.predict(query), [0, 1, 0, 1])
        native = fit("native")
        np.testing.assert_array_equal(native.predict(query), [1, 0, 0, 1])
        expected_probabilities = unit[[1, 0, 0, 1]]
        np.testing.assert_array_equal(native.predict_proba(query), expected_probabilities)
        for mode in ("registered_at_entry", "during_prepare", "after_prepare"):
            observed = fit(mode)
            np.testing.assert_array_equal(observed.training_coordinates_, native.training_coordinates_)
            np.testing.assert_array_equal(observed.predict(query), native.predict(query))
            np.testing.assert_array_equal(observed.predict_proba(query), expected_probabilities)
    finally:
        mapping._mmap.close()


@pytest.mark.parametrize("change", ["replace", "remove", "frozen_filename", "transient"])
def test_later_projection_preparation_preserves_earlier_job(change, tmp_path, monkeypatch,
                                                           fresh_projection_workers):
    from joblib import Parallel, cpu_count, parallel_config
    from joblib.externals.loky.backend import reduction
    from supervised_nmf._projection_coverage import _projection_warning_coverage, _run_projection_jobs

    if cpu_count() < 2 or effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    design = np.eye(2)
    rows = [np.full((3, 2), i + 1.0) for i in range(4)]
    alternate = rows[0] + 50
    primary_path = tmp_path / "primary.bin"
    alternate_path = tmp_path / "alternate.bin"
    rows[0].tofile(primary_path)
    alternate.tofile(alternate_path)
    mapping = np.memmap(os.fspath(primary_path), dtype=np.float64, mode="r", shape=rows[0].shape)
    mapped = np.asarray(mapping)
    stock_observer = _projection._observable_projection_job

    def job(values):
        return _projection._project_block, (design, values, "scipy", None, 3, 1), {}

    def run(pool, observe):
        queue = pool._backend._workers._call_queue
        put = queue.put
        target = []
        mutations = []
        reducer_calls = []
        displaced = []

        def redirect(path):
            reducer_calls.append(path)
            return str, (os.fspath(alternate_path),)

        def mutate(items):
            mutations.append(len(items))
            if change == "replace":
                items[0] = job(alternate)
            elif change == "remove":
                del items[0]
            elif change == "transient":
                if displaced:
                    items[1] = displaced.pop()
                else:
                    displaced.append(items[1])
                    items[1] = job(alternate)
            else:
                mapping.filename = primary_path
                if observe:
                    # The feeder already froze this registration. Only the
                    # live registry becomes clean during preparation.
                    del reduction._dispatch_table[type(primary_path)]

        def capture(call, *args, **kwargs):
            items = call.fn.items
            if items[0][1][1] is rows[0]:
                target.append(items)
                if change == "frozen_filename":
                    # Grouping took place with ordinary arrays. A provider
                    # can change an actual submitted item before serialization.
                    items[0] = job(mapped)
                if not observe:
                    mutate(items)
                    if change == "transient":
                        mutate(items)
            return put(call, *args, **kwargs)

        def after_preparation(block, args, kwargs, *, in_worker):
            values = stock_observer(block, args, kwargs, in_worker=in_worker)
            if not in_worker:
                if change == "transient":
                    # The first preparation installs a different second job.
                    # That job restores the very tuple it displaced.
                    if args[1] is rows[0] or args[1] is alternate:
                        mutate(target[0])
                elif args[1] is rows[1]:
                    mutate(target[0])
            return values

        mapping.filename = os.fspath(primary_path)
        with monkeypatch.context() as changed:
            changed.setattr(queue, "put", capture)
            if change == "frozen_filename":
                changed.setattr(reduction, "_dispatch_table", reduction._dispatch_table.copy())
                reduction.register(type(primary_path), redirect)
            jobs = [job(block_rows) for block_rows in rows]
            if observe:
                changed.setattr(_projection, "_observable_projection_job", after_preparation)
                with _projection_warning_coverage(observe_stock=True) as scope:
                    values = _run_projection_jobs(pool, jobs)
                assert scope.state == "incomplete"
            else:
                values = pool(jobs)
        assert mutations == ([2, 2] if change == "transient" else [2])
        assert not displaced
        assert reducer_calls == ([primary_path] if change == "frozen_filename" else [])
        return values

    try:
        with (parallel_config(backend="loky", inner_max_num_threads=1),
              Parallel(n_jobs=2, batch_size=2, pre_dispatch="all") as pool):
            ordinary = run(pool, False)
            observed = run(pool, True)
            with _projection_warning_coverage(observe_stock=True) as recovered:
                clean = _run_projection_jobs(pool, [job(block_rows) for block_rows in rows])
        np.testing.assert_array_equal(clean, rows)
        assert recovered.state == "worker_observed"
        expected = rows
        if change == "remove":
            expected = rows[1:]
        elif change != "transient":
            expected = [alternate, *rows[1:]]
        np.testing.assert_array_equal(ordinary, expected)
        np.testing.assert_array_equal(observed, ordinary)
    finally:
        mapping._mmap.close()


def _scan_worker_module_with_shadowed_dict():
    import builtins
    from types import ModuleType
    from supervised_nmf._projection_coverage import _previous_convergence

    marker = ModuleType("spa_worker_namespace")
    namespace = ModuleType.__dict__["__dict__"].__get__(marker)
    real, decoy = {}, {}
    namespace["__warningregistry__"] = real
    shadow = {"__warningregistry__": decoy}
    namespace["__dict__"] = shadow
    aliases = {f"spa_alias_{index}": marker for index in range(64)}
    key = ("solver", ConvergenceWarning, 9)
    original_getattr = builtins.getattr

    def hooked_getattr(obj, name, *default):
        if obj is marker and name == "__dict__":
            return shadow
        return original_getattr(obj, name, *default)

    # Repeated aliases warm CPython's module-attribute lookup at the actual
    # scan site. Both histories are empty while that lookup specializes.
    with patch.object(warnings, "onceregistry", {}), patch.object(sys, "modules", aliases):
        for _ in range(256):
            assert _previous_convergence(ConvergenceWarning) is False
        # A caller's attribute hook must not replace the underlying warning history.
        real[key] = True
        with patch.object(builtins, "getattr", hooked_getattr):
            real_only = _previous_convergence(ConvergenceWarning)
            del real[key]
            decoy[key] = True
            decoy_only = _previous_convergence(ConvergenceWarning)
    return real_only, decoy_only


def test_worker_scan_uses_real_module_namespace_after_warmup():
    with ProcessPoolExecutor(max_workers=1) as pool:
        outcomes = pool.submit(_scan_worker_module_with_shadowed_dict).result()
    assert outcomes == (True, False)


def test_cached_provider_observes_inherited_instance_override():
    from threadpoolctl import LibController, ThreadpoolController
    from supervised_nmf._projection_providers import observable_native_providers

    controller = ThreadpoolController()
    library = next((lib for lib in controller.lib_controllers
                    if type(lib).__module__ == LibController.__module__
                    and type(lib).info is LibController.info), None)
    if library is None:
        pytest.skip("Requires a loaded stock provider that inherits LibController.info")
    # Keep the same provider instance and isolate it from other loaded libraries.
    controller = controller.select(filepath=library.filepath)
    pid = os.getpid()
    assert observable_native_providers(controller, pid)

    def overridden_info(*args, **kwargs):
        pytest.fail("Provider inspection called the overridden info method")

    with patch.object(library, "info", overridden_info):
        assert not observable_native_providers(controller, pid)
    assert observable_native_providers(controller, pid)
