"""Initial verification of the two native provider prefix lookups used by SPA."""

from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys

from joblib import effective_n_jobs
from joblib.externals.loky import ProcessPoolExecutor
import numpy as np
import pytest
import threadpoolctl

from supervised_nmf import _projection_coverage, evaluation
from tests.test_calibration_observed_spa_blocks import calibration_data, fresh_projection_workers, model


@pytest.fixture(params=["ThreadpoolController", "_CDLLCache"])
def prefix_lookup(request, tmp_path, monkeypatch):
    """Run the installed-source reader on either layout, independent of the local version."""
    from supervised_nmf import _projection_providers as providers

    def install(*, unused=False, condition="library_basename.startswith(prefix)"):
        path = tmp_path / "provider.py"
        source = f'''class {request.param}:
    def _check_prefix(self, library_basename, filename_prefixes):
        """Return the first matching prefix."""
        for prefix in filename_prefixes:
            if {condition}:
                return prefix
        return None
'''
        if unused:
            source += "        unused_marker\n"
        path.write_text(source, encoding="utf-8")
        spec = spec_from_file_location("provider", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        owner = getattr(module, request.param)
        monkeypatch.setattr(providers, "threadpoolctl", module)
        monkeypatch.setattr(providers, "_CONTROLLER", getattr(module, "ThreadpoolController", None))
        monkeypatch.setattr(providers, "_CACHE_CLASS", getattr(module, "_CDLLCache", None))

        def verify():
            return providers._verified_methods([(owner, "_check_prefix", {"startswith"})])

        return owner._check_prefix, verify

    return install


@pytest.mark.parametrize("unused", [False, True], ids=["stock", "unreachable-source-name"])
def test_initial_binding_accepts_only_unused_suffixes(prefix_lookup, unused):
    from supervised_nmf._projection_providers import _intact

    method, verify = prefix_lookup(unused=unused)
    original = method.__code__
    assert _intact(verify())
    extra = original.replace(co_names=original.co_names + ("one", "two"))
    method.__code__ = extra
    captured = verify()
    assert _intact(captured)
    method.__code__ = extra.replace(co_names=extra.co_names + ("three",))
    assert not _intact(captured)
    assert _intact(verify())
    method.__code__ = extra.replace(co_names=("endswith",) + extra.co_names[1:])
    assert not verify()
    # Some compilers discard the unreachable reference altogether.
    if len(original.co_names) > 1:
        method.__code__ = original.replace(co_names=("startswith", "different_marker"))
        assert not verify()


def test_same_names_do_not_qualify_a_changed_branch(prefix_lookup):
    # Invert the branch without introducing another name or constant.
    method, verify = prefix_lookup(unused=True, condition="not library_basename.startswith(prefix)")
    method.__code__ = method.__code__.replace(co_names=method.__code__.co_names + ("unused",))
    assert not verify()


def test_prefix_inspection_must_not_call_application_code(prefix_lookup, monkeypatch):
    from supervised_nmf import _neighbors

    method, verify = prefix_lookup()
    original = method.__code__
    extra = original.replace(co_names=original.co_names + ("unused",))
    touched = []

    class Unexpected(str):
        def __eq__(self, other):
            touched.append("comparison")
            return True

    class Names(tuple):
        def __len__(self):
            touched.append("length")
            return super().__len__()

    for key, value in (("co_filename", Unexpected(extra.co_filename)),
                       ("co_consts", (Unexpected("changed"),) + extra.co_consts[1:]),
                       ("co_names", Names(extra.co_names))):
        changed = extra.replace(**{key: value})
        # A compiler may normalize a subclass to a built-in object.
        if type(getattr(changed, key)) is not type(value):
            continue
        if key == "co_consts" and type(changed.co_consts[0]) is not Unexpected:
            continue
        method.__code__ = changed
        touched.clear()
        assert not verify()
        assert not touched

    def denied(*args, **kwargs):
        raise PermissionError("Inspection denied")

    method.__code__ = extra
    monkeypatch.setattr(_neighbors, "_installed_query_code", denied)
    assert not verify()


def _change_before_first_lookup():
    from supervised_nmf import _projection

    assert _projection._controller is None
    assert "supervised_nmf._projection_providers" not in sys.modules
    owner = getattr(threadpoolctl, "_CDLLCache", threadpoolctl.ThreadpoolController)
    method = owner._check_prefix
    method.__code__ = method.__code__.replace(co_names=method.__code__.co_names + ("unused",))


def _check_hidden_warnings():
    _change_before_first_lookup()
    from tests.test_calibration_cold_providers import _discarded_provider, _suppressed_limiter_warning

    assert _suppressed_limiter_warning() == [False, False]
    if sys.platform in ("linux", "win32"):
        _discarded_provider()


def test_verified_suffix_does_not_qualify_hidden_warnings():
    with ProcessPoolExecutor(max_workers=1) as pool:
        pool.submit(_check_hidden_warnings).result()


def _project_with_unused_name(directory, *args, **kwargs):
    # An actual cold worker must encounter the variant before capturing any bindings.
    witness = directory / str(os.getpid())
    if not witness.exists():
        _change_before_first_lookup()
        witness.touch()
    return _projection_coverage._marked_worker_result(*args, **kwargs)


@pytest.mark.parametrize("neighbors", [[1, 3], [3, 1]])
def test_cold_prefix_verification_preserves_calibration(neighbors, tmp_path, monkeypatch, fresh_projection_workers):
    if effective_n_jobs(2) < 2:
        pytest.skip("Two effective workers required")
    X, y = calibration_data(1024)
    grid = {"n_neighbors": neighbors}
    reference = evaluation.calibration_search(model(1), grid, X, y, cv=2, threads=1, seed=17)
    monkeypatch.setattr(_projection_coverage, "_marked_worker_result", partial(_project_with_unused_name, tmp_path))
    result = evaluation.calibration_search(model(2), grid, X, y, cv=2, threads=1, seed=17)
    assert any(tmp_path.iterdir())
    assert not result.report["is_fallback"]
    assert result.report["selected_parameters"] == reference.report["selected_parameters"] == {"n_neighbors": neighbors[0]}
    for candidate in result.report["candidates"]:
        assert candidate["valid"]
        for fold in candidate["folds"]:
            assert fold["score"] == 1.0
            assert fold["projection_warning_coverage"] == {"training": "worker_observed", "validation": "worker_observed"}
    refit, = result.report["final_fit_attempts"]
    assert refit["status"] == "valid" and refit["projection_warning_coverage"] == {"training": "worker_observed"}
    np.testing.assert_array_equal(result.estimator.predict(X[:32]), reference.estimator.predict(X[:32]))
    np.testing.assert_array_equal(result.estimator.predict_proba(X[:32]), reference.estimator.predict_proba(X[:32]))
