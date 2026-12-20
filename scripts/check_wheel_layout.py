"""Exercise an installed wheel with external numerical packages and a trailing PYTHONPATH entry."""

from contextlib import contextmanager
from copy import copy
from fractions import Fraction
from importlib.metadata import distribution
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def import_origins():
    import numpy
    import scipy
    import supervised_nmf
    from numpy.exceptions import ComplexWarning
    from scipy.special import SpecialFunctionWarning

    modules = (supervised_nmf, numpy, scipy, sys.modules[ComplexWarning.__module__],
               sys.modules[SpecialFunctionWarning.__module__])
    return {module.__name__: str(Path(module.__file__).resolve()) for module in modules}


@contextmanager
def observe_default_dispatch():
    from joblib._parallel_backends import LokyBackend, ThreadingBackend
    from multiprocessing.process import BaseProcess

    submissions = {backend.submit.__code__ for backend in (LokyBackend, ThreadingBackend)}
    events = []
    active = True

    def audit(event, args):
        if active and event in ("subprocess.Popen", "_winapi.CreateProcess", "os.fork", "os.posix_spawn"):
            events.append(event)

    def profile(frame, event, arg):
        if event == "call":
            if frame.f_code in submissions:
                events.append("Joblib task submission")
            elif frame.f_code is BaseProcess.start.__code__:
                events.append("multiprocessing start")
        elif event == "c_call" and getattr(arg, "__module__", None) == "_posixsubprocess" and arg.__name__ == "fork_exec":
            events.append("fork_exec")

    sys.addaudithook(audit)
    previous = sys.getprofile()
    try:
        sys.setprofile(profile)
        yield events
    finally:
        active = False
        sys.setprofile(previous)


def observe_worker_query(directory):
    """Loky initializer. Record imports in the workers that enter an actual tree query."""
    from sklearn.neighbors import KDTree
    from sklearn.utils.parallel import _FuncWrapper

    def profile(frame, event, arg):
        if event != "call" or frame.f_code is not _FuncWrapper.__call__.__code__:
            return
        function = frame.f_locals["self"].function
        if getattr(function, "__name__", None) != "query" or not isinstance(getattr(function, "__self__", None), KDTree):
            return
        sys.setprofile(None)
        (directory / f"{os.getpid()}.json").write_text(json.dumps(import_origins()), encoding="utf-8")
        # Hold the first slice until its peer takes the second. Scheduling speed
        # alone must not decide whether this check actually exercises both workers.
        deadline = time.monotonic() + 60
        while len(list(directory.glob("*.json"))) < 2:
            if time.monotonic() >= deadline:
                raise RuntimeError("The second Loky worker never entered the tree query")
            time.sleep(.02)

    sys.setprofile(profile)


def check_default_predictions(train, labels, query, installed_init, origins):
    import joblib
    import numpy as np
    from supervised_nmf import NMFClassifier

    with joblib.parallel_config(n_jobs=-1):
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            default = NMFClassifier(random_state=42).fit(train, labels)
        assert default.knn_policy_ == "stock"
        assert sum("Implicit stock KNN" in str(w.message) for w in caught) == 1
        model = NMFClassifier(random_state=42, knn_policy="checked").fit(train, labels)
        assert model.knn_policy_ == "checked" and model.knn_backend_ == "portable"
        with observe_default_dispatch() as events:
            actual = model.predict(query)
            probabilities = model.predict_proba(query)
        assert not events, events

    for name in ("supervised_nmf._checked", "supervised_nmf._checked_math"):
        path = Path(sys.modules[name].__file__).resolve()
        assert path.parent == installed_init.parent, (name, path, installed_init)
    assert import_origins() == origins

    # An independent uniform vote on the stored, unscaled coordinates.
    rows = [tuple(map(Fraction, row)) for row in model.training_coordinates_.tolist()]
    expected = []
    for point in model.transform(query).tolist():
        z = tuple(map(Fraction, point))
        distances = [sum((x - y) ** 2 for x, y in zip(row, z, strict=True)) for row in rows]
        nearest = sorted(range(len(rows)), key=distances.__getitem__)[:model.n_neighbors]
        expected.append([np.count_nonzero(labels[nearest] == c) / model.n_neighbors for c in model.classes_])
    np.testing.assert_array_equal(probabilities, expected)
    np.testing.assert_array_equal(actual, model.classes_[np.argmax(expected, axis=1)])
    print("stock default and checked predictions and wheel imports verified", flush=True)


def check_predictions(installed_init, external):
    import joblib
    import numpy as np
    from sklearn.model_selection import train_test_split
    from supervised_nmf import NMFClassifier
    from supervised_nmf.datasets import make_original_simulation

    origins = import_origins()
    assert not sys.flags.isolated and os.environ["PYTHONPATH"] == str(external) + os.pathsep
    assert Path(origins["supervised_nmf"]) == installed_init, origins
    assert all(Path(path).is_relative_to(external) for name, path in origins.items() if name != "supervised_nmf"), origins
    data = make_original_simulation(n_samples=200, n_features=100, signal_ratio=.1)
    train, test, labels, _ = train_test_split(data.data, data.target, test_size=.25,
                                              stratify=data.target, random_state=42)
    query = test[:5]
    check_default_predictions(train, labels, query, installed_init, origins)
    for explicit in (False, True):
        settings = {"knn_n_jobs": 2} if explicit else {}
        with joblib.parallel_config(n_jobs=-1):
            assert joblib.effective_n_jobs(None) == 2, "This check requires two available CPUs"
            model = NMFClassifier(knn_policy="stock", random_state=42, **settings).fit(train, labels)
        assert model.classifier_._fit_method == "kd_tree"
        coordinates = model.transform(query)
        serial_head = copy(model.classifier_).set_params(n_jobs=1)
        for method in ("predict", "predict_proba"):
            expected = getattr(serial_head, method)(coordinates)
            if explicit:
                # Each method gets a fresh observed pool. No parallel reference
                # or witness task starts the workers before the public call.
                directory = Path.cwd() / method
                directory.mkdir()
                with joblib.parallel_config(backend="loky", n_jobs=2, initializer=observe_worker_query,
                                            initargs=(directory,), inner_max_num_threads=1):
                    actual = getattr(model, method)(query)
                receipts = list(directory.glob("*.json"))
                assert len(receipts) == 2 and all(int(p.stem) != os.getpid() for p in receipts), receipts
                for path in receipts:
                    observed = json.loads(path.read_text(encoding="utf-8"))
                    assert observed == origins, (method, path.stem, observed, origins)
            else:
                with joblib.parallel_config(n_jobs=-1), observe_default_dispatch() as events:
                    actual = getattr(model, method)(query)
                assert not events, (method, events)
            np.testing.assert_array_equal(actual, expected)
            print(f"stock {method}: {'two Loky workers, matching imports' if explicit else 'serial default'}", flush=True)


def main():
    installed_init = Path(distribution("supervised-nmf").locate_file("supervised_nmf/__init__.py")).resolve()
    with TemporaryDirectory(prefix="knn-layout-") as folder:
        scratch = Path(folder).resolve()
        external = scratch / "numerics"
        external.mkdir()
        for name in ("numpy", "scipy"):
            package = Path(find_spec(name).origin).resolve().parent
            for source in (package, package.with_suffix(".libs")):
                if source.is_dir():
                    shutil.copytree(source, external / source.name, ignore=shutil.ignore_patterns("__pycache__"))
        script = Path(shutil.copy(__file__, scratch))
        env = dict(os.environ, PYTHONPATH=str(external) + os.pathsep, LOKY_MAX_CPU_COUNT="2")
        env.pop("PYTHONOPTIMIZE", None)
        env.pop("PYTHONWARNINGS", None)
        subprocess.run([sys.executable, "-B", str(script), str(installed_init), str(external)],
                       cwd=scratch, env=env, check=True, timeout=240)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        check_predictions(Path(sys.argv[1]), Path(sys.argv[2]))
