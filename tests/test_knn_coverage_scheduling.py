"""Distinguish a held-out BallTree query from other work on its Joblib backend."""

from concurrent.futures import ThreadPoolExecutor
import os
import warnings

from joblib import parallel_config
from joblib import Parallel as JoblibParallel, delayed as joblib_delayed
from joblib._parallel_backends import LokyBackend
from joblib.externals.loky.backend import context
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.parallel import Parallel, delayed

from supervised_nmf.evaluation import evaluate_classifier


FIELD = "knn_worker_warning_coverage"


class Distance:
    def __init__(self):
        self.calls = 0
        self.on_first = None

    def __call__(self, left, right):
        self.calls += 1
        if self.on_first is not None:
            action, self.on_first = self.on_first, None
            action()
        return np.linalg.norm(left - right)


class Vote:
    def __init__(self):
        self.calls = 0
        self.on_vote = None

    def __call__(self, distances):
        self.calls += 1
        if self.on_vote is not None:
            self.on_vote()
        return np.ones_like(distances)


@pytest.fixture
def tree():
    rng = np.random.default_rng(146)
    rows = rng.normal(size=(48, 3))
    labels = np.arange(len(rows)) % 2
    rows[:, 0] += labels
    distance, vote = Distance(), Vote()
    head = KNeighborsClassifier(algorithm="ball_tree", leaf_size=3, metric=distance,
                                weights=vote, n_neighbors=3, n_jobs=-1).fit(rows[:36], labels[:36])
    return head, rows[36:], labels[36:], distance, vote


def test_negative_width_resolves_as_often_as_two_native_calls(tree, monkeypatch):
    head, query, truth, distance, vote = tree
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    native_cpu_limit = context._cpu_count_user
    resolutions = []

    def observe_cpu_limit(cpu_count):
        resolutions.append(cpu_count)
        return native_cpu_limit(cpu_count)

    # The public Loky resolver retains its real function, code and aliases.
    # Observe one dependency called every time it resolves a negative width.
    monkeypatch.setattr(context, "_cpu_count_user", observe_cpu_limit)
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        distance.calls = 0
        labels = head.predict(query)
        probabilities = head.predict_proba(query)
        expected = (list(resolutions), distance.calls, vote.calls)
        assert expected[0] and expected[1] > 0 and expected[2] == 2

        resolutions.clear()
        distance.calls = vote.calls = 0
        report = evaluate_classifier(head, query, truth)

    assert (resolutions, distance.calls, vote.calls) == expected
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]
    np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
    np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])


def test_inline_metric_can_submit_a_different_call_on_same_backend(tree, monkeypatch):
    head, query, truth, distance, _ = tree
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    unrelated_pids = []
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1) as config:
        backend = config["backend"]

        def submit_other_work():
            other = Parallel(n_jobs=2, backend=backend)
            unrelated_pids.extend(other(delayed(os.getpid)() for _ in range(2)))
            assert other._backend is backend and other.n_dispatched_tasks == 2

        distance.calls = 0
        distance.on_first = submit_other_work
        report = evaluate_classifier(head, query, truth)

    assert len(unrelated_pids) == 2 and os.getpid() not in unrelated_pids
    assert distance.calls > 0
    assert report["status"] == "valid" and FIELD not in report["diagnostics"]


def test_nested_thread_fallback_preserves_native_warnings_and_callback_counts(tree):
    head, query, truth, distance, vote = tree
    head.n_jobs = 2

    def run():
        with parallel_config(backend=LokyBackend(nesting_level=1)), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            distance.calls = 0
            labels = head.predict(query)
            probabilities = head.predict_proba(query)
        expected = (distance.calls, vote.calls)
        records = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
        assert any("nested below threads" in w["message"] for w in records)
        assert expected[0] > 0 and expected[1] == 2

        distance.calls = vote.calls = 0
        with parallel_config(backend=LokyBackend(nesting_level=1)):
            report = evaluate_classifier(head, query, truth)
        assert (distance.calls, vote.calls) == expected
        assert report["warnings"] == records
        assert report["status"] == "valid" and FIELD not in report["diagnostics"]
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], probabilities[:, 1])

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(run).result(timeout=60)


def test_process_neighbors_and_caller_side_query_of_same_tree_can_coexist(tree, tmp_path):
    head, query, truth, distance, vote = tree
    head.n_jobs = 2
    parent = os.getpid()

    def record_process():
        (tmp_path / str(os.getpid())).touch()

    distance.on_first = record_process
    first_count = head._tree.__getstate__()[10]
    vote.on_vote = lambda: head._tree.query(query[:1], k=1)
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(head, query, truth)

    callers = {int(path.name) for path in tmp_path.iterdir()}
    assert parent in callers and callers - {parent}
    assert head._tree.__getstate__()[10] > first_count
    assert vote.calls == 2
    assert report["status"] == "provisional_worker_warning_coverage"
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete"


@pytest.mark.parametrize("query_locally", [False, True])
def test_vote_can_replace_process_scheduler_after_the_distance_ran(tree, tmp_path, query_locally):
    head, query, truth, distance, vote = tree
    head.n_jobs = 2
    parent = os.getpid()
    def mark_distance():
        (tmp_path / str(os.getpid())).touch()

    def other_job():
        if query_locally:
            head._tree.query(query[:1], k=1)
        workers = JoblibParallel(n_jobs=2)(joblib_delayed(os.getpid)() for _ in range(2))
        assert all(pid != parent for pid in workers)

    distance.on_first = mark_distance
    vote.on_vote = other_job
    with parallel_config(backend="loky", n_jobs=2, inner_max_num_threads=1):
        report = evaluate_classifier(head, query, truth)
    distance_processes = {int(marker.name) for marker in tmp_path.iterdir()}
    assert distance_processes - {parent}
    assert (parent in distance_processes) == query_locally
    assert vote.calls == 2
    assert report["status"] == "provisional_worker_warning_coverage"
    assert report["diagnostics"].get(FIELD) == "potentially_incomplete"
