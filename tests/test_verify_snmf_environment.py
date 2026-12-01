from contextlib import nullcontext
import importlib.metadata
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from supervised_nmf import NMFClassifier, __version__


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_snmf_environment.py"


@pytest.mark.parametrize(
    "estimator_passed,pip_exit,pip_stdout,pip_stderr",
    [
        pytest.param(True, 0, "No broken requirements found.\n", "", id="healthy"),
        pytest.param(True, 1, "A requires B, which is missing.\n", "", id="pip-conflict"),
        pytest.param(True, 7, "", " cannot read café.dist-info\n", id="pip-stderr"),
        pytest.param(False, 0, "No broken requirements found.\n", "", id="estimator-failure"),
        pytest.param(False, 1, "A requires B, which is missing.\n", "", id="both-fail"),
    ],
)
def test_verifier_creates_nested_receipt_and_preserves_it(
    tmp_path, monkeypatch, capsys, estimator_passed, pip_exit, pip_stdout, pip_stderr
):
    output = tmp_path / "new" / "nested" / "receipt.json"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--output", str(output)])
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    installed_version = importlib.metadata.version
    real_run = subprocess.run

    def version(name):
        # A source checkout need not have wheel metadata.
        return __version__ if name == "supervised-nmf" else installed_version(name)

    def run(args, *positional, **kwargs):
        if args == [sys.executable, "-m", "pip", "check"]:
            # Use real pipes so the stderr-only case also exercises non-ASCII diagnostics.
            emit = ("import sys\n"
                    "sys.stdout.write(sys.argv[1])\n"
                    "sys.stderr.write(sys.argv[2])\n"
                    "sys.exit(int(sys.argv[3]))")
            args = [sys.executable, "-c", emit, pip_stdout, pip_stderr, str(pip_exit)]
        return real_run(args, *positional, **kwargs)

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(subprocess, "run", run)
    if not estimator_passed:
        def fail_fit(self, X, y):
            raise ValueError("injected fit failure")

        monkeypatch.setattr(NMFClassifier, "fit", fail_fit)

    passed = estimator_passed and pip_exit == 0
    with (nullcontext() if passed else pytest.raises(SystemExit)) as exit_info:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    if not passed:
        assert exit_info.value.code == 1

    original = output.read_bytes()
    receipt = json.loads(original)
    summary = json.loads(capsys.readouterr().out)
    for report in (receipt, summary):
        assert report["passed"] is passed
        assert report["estimator_checks_passed"] is estimator_passed
        assert report["pip_check_passed"] is (pip_exit == 0)
        assert report["pip_check"] == pip_stdout.strip()
        assert report["pip_check_stderr"] == pip_stderr.strip()
        assert type(report["pip_check_exit"]) is int
        assert report["pip_check_exit"] == pip_exit

    checks = receipt["checks"]
    assert len(checks) == 6
    assert {(row["solver"], row["classifier"]) for row in checks} == {
        (solver, head) for solver in ("spa", "cd", "mu") for head in ("knn", "logistic")
    }
    if estimator_passed:
        assert all(row["passed"] and row["serialization_exact"] for row in checks), checks
        assert summary["failed_checks"] == []
    else:
        for row in checks:
            assert row["passed"] is False
            assert row["error"] == "ValueError: injected fit failure"
        assert summary["failed_checks"] == checks
    assert summary["checks"] == len(checks)
    assert summary["output"] == str(output)
    assert list(output.parent.iterdir()) == [output]

    with pytest.raises(FileExistsError):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert output.read_bytes() == original
