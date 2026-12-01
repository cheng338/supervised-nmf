"""Check where an ordinary pytest session creates its timing lock."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("configured", [False, True], ids=["default", "explicit"])
def test_session_timing_lock(tmp_path_factory, configured):
    root = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("tl")
    home = work / "home"
    home.mkdir()
    basetemp = work / "p"
    session_marker = basetemp / "timing.lock"
    scheduler_marker = work / "scheduler.lock"
    env = dict(os.environ, HOME=str(home), USERPROFILE=str(home), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    key = "SUPERVISED_NMF_TIMING_LOCK"
    if configured:
        env[key] = str(scheduler_marker)
    else:
        env.pop(key, None)

    # This existing example enters the real reservation before candidate selection.
    node = "tests/test_grouped_example_threads.py::test_final_fit_budget_and_branch_restoration[no-selection-1]"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", str(basetemp), node],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not list(home.glob(".supervised-nmf-timing-*.lock"))
    assert session_marker.is_file() == (not configured)
    assert scheduler_marker.is_file() == configured
