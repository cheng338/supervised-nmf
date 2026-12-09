"""Nested evaluation can outlast a temporary change to asyncio's loop lookup."""

import asyncio
from contextvars import Context, copy_context
from unittest.mock import patch

import numpy as np
import pytest

from supervised_nmf.evaluation import evaluate_classifier
from test_mu_wrapper_lookup import cap, diverted
from test_mu_wrapped_cap_attribution import CLAIM, FIELD, wrapper


@pytest.mark.parametrize("wrapper", ["opaque"], indirect=True)
@pytest.mark.parametrize("inner_fails", [False, True])
def test_hidden_loop_at_entry_cannot_charge_child_to_outer(wrapper, diverted, monkeypatch, inner_fails):
    search, leaf, query, truth = wrapper
    labels = search.predict(query)
    scores = search.predict_proba(query)
    loop_getter = asyncio.events._get_running_loop
    later = []
    inner_reports = []

    def outer(rows):
        parent = copy_context()

        class Inner:
            classes_ = leaf.classes_

            def predict(self, data):
                # The original getter becomes recognizable after nested entry.
                with patch.object(asyncio.events, "_get_running_loop", loop_getter):
                    parent.run(cap, leaf, data)
                if inner_fails:
                    raise ValueError("nested prediction failed")
                return labels.copy()

        with patch.object(asyncio.events, "_get_running_loop", lambda: None):
            inner_reports.append(Context().run(evaluate_classifier, Inner(), rows, truth))
        if later:
            # This legitimate same-task helper returns to the outer method.
            copy_context().run(cap, leaf, rows)
        return labels.copy()

    monkeypatch.setattr(leaf, "predict", outer)

    async def evaluate():
        return evaluate_classifier(search, query, truth)

    for has_later_cap in (False, True):
        if has_later_cap:
            later.append(True)
        report = asyncio.run(evaluate())
        child = inner_reports[-1]
        assert child["status"] == ("failed" if inner_fails else "valid")
        if inner_fails:
            assert child["error"] == "nested prediction failed" and "metrics" not in child
        assert report["warnings"] == [] and CLAIM not in report["diagnostics"]
        assert (FIELD in report["diagnostics"]) == has_later_cap
        assert report["status"] == ("provisional_projection_attribution" if has_later_cap else "valid")
        np.testing.assert_array_equal(report["predictions"]["predicted_labels"], labels)
        np.testing.assert_array_equal(report["predictions"]["positive_class_probability"], scores[:, 1])
    assert len(diverted) == 3
