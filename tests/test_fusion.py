"""Tests for insight.fusion (src/insight/fusion.py): z-score fusion of retriever and reranker scores.

Toy checks on one question with 4 papers: fusion weight 0 and 1 give the two input orders, ties
keep the shortlist order, z-scores are taken per question (scale and shift do not matter), and
mismatched rows raise. Nested weight choice never uses the held-out fold's own scores, and a small
nested_fuse run returns one weight and one ranked list per fold. Nothing is skipped: no data or
model needed. Run just this file: `uv run pytest tests/test_fusion.py -q`.
"""

import numpy as np
import pandas as pd
import pytest

from insight import fusion as F


def _toy():
    """Retriever and reranker scores for one question whose two orders are exact mirror images."""
    # One question, 4 papers. The retriever orders a > b > c > d, the reranker d > c > b > a.
    first = pd.DataFrame({"query_id": "q", "doc_id": list("abcd"), "score": [0.9, 0.8, 0.7, 0.6],
                          "rank": [1, 2, 3, 4]})
    second = pd.DataFrame({"query_id": "q", "doc_id": list("abcd"), "score": [1.0, 2.0, 3.0, 4.0]})
    return first, second


def test_weight_zero_and_one_give_the_two_input_orders():
    first, second = _toy()
    assert F.zscore_fuse(first, second, 0.0).doc_id.tolist() == list("abcd")
    assert F.zscore_fuse(first, second, 1.0).doc_id.tolist() == list("dcba")
    # Mirror-image scores cancel at w = 0.5: every fused score is 0, so ties keep the shortlist order.
    half = F.zscore_fuse(first, second, 0.5)
    assert np.allclose(half.score, 0) and half.doc_id.tolist() == list("abcd")


def test_z_scores_are_per_question():
    first, second = _toy()
    f2 = pd.concat([first, first.assign(query_id="r", score=first.score * 100)])
    s2 = pd.concat([second, second.assign(query_id="r", score=second.score + 50)])
    out = F.zscore_fuse(f2, s2, 0.3)
    q, r = out[out.query_id == "q"], out[out.query_id == "r"]
    assert np.allclose(q.score.to_numpy(), r.score.to_numpy())  # scale and shift do not matter


def test_rows_must_match():
    first, second = _toy()
    with pytest.raises(ValueError):
        F.zscore_fuse(first, second.iloc[:3], 0.5)


def test_pick_weights_never_uses_the_held_out_fold():
    # Fold 0's questions prefer w = 1, folds 1 and 2 prefer w = 0.
    per_w = pd.DataFrame({0.0: [0, 1, 1], 1.0: [1, 0, 0]}, index=["q0", "q1", "q2"], dtype=float)
    fold_of = pd.Series({"q0": 0, "q1": 1, "q2": 2})
    w = F.pick_weights(per_w, fold_of)
    assert w[0] == 0.0  # chosen on q1 and q2 only
    assert w[1] == w[2] == 0.0  # tie (mean 0.5 each): the smaller weight
    # Changing fold 0's own values cannot change fold 0's weight.
    per_w.loc["q0"] = [100.0, -100.0]
    assert F.pick_weights(per_w, fold_of)[0] == 0.0


def test_nested_fuse_end_to_end():
    first, second = _toy()
    f2 = pd.concat([first, first.assign(query_id="r")])
    s2 = pd.concat([second, second.assign(query_id="r")])
    table = pd.DataFrame({"kind": ["core", "core"], "positives": [["d"], ["a"]]}, index=["q", "r"])
    fold_of = pd.Series({"q": 0, "r": 1})
    run, weights, per = F.nested_fuse(f2, s2, table, fold_of, grid=(0.0, 1.0), metric="recall@5")
    assert set(weights) == {0, 1} and set(run.fold) == {0, 1}
    assert len(run) == 8 and sorted(per) == [0.0, 1.0]
