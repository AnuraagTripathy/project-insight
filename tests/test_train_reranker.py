"""Tests for insight.train_reranker (src/insight/train_reranker.py): LoRA training (D and E).

Loss: the pairwise loss is ln 2 at margin 0, falls with the margin, and applies pair weights.
No leakage: training pairs come only from training questions, and fold outputs do not change when
test labels are deleted, corrupted or swapped. Training on a tiny random Qwen3 (no download): one
step changes only adapter weights, LoRA starts as the identity, 20 pairs overfit to pairwise
accuracy 1.0, early stopping, gradient checkpointing. Also mined negatives for E, per-fold
shortlist checks for RQ3, and the D / E / ablation configs. Skips: the real 0.6B test when
Qwen/Qwen3-Reranker-0.6B is not in the local Hugging Face cache, the real-fold tests when the
dataset is not in data/. Run just this file: `uv run pytest tests/test_train_reranker.py -q`.
"""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import model_cached, needs_data

from insight import data, folds, rerank as R, train_reranker as T

MODEL = "Qwen/Qwen3-Reranker-0.6B"
needs_model = pytest.mark.skipif(not model_cached(MODEL), reason=f"{MODEL} not in the local HF cache")


# ---------- loss ----------

def test_loss_is_ln2_at_zero_margin():
    s = torch.tensor([0.3, -2.0, 5.0])
    assert T.pairwise_loss(s, s).item() == pytest.approx(math.log(2), abs=1e-7)


def test_loss_decreases_with_margin_and_matches_formula():
    margins = torch.linspace(-6, 6, 25)
    loss = torch.stack([T.pairwise_loss(m.view(1), torch.zeros(1)) for m in margins])
    assert torch.all(loss[1:] < loss[:-1])
    expected = -torch.log(torch.sigmoid(margins))
    assert torch.allclose(loss, expected, atol=1e-6)
    assert T.pairwise_loss(torch.tensor([200.0]), torch.tensor([0.0])).item() == pytest.approx(0, abs=1e-12)
    assert math.isfinite(T.pairwise_loss(torch.tensor([-200.0]), torch.tensor([0.0])).item())


def test_loss_weights():
    sp, sn = torch.tensor([1.0, -1.0]), torch.zeros(2)
    per = -torch.log(torch.sigmoid(sp - sn))
    assert T.pairwise_loss(sp, sn, torch.tensor([1.0, 0.0])).item() == pytest.approx(per[0].item(), abs=1e-6)
    w = torch.tensor([1.0, 0.3])
    assert T.pairwise_loss(sp, sn, w).item() == pytest.approx(((w * per).sum() / w.sum()).item(), abs=1e-6)


# ---------- pairs and leakage ----------

def _toy_table():
    """Five labeled questions; q2 has no rejected papers, q5 plays the test question."""
    return pd.DataFrame({
        "kind": ["core", "subfield", "core", "subfield", "core"],
        "positives": [["a", "b"], ["a"], ["c"], ["d", "e"], ["f"]],
        "negatives": [["x", "y", "z"], [], ["w"], ["v"], ["u", "t"]],
    }, index=["q1", "q2", "q3", "q4", "q5"])


def test_build_pairs_all_and_capped():
    t = _toy_table()
    p = T.build_pairs(t, ["q1", "q2", "q3"])
    assert len(p) == 2 * 3 + 0 + 1  # q2 has no rejected papers, so no pairs
    assert set(zip(p.query_id, p.pos_id, p.neg_id)) >= {("q1", "a", "x"), ("q1", "b", "z"), ("q3", "c", "w")}
    assert (p.weight == 1.0).all()
    capped = T.build_pairs(t, ["q1"], max_per_query=4, seed=1)
    assert len(capped) == 4 and capped.duplicated().sum() == 0
    assert capped.equals(T.build_pairs(t, ["q1"], max_per_query=4, seed=1))  # seeded


def test_fold_pairs_never_reads_test_labels():
    t = _toy_table()
    sp = folds.Split(fold=0, train=["q1", "q2", "q3"], val=["q4"], test=["q5"])
    pairs, val = T.fold_pairs(t, sp)
    assert set(pairs.query_id) <= {"q1", "q2", "q3"} and set(val.query_id) == {"q4"}
    assert not {"u", "t", "f"} & (set(pairs.pos_id) | set(pairs.neg_id) | set(val.doc_id))
    # Same output with the test rows deleted, or replaced by garbage: test labels are never read.
    pairs2, val2 = T.fold_pairs(t.drop(index="q5"), sp)
    assert pairs.equals(pairs2) and val.equals(val2)
    bad = t.copy()
    bad.at["q5", "positives"] = None
    pairs3, _ = T.fold_pairs(bad, sp)
    assert pairs.equals(pairs3)


def test_fold_pairs_rejects_overlapping_split_and_filters_kinds():
    t = _toy_table()
    with pytest.raises(AssertionError):
        T.fold_pairs(t, folds.Split(fold=0, train=["q1", "q5"], val=[], test=["q5"]))
    sp = folds.Split(fold=0, train=["q1", "q2", "q3", "q4"], val=[], test=["q5"])
    pairs, _ = T.fold_pairs(t, sp, T.TrainConfig(kinds=["core"]))
    assert set(pairs.query_id) == {"q1", "q3"}


@needs_data
def test_real_fold_pairs_stay_inside_train_and_val():
    ds = data.load()
    table, cfg = ds.table, folds.FoldConfig.from_yaml(data.ROOT / "configs" / "folds.yaml")
    for f in range(cfg.n_folds):
        sp = folds.split(ds.queries, f, cfg)
        pairs, val = T.fold_pairs(table, sp)
        assert set(pairs.query_id) <= set(sp.train) and set(val.query_id) <= set(sp.val)
        assert len(pairs) == sum(len(table.at[q, "positives"]) * len(table.at[q, "negatives"]) for q in sp.train)


def test_config_defaults_match_the_plan():
    c = T.TrainConfig()
    assert (c.lora_r, c.lora_alpha, c.lora_dropout, c.epochs) == (16, 32, 0.05, 3)
    assert c.target_modules == ["q_proj", "k_proj", "v_proj", "o_proj"]


# ---------- training loop on a tiny random Qwen3 (fast, no download) ----------

class TinyReranker:
    """Same interface as insight.rerank.Reranker, with a tiny random Qwen3 and a character tokenizer."""

    def __init__(self, seed=0):
        """Build a seeded 2-layer random Qwen3 language model in eval mode."""
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(seed)
        cfg = Qwen3Config(vocab_size=260, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          max_position_embeddings=256, tie_word_embeddings=False)
        self.torch = torch
        self.model = Qwen3ForCausalLM(cfg).eval()
        self.yes_id, self.no_id = 1, 2

    def token_ids(self, query, doc):
        """Token ids for one (question, paper) pair: one id per character."""
        return [3 + (ord(c) % 256) for c in f"{query}|{doc}"]

    def collate(self, ids):
        """Left-pad a list of id lists into input_ids and attention_mask tensors."""
        n = max(map(len, ids))
        inp = torch.tensor([[0] * (n - len(x)) + x for x in ids])
        mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in ids])
        return {"input_ids": inp, "attention_mask": mask}

    def score_inputs(self, inputs):
        """Score s = z_yes - z_no from the last position's logits, keeping gradients."""
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
        return (logits[:, self.yes_id] - logits[:, self.no_id]).float()


def _toy_pairs(n=20):
    """n questions, each with one credited and one rejected paper of random words: pairs, val, texts."""
    rng = np.random.default_rng(0)
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta"]
    question_of = {f"q{i}": f"question {i}" for i in range(n)}
    text_of = {}
    rows = []
    for i in range(n):
        p, m = f"p{i}", f"n{i}"
        text_of[p] = " ".join(rng.choice(words, 3)) + f" {i}"
        text_of[m] = " ".join(rng.choice(words, 3)) + f" {i}!"
        rows.append((f"q{i}", p, m))
    pairs = pd.DataFrame(rows, columns=["query_id", "pos_id", "neg_id"]).assign(weight=1.0)
    val = pd.DataFrame([(q, d, l) for q, p, m in rows for d, l in [(p, 1), (m, 0)]],
                       columns=["query_id", "doc_id", "label"])
    return pairs, val, question_of, text_of


def test_one_step_changes_only_adapter_weights():
    rr = TinyReranker()
    before = {n: p.detach().clone() for n, p in rr.model.named_parameters()}
    pairs, _, qo, to = _toy_pairs(4)
    cfg = T.TrainConfig(epochs=1, batch_pairs=4, grad_accum=1, lr=1e-2, warmup_frac=0.0, lora_dropout=0.0)
    T.train(rr, pairs, None, qo, to, cfg, log=lambda *_: None)
    changed, frozen_changed = [], []
    for n, p in rr.model.named_parameters():
        base = n.replace("base_model.model.", "").replace(".base_layer", "")
        if "lora_" in n:
            changed.append(n)
        elif not torch.equal(p.detach(), before[base]):
            frozen_changed.append(n)
    assert changed and not frozen_changed
    assert all(not p.requires_grad for n, p in rr.model.named_parameters() if "lora_" not in n)
    # lora_B starts at zero; after one step it is non-zero, so the adapters really moved.
    assert any(p.abs().sum() > 0 for n, p in rr.model.named_parameters() if "lora_B" in n)


def test_lora_starts_as_identity():
    rr = TinyReranker()
    pairs, val, qo, to = _toy_pairs(5)
    ids = [rr.token_ids(qo[q], to[d]) for q, d in zip(val.query_id, val.doc_id)]
    base = T.score_ids(rr, ids, 8)
    rr.model = T.add_lora(rr.model, T.TrainConfig())
    rr.model.eval()
    assert np.allclose(T.score_ids(rr, ids, 8), base, atol=1e-6)


def test_overfit_20_pairs_reaches_accuracy_1():
    rr = TinyReranker()
    pairs, val, qo, to = _toy_pairs(20)
    cfg = T.TrainConfig(epochs=40, batch_pairs=10, grad_accum=1, lr=3e-3, warmup_frac=0.0,
                        lora_dropout=0.0, eval_every=10, patience=100)
    out = T.train(rr, pairs, val, qo, to, cfg, log=lambda *_: None)
    assert out["best_val_pairwise_acc"] == 1.0
    # The best adapters are the ones left in the model, in eval mode.
    ids = [rr.token_ids(qo[q], to[d]) for q, d in zip(val.query_id, val.doc_id)]
    assert T.mean_pairwise_accuracy(val, T.score_ids(rr, ids, 16)) == 1.0
    assert out["history"].train_loss.iloc[-1] < out["history"].train_loss.iloc[1]


def test_early_stopping_stops_and_restores_best():
    rr = TinyReranker()
    pairs, val, qo, to = _toy_pairs(6)
    # lr 0: nothing changes, so validation never improves on step 0 and training stops early.
    cfg = T.TrainConfig(epochs=10, batch_pairs=2, grad_accum=1, lr=0.0, eval_every=1, patience=2,
                        lora_dropout=0.0)
    out = T.train(rr, pairs, val, qo, to, cfg, log=lambda *_: None)
    assert out["best_step"] == 0 and out["steps"] == 2 and len(out["history"]) == 3


def test_mean_pairwise_accuracy_averages_questions():
    val = pd.DataFrame({"query_id": ["a", "a", "a", "b", "b", "c"], "doc_id": ["1", "2", "3", "4", "5", "6"],
                        "label": [1, 0, 0, 1, 0, 1]})
    # a: 1 beats 2 but not 3 -> 0.5; b: 4 beats 5 -> 1.0; c has no rejected papers -> skipped.
    assert T.mean_pairwise_accuracy(val, [2, 1, 3, 1, 0, 9]) == pytest.approx(0.75)


# ---------- the real 0.6B reranker (CPU, short texts) ----------

@needs_model
def test_real_reranker_one_lora_step_only_adapters_change():
    rr = R.Reranker(R.RerankConfig(model=MODEL, dtype="float32"), device="cpu")
    qo = {"q": "Can spiking neural networks learn control policies with reinforcement learning?"}
    to = {"p": "Jump-Start Reinforcement Learning", "n": "Deep Reinforcement Learning with Spiking Q-learning"}
    pairs = pd.DataFrame({"query_id": ["q"], "pos_id": ["p"], "neg_id": ["n"], "weight": [1.0]})
    ids = [rr.token_ids(qo["q"], to[d]) for d in ["p", "n"]]
    s0 = T.score_ids(rr, ids, 2)
    before = {n: p.detach().clone() for n, p in rr.model.named_parameters()}
    cfg = T.TrainConfig(epochs=1, batch_pairs=1, grad_accum=1, lr=1e-3, warmup_frac=0.0, lora_dropout=0.0)
    T.train(rr, pairs, None, qo, to, cfg, log=lambda *_: None)
    n_lora = 0
    for n, p in rr.model.named_parameters():
        if "lora_" in n:
            n_lora += 1
            continue
        base = n.replace("base_model.model.", "").replace(".base_layer", "")
        assert torch.equal(p.detach(), before[base]), n
    assert n_lora == 28 * 4 * 2  # 28 layers x 4 attention projections x (A, B)
    s1 = T.score_ids(rr, ids, 2)
    assert (s1[0] - s1[1]) > (s0[0] - s0[1])  # the step widened the margin on its own pair
    trainable = sum(p.numel() for p in rr.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in rr.model.parameters())
    assert trainable / total < 0.01


def test_gradient_checkpointing_gives_the_same_training():
    pairs, val, qo, to = _toy_pairs(6)
    outs = []
    for gc in [False, True]:
        rr = TinyReranker()
        cfg = T.TrainConfig(epochs=2, batch_pairs=3, grad_accum=1, lr=1e-2, warmup_frac=0.0,
                            lora_dropout=0.0, eval_every=1, patience=100, gradient_checkpointing=gc)
        outs.append(T.train(rr, pairs, val, qo, to, cfg, log=lambda *_: None)["history"])
    assert np.allclose(outs[0].train_loss.fillna(0), outs[1].train_loss.fillna(0), atol=1e-5)


# ---------- cross-validation runner (conditions D and E) ----------

def _cv_toy():
    """Six questions in three projects-worth of splits, with a shortlist of 4 papers each."""
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma"]
    docs = [f"d{i}" for i in range(12)]
    text_of = {d: f"{words[i % 6]} {words[(i * 5) % 6]} {i}" for i, d in enumerate(docs)}
    qs = [f"q{i}" for i in range(6)]
    question_of = {q: f"question {q}" for q in qs}
    table = pd.DataFrame({
        "kind": ["core", "subfield"] * 3,
        "question": [question_of[q] for q in qs],
        "positives": [[docs[i]] for i in range(6)],
        "negatives": [[docs[i + 6], docs[(i + 7) % 12]] for i in range(6)],
    }, index=qs)
    sl = pd.DataFrame([(q, r + 1, docs[(i + r * 3) % 12], 0.0) for i, q in enumerate(qs) for r in range(4)],
                      columns=["query_id", "rank", "doc_id", "score"])
    split = folds.Split(fold=2, train=["q0", "q1", "q2"], val=["q3"], test=["q4", "q5"])
    return table, split, question_of, text_of, sl


def test_run_fold_scores_only_test_questions():
    table, split, qo, to, sl = _cv_toy()
    cfg = T.TrainConfig(epochs=1, batch_pairs=2, grad_accum=1, lr=1e-2, lora_dropout=0.0)
    res = T.run_fold(TinyReranker(), table, split, qo, to, cfg, sl, depth=4, top_k=3, log=lambda *_: None)
    run, pairs = res["run"], res["pairs"]
    assert set(run.query_id) == set(pairs.query_id) == {"q4", "q5"}
    assert (run.fold == 2).all() and (pairs.fold == 2).all() and (res["train"]["history"].fold == 2).all()
    assert run.groupby("query_id")["rank"].apply(list).tolist() == [[1, 2, 3], [1, 2, 3]]
    assert set(zip(pairs.query_id, pairs.doc_id, pairs.label)) == {
        ("q4", "d4", 1), ("q4", "d10", 0), ("q4", "d11", 0), ("q5", "d5", 1), ("q5", "d11", 0), ("q5", "d0", 0)}
    assert res["n_train_pairs"] == 3 * 2 and res["n_val_questions"] == 1


def test_run_fold_held_out_scores_do_not_depend_on_test_labels():
    table, split, qo, to, sl = _cv_toy()
    cfg = T.TrainConfig(epochs=2, batch_pairs=2, grad_accum=1, lr=1e-2, lora_dropout=0.0)
    a = T.run_fold(TinyReranker(), table, split, qo, to, cfg, sl, depth=4, log=lambda *_: None)
    flipped = table.copy()
    for q in split.test:  # swap the test questions' credited and rejected papers
        flipped.at[q, "positives"], flipped.at[q, "negatives"] = table.at[q, "negatives"], table.at[q, "positives"]
    b = T.run_fold(TinyReranker(), flipped, split, qo, to, cfg, sl, depth=4, log=lambda *_: None)
    assert a["train"]["history"].equals(b["train"]["history"])
    assert a["run"].equals(b["run"])
    sa = a["pairs"].set_index(["query_id", "doc_id"]).score
    sb = b["pairs"].set_index(["query_id", "doc_id"]).score
    assert np.allclose(sa.sort_index(), sb.sort_index())


def test_run_fold_core_only_trains_on_core_but_tests_everything():
    table, split, qo, to, sl = _cv_toy()
    cfg = T.TrainConfig(epochs=1, batch_pairs=2, grad_accum=1, kinds=["core"], lora_dropout=0.0)
    res = T.run_fold(TinyReranker(), table, split, qo, to, cfg, sl, depth=4, log=lambda *_: None)
    assert res["n_train_pairs"] == 2 * 2  # q0 and q2 are core
    assert set(res["pairs"].query_id) == {"q4", "q5"}  # q5 is subfield and still tested


def test_run_fold_without_shortlist_and_subsampling():
    table, split, qo, to, _ = _cv_toy()
    cfg = T.TrainConfig(epochs=1, batch_pairs=2, grad_accum=1, lora_dropout=0.0)
    res = T.run_fold(TinyReranker(), table, split, qo, to, cfg, None, max_pairs=4, test_limit=1,
                     log=lambda *_: None)
    assert res["run"].empty and set(res["pairs"].query_id) == {"q4"} and res["n_train_pairs"] == 4


def test_splits_from_csv_match_folds_module():
    path = data.ROOT / "results" / "folds.csv"
    splits = T.splits_from_csv(path)
    assert [s.fold for s in splits] == [0, 1, 2, 3, 4]
    all_test = [q for s in splits for q in s.test]
    assert len(all_test) == len(set(all_test)) == 894  # every question held out exactly once
    for s in splits:
        assert not set(s.test) & (set(s.train) | set(s.val)) and not set(s.train) & set(s.val)


@needs_data
def test_splits_from_csv_equal_recomputed_splits():
    ds = data.load()
    cfg = folds.FoldConfig.from_yaml(data.ROOT / "configs" / "folds.yaml")
    for s in T.splits_from_csv(data.ROOT / "results" / "folds.csv"):
        r = folds.split(ds.queries, s.fold, cfg)
        assert (set(s.train), set(s.val), set(s.test)) == (set(r.train), set(r.val), set(r.test))


def test_condition_D_config_matches_C_except_training():
    import yaml

    c = yaml.safe_load((data.ROOT / "configs" / "C.yaml").read_text())
    d = yaml.safe_load((data.ROOT / "configs" / "D.yaml").read_text())
    assert c["rerank"] == d["rerank"]  # same model, instruction, paper text, depth
    assert c["shortlist"] == d["shortlist"] and c["data_config"] == d["data_config"]
    t = T.TrainConfig(**d["train"])
    assert (t.lora_r, t.lora_alpha, t.lora_dropout, t.epochs) == (16, 32, 0.05, 3)
    assert t.kinds == ["core", "subfield"] and t.max_pairs_per_query is None
    assert 1e-4 <= t.lr <= 2e-4


# ---------- condition E: mined negatives ----------

def _mine_toy():
    """Three questions (two share project P) and shortlists for qa and qc to mine negatives from."""
    table = pd.DataFrame({
        "kind": ["core", "subfield", "core"],
        "paper_id": ["P", "P", "Q"],
        "question": ["a", "b", "c"],
        "positives": [["p0"], ["p1"], ["p2"]],
        "negatives": [["n0"], ["n1"], ["n2"]],
    }, index=["qa", "qb", "qc"])
    # qa's shortlist: ranks 1..6; p1 is credited for qb (same project), n0 is rejected for qa itself
    docs = ["x1", "x2", "p1", "n0", "x5", "x6"]
    sl = pd.DataFrame([("qa", r + 1, d, 0.0) for r, d in enumerate(docs)] +
                      [("qc", r + 1, d, 0.0) for r, d in enumerate(["p1", "y2", "y3"])],
                      columns=["query_id", "rank", "doc_id", "score"])
    return table, sl


def test_mined_negatives_rank_range_and_exclusions():
    table, sl = _mine_toy()
    cfg = T.TrainConfig(mine_ranks=[2, 6], mine_per_query=None)
    m = T.mined_negatives(table, sl, ["qa"], cfg)
    assert m.doc_id.tolist() == ["x2", "x5", "x6"]  # x1 is rank 1; p1 is a project positive; n0 is labeled
    assert m["rank"].tolist() == [2, 5, 6]
    m2 = T.mined_negatives(table, sl, ["qa"], replace(cfg, mine_exclude_project_positives=False))
    assert m2.doc_id.tolist() == ["x2", "p1", "x5", "x6"]  # p1 is unlabeled for qa itself
    # qc is in another project, so p1 (credited for qb) may be mined for it
    assert T.mined_negatives(table, sl, ["qc"], replace(cfg, mine_ranks=[1, 3])).doc_id.tolist() == ["p1", "y2", "y3"]


def test_mined_negatives_sampling_is_seeded_and_capped():
    table, sl = _mine_toy()
    cfg = T.TrainConfig(mine_ranks=[1, 6], mine_per_query=2, seed=3)
    a = T.mined_negatives(table, sl, ["qa"], cfg)
    assert len(a) == 2 and a.equals(T.mined_negatives(table, sl, ["qa"], cfg))
    assert set(a.doc_id) <= {"x1", "x2", "x5", "x6"}


def test_mined_pairs_weight_and_source():
    table, sl = _mine_toy()
    m = T.mined_negatives(table, sl, ["qa"], T.TrainConfig(mine_ranks=[2, 6], mine_per_query=None))
    p = T.mined_pairs(table, m, 0.3)
    assert set(zip(p.pos_id, p.neg_id)) == {("p0", "x2"), ("p0", "x5"), ("p0", "x6")}
    assert (p.weight == 0.3).all() and (p.source == "mined").all()


def test_fold_pairs_with_mining_reads_only_training_shortlist():
    table, split, qo, to, sl = _cv_toy()
    cfg = T.TrainConfig(mine_ranks=[1, 4], mine_per_query=None)
    pairs, val = T.fold_pairs(table, split, cfg, sl)
    author = pairs[pairs.source == "author"]
    mined = pairs[pairs.source == "mined"]
    assert len(author) == 3 * 2 and (author.weight == 1.0).all()
    assert set(mined.query_id) <= set(split.train) and (mined.weight == 0.3).all()
    for q, g in mined.groupby("query_id"):  # never a paper labeled for that question
        assert not set(g.neg_id) & (set(table.at[q, "positives"]) | set(table.at[q, "negatives"]))
    # dropping the shortlist rows of validation and test questions changes nothing
    pairs2, val2 = T.fold_pairs(table, split, cfg, sl[sl.query_id.isin(split.train)])
    assert pairs.equals(pairs2) and val.equals(val2)
    # validation stays on author labels only
    assert set(val.query_id) == set(split.val) and len(val) == 1 + 2
    with pytest.raises(ValueError):
        T.fold_pairs(table, split, cfg, None)
    # a per-fold shortlist (trained retriever) would leak test labels through training questions' rows
    with pytest.raises(ValueError, match="per-fold"):
        T.fold_pairs(table, split, cfg, sl.assign(fold=0))


def test_step_weight_totals_make_relative_weights_independent_of_batching():
    weights = np.array([1.0, 0.3, 0.3, 0.3, 1.0, 0.3], dtype=np.float32)
    micro = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    tot = T.step_weight_totals(micro, weights, grad_accum=2)
    assert tot == pytest.approx([1.9, 1.9, 1.3])  # steps: micro-batches {0, 1} and {2}
    # Each pair's effective weight w_i / step total: inside a step, mined / author is exactly 0.3,
    # also for micro-batch 1, which holds mined pairs only (the old per-micro-batch normalization
    # gave those pairs the full weight of an author pair).
    eff = {i: weights[i] / tot[m] for m, idx in enumerate(micro) for i in idx}
    assert eff[2] / eff[0] == pytest.approx(0.3) and eff[5] / eff[4] == pytest.approx(0.3)
    # Uniform weights reduce to dividing by the number of pairs in the step.
    ones = np.ones(5, dtype=np.float32)
    assert T.step_weight_totals([np.array([0, 1]), np.array([2, 3]), np.array([4])], ones, 2) == [4.0, 4.0, 1.0]


def test_run_fold_with_mining_trains_and_reports_mined_count():
    table, split, qo, to, sl = _cv_toy()
    cfg = T.TrainConfig(epochs=1, batch_pairs=2, grad_accum=1, lora_dropout=0.0, mine_ranks=[1, 4],
                        mine_per_query=1)
    res = T.run_fold(TinyReranker(), table, split, qo, to, cfg, sl, depth=4, log=lambda *_: None)
    assert res["n_train_pairs"] == 6 + res["n_mined_pairs"] and 0 < res["n_mined_pairs"] <= 3
    assert set(res["pairs"].query_id) == {"q4", "q5"}


def test_condition_E_and_ablation_configs_change_one_thing_from_D():
    import yaml

    d = yaml.safe_load((data.ROOT / "configs" / "D.yaml").read_text())
    e = yaml.safe_load((data.ROOT / "configs" / "E.yaml").read_text())
    dc = yaml.safe_load((data.ROOT / "configs" / "D_core.yaml").read_text())
    shared = ["rerank", "shortlist", "folds", "data_config"]
    assert all(e[k] == d[k] == dc[k] for k in shared)
    te, td, tc = T.TrainConfig(**e["train"]), T.TrainConfig(**d["train"]), T.TrainConfig(**dc["train"])
    assert td.mine_ranks is None and tc.mine_ranks is None
    assert replace(te, mine_ranks=None, mine_weight=td.mine_weight, mine_per_query=td.mine_per_query,
                   mine_exclude_project_positives=td.mine_exclude_project_positives) == td
    assert te.mine_ranks == [30, 100] and te.mine_weight == 0.3
    assert replace(tc, kinds=td.kinds) == td and tc.kinds == ["core"]
    assert len({d["tag"], e["tag"], dc["tag"]}) == 3 and len({d["work_dir"], e["work_dir"], dc["work_dir"]}) == 3


# ---------- RQ3 full pipeline: trained adapters on a per-fold shortlist ----------

def test_check_shortlist_fold_accepts_matching_and_unfolded_shortlists():
    sl = pd.DataFrame({"query_id": ["a", "a", "b"], "rank": [1, 2, 1], "doc_id": ["x", "y", "z"],
                       "score": [0.0] * 3, "fold": [2, 2, 2]})
    T.check_shortlist_fold(sl, 2, ["a", "b"])
    T.check_shortlist_fold(sl.drop(columns="fold"), 0, ["a", "b"])  # B's shortlist: no fold column


def test_check_shortlist_fold_rejects_other_folds_and_missing_questions():
    sl = pd.DataFrame({"query_id": ["a", "b"], "rank": [1, 1], "doc_id": ["x", "z"],
                       "score": [0.0, 0.0], "fold": [2, 3]})
    with pytest.raises(ValueError, match="from fold"):
        T.check_shortlist_fold(sl, 2, ["a", "b"])
    with pytest.raises(ValueError, match="no shortlist rows"):
        T.check_shortlist_fold(sl, 2, ["a", "c"])


def test_rq3_shortlist_folds_match_the_committed_splits():
    path = data.ROOT / "results" / "shortlist_rq3.parquet"
    if not path.exists():
        pytest.skip("results/shortlist_rq3.parquet not committed")
    sl = pd.read_parquet(path)
    for s in T.splits_from_csv(data.ROOT / "results" / "folds.csv"):
        T.check_shortlist_fold(sl, s.fold, s.test)


def test_E_rq3_config_is_E_with_the_rq3_shortlist_and_E_adapters():
    import yaml

    e = yaml.safe_load((data.ROOT / "configs" / "E.yaml").read_text())
    p = yaml.safe_load((data.ROOT / "configs" / "E_rq3.yaml").read_text())
    changed = {"shortlist", "adapters_from", "tag", "work_dir"}
    assert {k: v for k, v in p.items() if k not in changed} == {k: v for k, v in e.items() if k not in changed}
    assert p["shortlist"] == "results/shortlist_rq3.parquet" and p["adapters_from"] == e["work_dir"]
    assert p["tag"] != e["tag"] and p["work_dir"] != e["work_dir"]
