"""Training the reranker on author labels (conditions D and E).

The reranker scores a (question, paper) pair as s(q, d) = z_yes - z_no (see insight.rerank).
Training pushes a credited paper p+ above a rejected paper p- of the *same* question q with the
pairwise logistic (RankNet) loss

    L = -log sigmoid(s(q, p+) - s(q, p-)) = softplus(-(s(q, p+) - s(q, p-))).

At margin 0 the loss is ln 2; it falls towards 0 as the margin grows and rises as it turns
negative. A per-pair weight w scales each term (the weighted mean is sum(w L) / sum(w), taken over
all pairs of an optimizer step, see step_weight_totals), so condition E can give its mined, noisy
negatives a lower weight.

Only LoRA adapters are trained: each targeted weight matrix W0 (d x k) is frozen and a low-rank
correction B A (B is d x r, A is r x k, r << d) is learned, W = W0 + (alpha / r) B A. B starts at
zero, so before the first step the model scores exactly like the frozen one (condition C).

Early stopping: after each evaluation the mean per-question pairwise accuracy on the inner
validation questions is computed (insight.metrics.pairwise_accuracy, ties count 0.5); the
adapter weights from the best evaluation are kept, and training stops after `patience`
evaluations without improvement.

Condition E adds mined negatives: papers at ranks `mine_ranks` (default 30 to 100) of a training
question's first-stage shortlist that the authors never labeled for that question. They are
treated as "no" and paired with each credited paper of the question at weight `mine_weight`
(default 0.3), since some of them are really inspirations (positive-unlabeled data). The shortlist
is built without labels, so reading it for training questions leaks nothing.

Leakage: `fold_pairs` reads only the train and validation questions of a split, never the test
fold's labels; a test checks its output does not change when the test rows are removed.

Usage (scripts/train_rerankers.py runs this for each of the five folds):

    cfg = TrainConfig.from_yaml("configs/D.yaml")
    out = run_fold(rerank.Reranker(rerank_cfg), table, split, question_of, text_of, cfg, shortlist)
    out["run"], out["pairs"]   # the fold's held-out reranked shortlist and labeled-pair scores
"""

import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from insight import metrics


@dataclass
class TrainConfig:
    """Reranker training settings, filled from the `train` section of configs/D.yaml, D_core.yaml,
    E.yaml and E_rq3.yaml (scripts/train_rerankers.py; decision log, Nov 11).

    Fields:
    - lora_r, lora_alpha, lora_dropout: LoRA rank r, scale alpha (the update is (alpha / r) B A)
      and dropout on the adapter input.
    - target_modules: names of the weight matrices that get adapters (the attention projections).
    - lr, weight_decay: AdamW learning rate and weight decay.
    - warmup_frac: share of all optimizer steps spent in linear warmup; then linear decay to 0.
    - epochs: maximum passes over the training pairs.
    - batch_pairs: (credited, rejected) pairs per micro-batch (one forward pass scores 2 x this
      many prompts).
    - grad_accum: micro-batches per optimizer step, so a step sees batch_pairs x grad_accum pairs.
    - max_grad_norm: gradient clipping threshold (L2 norm over the adapter weights).
    - gradient_checkpointing: recompute activations in the backward pass to save memory.
    - eval_every: optimizer steps between validation checks; None means once per epoch.
    - patience: validation checks without improvement before training stops.
    - eval_batch_size: prompts per forward pass when scoring validation and test pairs.
    - max_pairs_per_query: cap on a question's (credited, rejected) pairs, a seeded subset;
      None keeps every pair.
    - kinds: question kinds used for training and validation, ["core", "subfield"] or ["core"]
      (the ablation). Test questions of both kinds are always scored.
    - seed: seed of every random step (adapter initialization, shuffling, pair subsets, mining).
    - mine_ranks: [first, last] shortlist ranks (1-based, inclusive) to mine "no" papers from;
      None turns mining off (condition D).
    - mine_weight: loss weight of a mined pair; author pairs weigh 1.
    - mine_per_query: mined papers kept per question (a seeded sample); None keeps all in range.
    - mine_exclude_project_positives: never mine a paper credited for any question of the project.
    """

    # LoRA, the roadmap's starting values: r 16, alpha 32, dropout 0.05 on the attention projections
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    # Optimization
    lr: float = 1e-4
    weight_decay: float = 0.0
    warmup_frac: float = 0.05
    epochs: int = 3
    batch_pairs: int = 8  # (credited, rejected) pairs per optimizer micro-batch
    grad_accum: int = 4  # micro-batches per optimizer step
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = False
    # Early stopping on validation pairwise accuracy
    eval_every: int | None = None  # optimizer steps between evaluations; None = once per epoch
    patience: int = 2  # evaluations without improvement before stopping
    eval_batch_size: int = 32
    # Data
    max_pairs_per_query: int | None = None  # None = every credited x rejected pair
    kinds: list[str] = field(default_factory=lambda: ["core", "subfield"])  # ablation: ["core"]
    seed: int = 0
    # Mined negatives (condition E). mine_ranks None = no mining (condition D).
    mine_ranks: list[int] | None = None  # [first, last] shortlist rank, inclusive, 1-based
    mine_weight: float = 0.3  # loss weight of a mined pair (author pairs weigh 1)
    mine_per_query: int | None = 10  # seeded sample of mined papers per question; None = all in range
    mine_exclude_project_positives: bool = True  # never mine a paper credited for any question of the project

    @classmethod
    def from_yaml(cls, path):
        """Read the `train` section of a condition config; a missing section gives the defaults."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**raw.get("train", {}))


def pairwise_loss(s_pos, s_neg, weight=None):
    """Weighted mean of -log sigmoid(s_pos - s_neg) over pairs (torch tensors)."""
    import torch.nn.functional as F

    per_pair = F.softplus(-(s_pos - s_neg))  # equals -log sigmoid(margin), numerically stable
    if weight is None:
        return per_pair.mean()
    weight = weight.to(per_pair)
    return (weight * per_pair).sum() / weight.sum()


def step_weight_totals(micro: list, weights: np.ndarray, grad_accum: int) -> list[float]:
    """For each micro-batch, the total pair weight of the optimizer step it belongs to (a step is
    `grad_accum` consecutive micro-batches; the last one may be shorter).

    Dividing each micro-batch's weighted loss sum by this total makes every step the weighted
    mean over all its pairs, so a pair's weight relative to another's is exactly the ratio of
    their weights however the pairs fall into micro-batches. Before Nov 28 each micro-batch was
    normalized by its own weight sum, which cancels the weight in a micro-batch of mined pairs
    only (decision log, Nov 28).
    """
    out = []
    for start in range(0, len(micro), grad_accum):
        group = micro[start:start + grad_accum]
        total = float(sum(weights[idx].sum() for idx in group))
        out += [total] * len(group)
    return out


def build_pairs(table: pd.DataFrame, query_ids, max_per_query: int | None = None,
                seed: int = 0) -> pd.DataFrame:
    """Every (question, credited, rejected) triple for the given questions.

    table: indexed by query id with list columns `positives` and `negatives`.
    Returns columns query_id, pos_id, neg_id, weight (1.0). A question with no rejected papers
    gives no pairs. With max_per_query, a seeded random subset of each question's pairs is kept.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for qid in query_ids:
        r = table.loc[qid]
        qp = [(qid, p, n) for p in r.positives for n in r.negatives]
        if max_per_query is not None and len(qp) > max_per_query:
            keep = np.sort(rng.choice(len(qp), size=max_per_query, replace=False))
            qp = [qp[i] for i in keep]
        rows += qp
    df = pd.DataFrame(rows, columns=["query_id", "pos_id", "neg_id"])
    df["weight"] = 1.0
    df["source"] = "author"
    return df


def mined_negatives(table: pd.DataFrame, shortlist: pd.DataFrame, query_ids, cfg: TrainConfig) -> pd.DataFrame:
    """Unlabeled shortlist papers at ranks cfg.mine_ranks of each given question, as "no" papers.

    A paper is skipped if it is credited or rejected for that question, or (with
    cfg.mine_exclude_project_positives) credited for any question of the same project in
    `table` (column paper_id; projects share credited papers across their questions).
    With cfg.mine_per_query, a seeded random subset of each question's candidates is kept.
    Returns columns query_id, doc_id, rank.
    """
    lo, hi = cfg.mine_ranks
    rng = np.random.default_rng(cfg.seed)
    qset = list(dict.fromkeys(query_ids))
    sl = shortlist[shortlist.query_id.isin(set(qset)) & shortlist["rank"].between(lo, hi)]
    by_q = {q: g.sort_values("rank") for q, g in sl.groupby("query_id", sort=False)}
    project_pos = {}
    if cfg.mine_exclude_project_positives and "paper_id" in table:
        for pid, g in table.groupby("paper_id"):
            project_pos[pid] = {d for ps in g.positives for d in ps}
    rows = []
    for q in qset:
        if q not in by_q:
            continue
        r = table.loc[q]
        skip = set(r.positives) | set(r.negatives)
        if cfg.mine_exclude_project_positives:
            skip |= project_pos.get(r.paper_id, set()) if "paper_id" in table else set()
        g = by_q[q]
        cand = [(d, int(k)) for d, k in zip(g.doc_id, g["rank"]) if d not in skip]
        if cfg.mine_per_query is not None and len(cand) > cfg.mine_per_query:
            keep = np.sort(rng.choice(len(cand), size=cfg.mine_per_query, replace=False))
            cand = [cand[i] for i in keep]
        rows += [(q, d, k) for d, k in cand]
    return pd.DataFrame(rows, columns=["query_id", "doc_id", "rank"])


def mined_pairs(table: pd.DataFrame, mined: pd.DataFrame, weight: float) -> pd.DataFrame:
    """Each credited paper of a question paired with each of its mined negatives, at `weight`."""
    rows = [(q, p, n) for q, g in mined.groupby("query_id", sort=False)
            for p in table.at[q, "positives"] for n in g.doc_id]
    df = pd.DataFrame(rows, columns=["query_id", "pos_id", "neg_id"])
    df["weight"] = float(weight)
    df["source"] = "mined"
    return df


def fold_pairs(table: pd.DataFrame, split, cfg: TrainConfig = TrainConfig(),
               shortlist: pd.DataFrame | None = None):
    """Training pairs and validation labels for one fold, read from train and val questions only.

    split: an insight.folds.Split. Questions are restricted to cfg.kinds (the core-only
    ablation drops subfield questions from training and validation alike).
    shortlist: needed only when cfg.mine_ranks is set (condition E); only the training
    questions' rows are read. Validation stays on author labels in every condition, so D and E
    early-stop on the same criterion.
    Returns (train_pairs, val_labels): train_pairs has columns query_id, pos_id, neg_id, weight,
    source ("author" or "mined"); val_labels has columns query_id, doc_id, label.
    """
    test = set(split.test)
    assert not test & set(split.train) and not test & set(split.val), "test question in train or val"
    sub = table.loc[list(split.train) + list(split.val)]  # the only rows this function reads
    kinds = set(cfg.kinds)
    train_q = [q for q in split.train if sub.at[q, "kind"] in kinds]
    val_q = [q for q in split.val if sub.at[q, "kind"] in kinds]
    pairs = build_pairs(sub, train_q, cfg.max_pairs_per_query, cfg.seed)
    if cfg.mine_ranks is not None:
        if shortlist is None:
            raise ValueError("mine_ranks is set (condition E) but no shortlist was given to mine from")
        if "fold" in shortlist:
            # A per-fold shortlist (a trained retriever's): a training question's rows come from the
            # retriever of the fold that held it out, which trained on this fold's test labels.
            raise ValueError("cannot mine negatives from a per-fold shortlist (it would leak this "
                             "fold's test labels); mine from a frozen retriever's shortlist")
        # Project positives are looked up among training rows only (a project is never split).
        mined = mined_negatives(table.loc[list(split.train)], shortlist, train_q, cfg)
        pairs = pd.concat([pairs, mined_pairs(sub, mined, cfg.mine_weight)], ignore_index=True)
    rows = []
    for q in val_q:
        r = sub.loc[q]
        rows += [(q, d, 1) for d in r.positives] + [(q, d, 0) for d in r.negatives]
    val = pd.DataFrame(rows, columns=["query_id", "doc_id", "label"])
    return pairs, val


def add_lora(model, cfg: TrainConfig):
    """Wrap a causal LM with LoRA adapters; every other weight is frozen."""
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.target_modules), bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, lcfg)


def adapter_state(model) -> dict:
    """A CPU copy of the trainable (adapter) weights."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_adapter_state(model, state: dict):
    """Copy weights saved by adapter_state back into the model in place, on each parameter's own
    device and dtype (used to restore the best checkpoint after early stopping)."""
    params = dict(model.named_parameters())
    for n, v in state.items():
        params[n].data.copy_(v.to(params[n].device, params[n].dtype))


def mean_pairwise_accuracy(val: pd.DataFrame, scores) -> float:
    """Mean over questions of pairwise accuracy (questions without pairs are skipped)."""
    v = val.assign(score=np.asarray(scores, dtype=float))
    accs = []
    for _, g in v.groupby("query_id", sort=False):
        a = metrics.pairwise_accuracy(dict(zip(g.doc_id, g.score)), g.doc_id[g.label == 1],
                                      g.doc_id[g.label == 0])
        if not math.isnan(a):
            accs.append(a)
    return float(np.mean(accs)) if accs else math.nan


def score_ids(reranker, ids: list[list[int]], batch_size: int) -> np.ndarray:
    """Scores for pre-tokenized prompts, no gradients, longest first for less padding."""
    torch = reranker.torch
    order = np.argsort([len(x) for x in ids], kind="stable")[::-1]
    out = np.empty(len(ids), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            idx = order[start:start + batch_size]
            out[idx] = reranker.score_inputs(reranker.collate([ids[i] for i in idx])).cpu().numpy()
    return out


def train(reranker, pairs: pd.DataFrame, val: pd.DataFrame | None, question_of: dict, text_of: dict,
          cfg: TrainConfig = TrainConfig(), log=print):
    """Train LoRA adapters on `pairs` in place, with early stopping on `val`.

    reranker: an insight.rerank.Reranker (or any object with token_ids, collate, score_inputs,
        model and torch). Its model is wrapped with LoRA here if it is not already a PEFT model.
    pairs: columns query_id, pos_id, neg_id and optional weight.
    val: columns query_id, doc_id, label, or None to skip evaluation (no early stopping).
    Returns a dict with the history (one row per evaluation), the best step and best accuracy.
    The best adapter weights are loaded into the model before returning, and it is left in
    eval mode.
    """
    torch = reranker.torch
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    from peft import PeftModel

    if not isinstance(reranker.model, PeftModel):
        reranker.model = add_lora(reranker.model, cfg)
    model = reranker.model
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # Tokenize once: every distinct (question, paper) prompt.
    cache = {}

    def tok(q, d):
        """Prompt token ids of (question id q, paper id d), tokenized once and then cached."""
        key = (q, d)
        if key not in cache:
            cache[key] = reranker.token_ids(question_of[q], text_of[d])
        return cache[key]

    pos_ids = [tok(q, d) for q, d in zip(pairs.query_id, pairs.pos_id)]
    neg_ids = [tok(q, d) for q, d in zip(pairs.query_id, pairs.neg_id)]
    weights = pairs["weight"].to_numpy(dtype=np.float32) if "weight" in pairs else np.ones(len(pairs), np.float32)
    val_ids = [tok(q, d) for q, d in zip(val.query_id, val.doc_id)] if val is not None and len(val) else None

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(pairs) / (cfg.batch_pairs * cfg.grad_accum))
    total = max(1, steps_per_epoch * cfg.epochs)
    warm = int(cfg.warmup_frac * total)
    # Learning-rate factor: linear warmup over the first `warm` steps, then linear decay to 0 at `total`.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    eval_every = cfg.eval_every or steps_per_epoch

    def evaluate():
        """Mean validation pairwise accuracy with the current adapters (scored in eval mode, then
        back to train mode)."""
        model.eval()
        acc = mean_pairwise_accuracy(val, score_ids(reranker, val_ids, cfg.eval_batch_size))
        model.train()
        return acc

    history = []
    best = {"step": 0, "val_pairwise_acc": evaluate() if val_ids else math.nan,
            "state": adapter_state(model)}
    history.append({"step": 0, "epoch": 0.0, "train_loss": math.nan, "val_pairwise_acc": best["val_pairwise_acc"]})
    log(f"step 0: val pairwise acc {best['val_pairwise_acc']:.4f}, {len(pairs)} train pairs, "
        f"{steps_per_epoch} steps per epoch")

    rng = np.random.default_rng(cfg.seed)
    model.train()
    step, since_best, running, t0 = 0, 0, [], time.time()
    stop = False
    for epoch in range(cfg.epochs):
        order = rng.permutation(len(pairs))
        micro = [order[i:i + cfg.batch_pairs] for i in range(0, len(order), cfg.batch_pairs)]
        step_total = step_weight_totals(micro, weights, cfg.grad_accum)
        for m, idx in enumerate(micro):
            # One forward pass: the first n rows are the credited papers, the last n their paired
            # rejected papers, so s[:n] and s[n:] line up pair by pair.
            batch = reranker.collate([pos_ids[i] for i in idx] + [neg_ids[i] for i in idx])
            s = reranker.score_inputs(batch)
            n = len(idx)
            w = torch.as_tensor(weights[idx], device=s.device)
            # Weighted loss sum over the step's total weight: each step is the weighted mean over all
            # its pairs (with weights all 1, the plain mean over the step's pairs).
            loss = pairwise_loss(s[:n], s[n:], w)
            (loss * w.sum() / step_total[m]).backward()
            running.append(loss.item())
            # Step only after every grad_accum micro-batches, or after the epoch's last (shorter) group.
            if (m + 1) % cfg.grad_accum and m + 1 != len(micro):
                continue
            torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % eval_every == 0 or (m + 1 == len(micro) and epoch + 1 == cfg.epochs):
                acc = evaluate() if val_ids else math.nan
                row = {"step": step, "epoch": round(step / steps_per_epoch, 3),
                       "train_loss": float(np.mean(running)), "val_pairwise_acc": acc}
                history.append(row)
                log(f"step {step} (epoch {row['epoch']}): train loss {row['train_loss']:.4f}, "
                    f"val pairwise acc {acc:.4f}, {time.time() - t0:.0f}s")
                running = []
                if val_ids is None or acc > best["val_pairwise_acc"]:
                    best = {"step": step, "val_pairwise_acc": acc, "state": adapter_state(model)}
                    since_best = 0
                else:
                    since_best += 1
                    if since_best >= cfg.patience:
                        log(f"early stop: no improvement for {cfg.patience} evaluations")
                        stop = True
                        break
        if stop:
            break

    load_adapter_state(model, best["state"])
    model.eval()
    return {"history": pd.DataFrame(history), "best_step": best["step"],
            "best_val_pairwise_acc": best["val_pairwise_acc"], "steps": step,
            "config": asdict(cfg)}


# ---------- cross-validation: one fold at a time (conditions D and E) ----------

def splits_from_csv(path) -> list:
    """The project-level splits saved by scripts/make_folds.py (results/folds.csv), one per test fold."""
    from insight import folds

    df = pd.read_csv(path)
    out = []
    for f, g in df.groupby("fold", sort=True):
        out.append(folds.Split(fold=int(f), train=g.query_id[g.role == "train"].tolist(),
                               val=g.query_id[g.role == "val"].tolist(),
                               test=g.query_id[g.role == "test"].tolist()))
    return out


def check_shortlist_fold(shortlist: pd.DataFrame, fold: int, test_q) -> None:
    """Refuse a per-fold shortlist whose rows for this fold's test questions came from another fold.

    A shortlist built by a trained retriever (RQ3, results/shortlist_rq3.parquet) carries a `fold`
    column: the fold whose retriever held the question out. The fold-f reranker may only rescore a
    test question's shortlist when that shortlist came from the fold-f retriever, so neither model
    was trained on the question. Every test question must also have rows. A shortlist without a
    `fold` column (condition B, no training) is the same for every fold and is not checked.
    """
    if "fold" not in shortlist.columns:
        return
    sl = shortlist[shortlist.query_id.isin(set(test_q))]
    missing = sorted(set(test_q) - set(sl.query_id))
    if missing:
        raise ValueError(f"fold {fold}: {len(missing)} test questions have no shortlist rows, e.g. {missing[0]}")
    wrong = sl[sl.fold != fold]
    if len(wrong):
        raise ValueError(f"fold {fold}: {wrong.query_id.nunique()} test questions have shortlist rows "
                         f"from fold(s) {sorted(wrong.fold.unique().tolist())}")


def score_texts(reranker, queries: list[str], docs: list[str], batch_size: int) -> np.ndarray:
    """Scores for (queries[i], docs[i]) with the reranker's current weights (adapters included)."""
    ids = [reranker.token_ids(q, d) for q, d in zip(queries, docs)]
    return score_ids(reranker, ids, batch_size)


def score_test_fold(reranker, table: pd.DataFrame, test_q: list[str], question_of: dict, text_of: dict,
                    shortlist: pd.DataFrame | None, depth: int = 100, top_k: int = 100,
                    batch_size: int = 32):
    """Held-out scores for one fold's test questions, after training is finished.

    Returns (run_df, pairs): the reranked shortlist of the test questions (empty if shortlist is
    None) and every labeled (test question, credited or rejected paper) pair with its score.
    The test labels are read here only to list which pairs to score and to attach the label
    column for evaluation; the scores themselves never depend on them (a test checks this).
    """
    from insight import rerank as R

    def fn(qs, ds):
        """Score (question text, paper text) pairs with the trained reranker (rerank_run's score_fn)."""
        return score_texts(reranker, qs, ds, batch_size)

    if shortlist is not None:
        sl = shortlist[shortlist.query_id.isin(set(test_q))]
        run_df = R.rerank_run(sl, question_of, text_of, fn, depth, top_k)
    else:
        run_df = pd.DataFrame(columns=["query_id", "rank", "doc_id", "score", "first_rank"])
    pairs = R.labeled_pairs(table, test_q)
    pairs["score"] = fn(pairs.query_id.map(question_of).tolist(), pairs.doc_id.map(text_of).tolist()) \
        if len(pairs) else []
    return run_df, pairs


def subsample(pairs: pd.DataFrame, val: pd.DataFrame, max_pairs: int | None, max_val_queries: int | None,
              seed: int = 0):
    """Seeded subsets for CPU smoke tests: at most max_pairs training pairs and max_val_queries
    validation questions. None keeps everything (the real runs)."""
    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = pairs.sample(n=max_pairs, random_state=seed).reset_index(drop=True)
    if max_val_queries is not None:
        keep = list(dict.fromkeys(val.query_id))[:max_val_queries]
        val = val[val.query_id.isin(keep)].reset_index(drop=True)
    return pairs, val


def run_fold(reranker, table: pd.DataFrame, split, question_of: dict, text_of: dict,
             cfg: TrainConfig = TrainConfig(), shortlist: pd.DataFrame | None = None,
             depth: int = 100, top_k: int = 100, max_pairs: int | None = None,
             max_val_queries: int | None = None, test_limit: int | None = None, log=print) -> dict:
    """Train on one fold's training questions, early-stop on its validation questions, then score
    its test questions with the best adapters.

    The training step only sees fold_pairs(table, split, cfg), which reads train and validation
    rows. Test questions are scored on every kind (core and subfield) even when cfg.kinds
    restricts training (the core-only ablation), so all conditions are evaluated on the same
    questions. Returns {"train": train() output, "run": run_df, "pairs": pairs}, with a `fold`
    column added to every table.
    """
    pairs, val = fold_pairs(table, split, cfg, shortlist)
    pairs, val = subsample(pairs, val, max_pairs, max_val_queries, cfg.seed)
    n_mined = int((pairs.source == "mined").sum())
    log(f"fold {split.fold}: {len(pairs)} training pairs ({n_mined} mined), "
        f"{val.query_id.nunique()} validation questions "
        f"({len(val)} labeled papers), {len(split.test)} test questions")
    out = train(reranker, pairs, val if len(val) else None, question_of, text_of, cfg, log=log)
    test_q = list(split.test)[:test_limit] if test_limit is not None else list(split.test)
    run_df, test_pairs = score_test_fold(reranker, table, test_q, question_of, text_of, shortlist,
                                         depth, top_k, cfg.eval_batch_size)
    out["history"] = out["history"].assign(fold=split.fold)
    return {"train": out, "run": run_df.assign(fold=split.fold), "pairs": test_pairs.assign(fold=split.fold),
            "n_train_pairs": len(pairs), "n_mined_pairs": n_mined,
            "n_val_questions": int(val.query_id.nunique())}
