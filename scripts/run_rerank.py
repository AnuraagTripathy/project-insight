"""Condition C: rerank a retriever's shortlist with Qwen3-Reranker.

Steps:
1. Read the shortlist (default results/shortlist_B.parquet) and keep each question's top `depth`.
2. Score every (question, paper) pair with s = z_yes - z_no and re-sort; write
   results/run_<tag>.parquet (query_id, rank, doc_id, score, first_rank).
3. Score every labeled (question, credited or rejected paper) pair, shortlisted or not, and write
   results/pairs_<tag>.parquet (query_id, doc_id, label, score) for pairwise accuracy.
4. Write results/metrics_<tag>.csv (one row per question: recall@5/20/100, ndcg@20, mrr,
   pairwise accuracy) and print core and subfield means next to the shortlist's own metrics.

Full run (H100): uv run python scripts/run_rerank.py --config configs/C.yaml
CPU smoke test:  uv run python scripts/run_rerank.py --shortlist results/run_A.parquet \
                     --dtype float32 --query-limit 2 --depth 10 --tag smoke --out-dir outputs/smoke

Other uses, same code and outputs:
- Off-the-shelf 4B reranker (C4B): add --model Qwen/Qwen3-Reranker-4B --tag C4B
- C on RQ3's shortlist: --shortlist results/shortlist_rq3.parquet --tag C_rq3 --no-pairs
- A general LLM scored the same way, no reasoning: --model Qwen/Qwen3-4B --tag Q4B. Its chat
  template with enable_thinking=False gives exactly C's prompt (checked Nov 26).
- Reasoning first (--think, insight.rerank.think_score): the same LLM writes a reasoning trace
  before the yes/no token; the traces go to outputs/thoughts_<tag>.parquet (gitignored).
- Split over GPUs: one job per shard with --shard K/N (K = 0..N-1), then
  --tag <tag> --combine N merges the shard files.
"""

import argparse
import time
from dataclasses import replace
from functools import partial

import pandas as pd
import yaml

from insight import data, metrics, retrieve_bm25, rerank as R

COLS = R.METRIC_COLS


def combine(tag: str, n: int, out, tdir):
    """Concatenate the shard outputs <kind>_<tag>_s0 ... _s{n-1} into <kind>_<tag>."""
    for kind, ext, d in [("run", "parquet", out), ("pairs", "parquet", out), ("metrics", "csv", out),
                         ("thoughts", "parquet", tdir)]:
        paths = [d / f"{kind}_{tag}_s{k}.{ext}" for k in range(n)]
        if not any(p.exists() for p in paths):
            continue
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"missing shard outputs: {missing}")
        if ext == "csv":
            df = pd.concat([pd.read_csv(p, index_col=0) for p in paths])
            assert df.index.is_unique, "a question in two shards"
            df.to_csv(d / f"{kind}_{tag}.csv")
        else:
            pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True).to_parquet(
                d / f"{kind}_{tag}.{ext}", index=False)
        print(f"wrote {d / f'{kind}_{tag}.{ext}'} from {n} shards")
    per_q = pd.read_csv(out / f"metrics_{tag}.csv", index_col=0)
    cols = [c for c in COLS if c in per_q]
    print(per_q.groupby("kind")[cols].mean().assign(n=per_q.groupby("kind").size()).round(4).to_string())


def main():
    """Rerank the shortlist (or merge shard outputs with --combine) and write the run, pairs and metrics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(data.ROOT / "configs" / "C.yaml"))
    ap.add_argument("--shortlist", default=None, help="override the config's shortlist")
    ap.add_argument("--out-dir", default=str(data.ROOT / "results"))
    ap.add_argument("--tag", default="C", help="suffix for the output files")
    ap.add_argument("--model", default=None, help="override the config's model")
    ap.add_argument("--dtype", default=None, help="override the config's dtype")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None, help="override the config's depth")
    ap.add_argument("--query-limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--no-pairs", action="store_true", help="skip scoring the labeled pairs")
    ap.add_argument("--think", action="store_true", help="reason before answering (Qwen3 thinking mode)")
    ap.add_argument("--max-think-tokens", type=int, default=2048, help="cap on each reasoning trace")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed for --think")
    ap.add_argument("--thoughts-dir", default=str(data.ROOT / "outputs"),
                    help="where --think writes its traces (gitignored: they quote dataset text)")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="score only every N-th question starting at K; outputs get the suffix _sK")
    ap.add_argument("--combine", type=int, default=None, metavar="N",
                    help="merge the N shard outputs of --tag into one set of files, then exit")
    args = ap.parse_args()
    if args.combine is not None:
        return combine(args.tag, args.combine, data.Path(args.out_dir), data.Path(args.thoughts_dir))

    raw = yaml.safe_load(open(args.config))
    cfg = R.RerankConfig.from_yaml(args.config)
    cfg = replace(cfg, **{k: v for k, v in {"model": args.model, "dtype": args.dtype,
                                             "batch_size": args.batch_size, "depth": args.depth}.items()
                          if v is not None})
    dcfg = data.DataConfig.from_yaml(data.ROOT / raw.get("data_config", "configs/data.yaml"))
    ds = data.load(dcfg)
    table = ds.table
    shortlist = pd.read_parquet(data.ROOT / (args.shortlist or raw["shortlist"]))
    qids = list(dict.fromkeys(shortlist.query_id))
    if args.query_limit is not None:
        qids = qids[: args.query_limit]
        shortlist = shortlist[shortlist.query_id.isin(qids)]
    if args.shard is not None:
        k, n = map(int, args.shard.split("/"))
        qids = qids[k::n]
        shortlist = shortlist[shortlist.query_id.isin(qids)]
        args.tag = f"{args.tag}_s{k}"
    full = args.query_limit is None and len(qids) == len(table)

    text_of = dict(zip(ds.corpus.id, R.doc_texts(ds.corpus, cfg.fields, cfg.field_sep)))
    question_of = table.question.to_dict()

    rr = R.Reranker(cfg)
    print(f"model {cfg.model} on {rr.device}, dtype {cfg.dtype}, depth {cfg.depth}, {len(qids)} questions"
          + (f", thinking (cap {args.max_think_tokens} tokens)" if args.think else ""))
    log = []
    score_fn = (partial(R.think_score, rr, max_think_tokens=args.max_think_tokens, seed=args.seed, log=log)
                if args.think else rr.score)

    t0 = time.time()
    run_df = R.rerank_run(shortlist, question_of, text_of, score_fn, cfg.depth, cfg.top_k,
                          show_progress=True)
    n_pairs = len(run_df)
    secs = time.time() - t0
    print(f"scored {n_pairs} shortlist pairs in {secs:.0f}s ({secs / max(n_pairs, 1):.2f}s per pair)")
    if args.think:  # rerank_run scores the shortlist in (query_id, rank) order
        sl = shortlist[shortlist["rank"] <= cfg.depth].sort_values(["query_id", "rank"])
        thoughts = sl[["query_id", "doc_id", "rank"]].reset_index(drop=True).join(pd.DataFrame(log))
        print(f"reasoning tokens per pair: mean {thoughts.think_tokens.mean():.0f}, "
              f"median {thoughts.think_tokens.median():.0f}, max {thoughts.think_tokens.max()}; "
              f"{(~thoughts.closed).mean():.1%} hit the cap")

    pairs = R.labeled_pairs(table, qids)
    if args.no_pairs:
        pairs = pairs.iloc[:0].assign(score=[])
    else:
        t0 = time.time()
        fn = (partial(R.think_score, rr, max_think_tokens=args.max_think_tokens, seed=args.seed)
              if args.think else rr.score)
        pairs["score"] = fn(pairs.query_id.map(question_of).tolist(),
                            pairs.doc_id.map(text_of).tolist(), show_progress=True)
        print(f"scored {len(pairs)} labeled pairs in {time.time() - t0:.0f}s")

    out = data.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_df.to_parquet(out / f"run_{args.tag}.parquet", index=False)
    pairs.to_parquet(out / f"pairs_{args.tag}.parquet", index=False)
    per_q = R.per_question(run_df, pairs, table, qids)
    if cfg.depth < 100:  # the run holds only the top `depth`: these would be recall@depth, mrr@depth
        per_q[["recall@100", "mrr"]] = float("nan")
    per_q.to_csv(out / f"metrics_{args.tag}.csv")
    if args.think:
        tdir = data.Path(args.thoughts_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        thoughts.to_parquet(tdir / f"thoughts_{args.tag}.parquet", index=False)
    print(f"wrote {out}/run_{args.tag}.parquet, pairs_{args.tag}.parquet, metrics_{args.tag}.csv")

    # The shortlist's own metrics on the same questions and depth, for the B to C comparison.
    base = metrics.evaluate(retrieve_bm25.as_ranked_lists(shortlist[shortlist["rank"] <= cfg.depth]),
                            table.positives.loc[qids].to_dict())
    base.insert(0, "kind", table.kind.loc[base.index])
    for name, df in [("shortlist", base), (args.tag, per_q)]:
        cols = [c for c in COLS if c in df]
        summary = df.groupby("kind")[cols].mean()
        summary.insert(0, "n", df.groupby("kind").size())
        print(f"\n{name}:\n{summary.round(4).to_string()}")
    if not full and args.shard is None:
        print("\npartial run (--query-limit): results are a smoke test only")


if __name__ == "__main__":
    main()
