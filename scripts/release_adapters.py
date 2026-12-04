"""Stage (and optionally push) the trained LoRA adapters to the Hugging Face Hub, one repo per fold.

Every fold has its own adapter, trained on the other four folds' questions, so a fold's adapter
is the only one that never saw that fold's test questions (results/folds.csv). Each repo gets the
adapter files, the fold's training summary and a model card with the base model, the fold's
held-out metrics (read from results/metrics_<tag>.csv) and how to load it.

    uv run python scripts/release_adapters.py                      # dry run: stage into outputs/release/
    uv run python scripts/release_adapters.py --push --namespace <hf-user>   # needs HF_TOKEN; private repos
    uv run python scripts/release_adapters.py --push --namespace <hf-user> --public --only rq3_4b

License: the adapters are trained on ScholarCatalyst's labels (CC BY-NC 4.0), so they are released
under CC BY-NC 4.0; the base models are Apache 2.0 (decision log, Nov 28).
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from insight import data

CONDITIONS = {
    "D": ("Qwen/Qwen3-Reranker-0.6B", "reranker",
          "Condition D: LoRA on Qwen3-Reranker-0.6B trained with a pairwise loss on (question, author-credited, "
          "author-rejected) paper pairs."),
    "E": ("Qwen/Qwen3-Reranker-0.6B", "reranker",
          "Condition E: as D, plus unlabeled shortlist papers (ranks 30 to 100) as weak negatives, configured at "
          "weight 0.3; a loss-normalization bug, fixed after this run, made their effective weight about 0.43 of "
          "an author pair (project decision log, Nov 28)."),
    "D_core": ("Qwen/Qwen3-Reranker-0.6B", "reranker",
               "Ablation D_core: as D, trained on core questions only."),
    "rq3_4b": ("Qwen/Qwen3-Embedding-4B", "retriever",
               "RQ3 retriever: LoRA on Qwen3-Embedding-4B trained with InfoNCE on (question, author-credited paper) "
               "pairs, in-batch and author-rejected negatives."),
}
RANK_METRICS = ["recall@20", "recall@100", "ndcg@20"]

USAGE = {
    "reranker": """```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("{base}", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "{repo}").eval()
tokenizer = AutoTokenizer.from_pretrained("{base}", padding_side="left")
# Score a (question, paper) pair as logit("yes") - logit("no") with the Qwen3-Reranker prompt and the
# inspiration instruction in configs/C.yaml of the project repository (insight.rerank.Reranker).
```""",
    "retriever": """```python
from peft import PeftModel
from transformers import AutoModel, AutoTokenizer
base = AutoModel.from_pretrained("{base}", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "{repo}").merge_and_unload().eval()
tokenizer = AutoTokenizer.from_pretrained("{base}", padding_side="left")
# Embed questions as "Instruct: <instruction>\\nQuery:<question>" (instruction in configs/B.yaml of the
# project repository) and papers as "title\\nabstract", last-token pooling, L2-normalized (insight.retrieve_dense).
```""",
}


def fold_metrics(tag: str, fold: int) -> pd.DataFrame:
    """Mean held-out metrics of one fold, per question kind, from results/metrics_<tag>.csv."""
    m = pd.read_csv(data.ROOT / "results" / f"metrics_{tag}.csv", index_col=0)
    cols = [c for c in RANK_METRICS + ["pairwise_acc"] if c in m and m[c].notna().any()]
    g = m[m.fold == fold].groupby("kind")[cols].mean()
    return g.assign(questions=m[m.fold == fold].groupby("kind").size())


def model_card(tag: str, fold: int, repo: str, summary: dict) -> str:
    """The Hugging Face model card (README.md) for one fold's adapter: what it is, metrics, settings, usage."""
    base, kind, what = CONDITIONS[tag]
    met = fold_metrics(tag, fold)
    cols = [c for c in met.columns if c != "questions"]
    rows = "\n".join(f"| {k} | {int(r['questions'])} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |"
                     for k, r in met.iterrows())
    header = "| kind | questions | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols)
    tcfg = summary.get("train_config", summary.get("config", {}))
    keys = ["lora_r", "lora_alpha", "lora_dropout", "target_modules", "lr", "epochs", "tau", "kinds", "mine_ranks", "mine_weight"]
    settings = "\n".join(f"- `{k}`: {tcfg[k]}" for k in keys if k in tcfg)
    return f"""---
base_model: {base}
library_name: peft
license: cc-by-nc-4.0
tags: [scientific-literature, {"reranking" if kind == "reranker" else "dense-retrieval"}, lora, scholarcatalyst]
---

# {repo}

{what} Fold {fold} of 5: trained on the questions of the other four project-level folds of ScholarCatalyst
(Kim et al., 2026), early-stopped on held-out training projects, and evaluated only on fold {fold}'s questions.
Use this adapter only for questions it did not train on; each fold of the project has its own.

## Held-out metrics on fold {fold}

{header}
{rows}

## Training

{settings}

## Usage

{USAGE[kind].format(base=base, repo=repo)}

## License

Trained on ScholarCatalyst author labels (CC BY-NC 4.0), so released under CC BY-NC 4.0 (non-commercial use).
The base model {base} is Apache 2.0.
"""


def stage(tag: str, fold: int, src: Path, out: Path, repo: str) -> Path:
    """Copy one fold's adapter into out/<repo name> with its training summary and model card; return that folder."""
    dst = out / repo.split("/")[-1]
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src / "adapter", dst)
    summary = json.loads((src / "summary.json").read_text()) if (src / "summary.json").exists() else {}
    (dst / "training_summary.json").write_text(json.dumps(summary, indent=2))
    (dst / "README.md").write_text(model_card(tag, fold, repo, summary), encoding="utf-8")
    return dst


def main():
    """Stage every requested adapter that exists; with --push also create the Hub repos and upload."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="<namespace>", help="Hugging Face user or organization")
    ap.add_argument("--prefix", default="insight")
    ap.add_argument("--only", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--out", default=str(data.ROOT / "outputs" / "release"))
    ap.add_argument("--push", action="store_true", help="create the repos and upload (needs HF_TOKEN)")
    ap.add_argument("--public", action="store_true", help="make the repos public (default private)")
    args = ap.parse_args()
    if args.push and args.namespace == "<namespace>":
        raise SystemExit("--push needs --namespace")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    api = None
    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
    for tag in args.only:
        for fold in range(5):
            src = data.ROOT / "outputs" / tag / f"fold{fold}"
            if not (src / "adapter" / "adapter_config.json").exists():
                print(f"{tag} fold {fold}: no adapter in {src / 'adapter'}, skipped")
                continue
            repo = f"{args.namespace}/{args.prefix}-{tag.replace('_', '-').lower()}-fold{fold}"
            dst = stage(tag, fold, src, out, repo)
            print(f"{tag} fold {fold}: staged {dst}")
            if api is not None:
                api.create_repo(repo, private=not args.public, exist_ok=True)
                api.upload_folder(folder_path=str(dst), repo_id=repo, commit_message="Upload adapter")
                print(f"   pushed to https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
