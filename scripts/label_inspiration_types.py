"""RQ1: label every author rationale with the paper's inspiration types using an LLM.

1,348 units: 661 per-paper core rationales and 687 per-question subfield rationales. The prompt,
taxonomy and reply parsing live in insight.inspiration_types; this script only builds units,
calls the Anthropic Messages API (structured JSON output) and writes the label file.

Modes:
  --dry-run   Build the prompts for a fixed sample of `dry_run_n` units (default 20), write them to
              outputs/rq1_types/dryrun_prompts.jsonl (gitignored: they contain dataset text), and
              print sizes and a cost estimate. Makes no API call and needs no key.
  (default)   Label all units (or the first --limit). Replies are cached one JSON line per unit in
              outputs/rq1_types/replies.jsonl, so a rerun only calls the API for missing units.
              Writes results/inspiration_types.csv (ids and 0/1 type columns, no dataset text).

Usage:
  uv run python scripts/label_inspiration_types.py --dry-run
  uv run --group llm python scripts/label_inspiration_types.py            # needs ANTHROPIC_API_KEY
"""

import argparse
import json
import time
from pathlib import Path

from insight import data, inspiration_types as T

OUT_DIR = data.ROOT / "outputs" / "rq1_types"


def build_units():
    """Load the dataset and return the 1,348 rationale units (one row each, see insight.inspiration_types)."""
    ds = data.load()
    return T.rationale_units(ds.labels, ds.queries, ds.corpus)


def estimate(units, cfg):
    """Rough prompt size: system prompt chars, each unit's user prompt chars, and total input tokens."""
    sys_chars = len(T.system_prompt(cfg))
    user_chars = [len(T.user_prompt(u, cfg)) for _, u in units.iterrows()]
    tok_in = (sys_chars * len(units) + sum(user_chars)) / cfg.chars_per_token
    return sys_chars, user_chars, tok_in


def call_model(client, unit, cfg):
    """Ask the model for one unit's types (JSON schema output); return the reply text and token usage."""
    resp = client.messages.create(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        system=[{"type": "text", "text": T.system_prompt(cfg), "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": T.user_prompt(unit, cfg)}],
        output_config={"effort": cfg.effort,
                       "format": {"type": "json_schema", "schema": T.output_schema(cfg)}},
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"refusal on {unit['unit_id']}")
    text = next(b.text for b in resp.content if b.type == "text")
    return text, resp.usage


def main():
    """Run the chosen mode: --dry-run, --export-batches, --import-replies, or label through the API."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(data.ROOT / "configs" / "rq1_types.yaml"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="label only the first N units")
    ap.add_argument("--out", default=str(data.ROOT / "results" / "inspiration_types.csv"))
    ap.add_argument("--export-batches", type=int, default=None, metavar="K",
                    help="no API: write the exact prompts in K batch files (plus a seeded 100-unit "
                         "reliability batch) under outputs/rq1_types/batches/ for an external labeler")
    ap.add_argument("--import-replies", action="store_true",
                    help="no API: parse outputs/rq1_types/batches/replies_*.jsonl lines {unit_id, reply} "
                         "with the strict parser, cache the valid ones and write the label file")
    ap.add_argument("--labeler", default="claude-opus-5-5 via Claude Code subagents",
                    help="recorded as the model of imported replies")
    args = ap.parse_args()
    cfg = T.TypeConfig.from_yaml(args.config)

    units = build_units()
    print(f"units: {len(units)} ({(units.kind == 'core').sum()} core, {(units.kind == 'subfield').sum()} subfield)")
    sys_chars, user_chars, tok_in = estimate(units, cfg)
    print(f"system prompt: {sys_chars} chars; user prompts: median {sorted(user_chars)[len(user_chars) // 2]}, "
          f"max {max(user_chars)} chars")
    print(f"estimated input tokens for all units (chars / {cfg.chars_per_token:g}, no caching): {tok_in:,.0f} "
          f"-> about ${tok_in * cfg.price_in / 1e6:.2f} at ${cfg.price_in:g}/M; output and thinking tokens "
          f"come on top at ${cfg.price_out:g}/M")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        sample = T.dry_run_sample(units, cfg.dry_run_n, cfg.seed)
        path = OUT_DIR / "dryrun_prompts.jsonl"
        with path.open("w") as f:
            for _, u in sample.iterrows():
                f.write(json.dumps({"unit_id": u.unit_id, "kind": u.kind, "system": T.system_prompt(cfg),
                                    "user": T.user_prompt(u, cfg), "schema": T.output_schema(cfg)}) + "\n")
        print(f"dry run: {len(sample)} prompts ({(sample.kind == 'core').sum()} core, "
              f"{(sample.kind == 'subfield').sum()} subfield) -> {path}; no API call made")
        return

    bdir = OUT_DIR / "batches"  # gitignored: prompts and replies quote dataset text
    if args.export_batches:
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "system_prompt.txt").write_text(T.system_prompt(cfg), encoding="utf-8")
        k = args.export_batches
        parts = {f"batch_{i}": units.iloc[i::k] for i in range(k)}
        parts["batch_rel"] = units.sample(n=100, random_state=cfg.seed)  # second, independent labeling
        for name, part in parts.items():
            with (bdir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                for _, u in part.iterrows():
                    f.write(json.dumps({"unit_id": u.unit_id, "prompt": T.user_prompt(u, cfg)}) + "\n")
            print(f"{name}: {len(part)} units -> {bdir / (name + '.jsonl')}")
        return

    cache_path = OUT_DIR / "replies.jsonl"
    if args.import_replies:
        replies, bad = {}, []
        for path in sorted(bdir.glob("replies_*.jsonl")):
            if path.name.startswith("replies_rel"):
                continue  # the reliability relabeling is read by notebook 05, not cached as labels
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                # a raw reply string, or its fields directly ({"types": [...], "reason": ...})
                text = r["reply"] if "reply" in r else json.dumps({"types": r.get("types"), "reason": r.get("reason", "")})
                try:
                    replies[r["unit_id"]] = {"unit_id": r["unit_id"], **T.parse_reply(text, cfg),
                                             "model": args.labeler}
                except ValueError as e:
                    bad.append((r["unit_id"], str(e)))
        unknown = set(replies) - set(units.unit_id)
        assert not unknown, f"replies for unknown units: {sorted(unknown)[:3]}"
        missing = units[~units.unit_id.isin(replies)]
        print(f"valid replies: {len(replies)}; invalid: {len(bad)}; units still missing: {len(missing)}")
        for uid, err in bad[:20]:
            print(f"  invalid {uid}: {err}")
        with cache_path.open("w", encoding="utf-8") as f:
            for u in units.unit_id:
                if u in replies:
                    f.write(json.dumps(replies[u]) + "\n")
        if len(missing):
            (bdir / "missing.jsonl").write_text("".join(
                json.dumps({"unit_id": u.unit_id, "prompt": T.user_prompt(u, cfg)}) + "\n"
                for _, u in missing.iterrows()), encoding="utf-8")
            print(f"wrote the {len(missing)} missing prompts to {bdir / 'missing.jsonl'}; label file not written")
            return
        table = T.label_table(units, replies, cfg)
        table.to_csv(args.out, index=False)
        print(f"wrote {len(table)} labeled units -> {args.out}")
        print(T.type_shares(table, cfg).round(3).to_string())
        return

    import anthropic  # optional dependency group "llm"

    client = anthropic.Anthropic()
    replies = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            r = json.loads(line)
            replies[r["unit_id"]] = r
    todo = units if args.limit is None else units.head(args.limit)
    todo = todo[~todo.unit_id.isin(replies)]
    print(f"cached replies: {len(replies)}; to label now: {len(todo)}")
    used_in = used_out = 0
    t0 = time.time()
    with cache_path.open("a") as f:
        for i, (_, u) in enumerate(todo.iterrows(), 1):
            text, usage = call_model(client, u, cfg)
            parsed = T.parse_reply(text, cfg)  # raises on an invalid reply, so nothing bad is cached
            rec = {"unit_id": u.unit_id, **parsed, "model": cfg.model}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            replies[u.unit_id] = rec
            used_in += usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)
            used_out += usage.output_tokens
            if i % 50 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s  tokens in {used_in:,} out {used_out:,}")

    table = T.label_table(units, replies, cfg)
    table.to_csv(args.out, index=False)
    print(f"wrote {len(table)} labeled units -> {args.out}")
    print(T.type_shares(table, cfg).round(3).to_string())


if __name__ == "__main__":
    main()
