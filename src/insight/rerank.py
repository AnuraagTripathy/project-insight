"""Cross-encoder reranking with Qwen3-Reranker (condition C; D and E add LoRA on top).

The reranker is a decoder-only LLM. It reads one (question, paper) pair inside a fixed chat
prompt and is asked whether the paper meets the instruction; the answer can only be "yes" or
"no". The prompt is copied from the Qwen3-Reranker model card (Transformers usage), which is the
same text as the repo's ``chat_template.jinja``:

    <|im_start|>system
    Judge whether the Document meets the requirements based on the Query and the Instruct
    provided. Note that the answer can only be "yes" or "no".<|im_end|>
    <|im_start|>user
    <Instruct>: {instruction}
    <Query>: {query}
    <Document>: {doc}<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

(the system line is one line in the real prompt). The score is the difference of the next-token
logits for "yes" and "no",

    s(q, d) = z_yes - z_no,

which is the log-odds of "yes": sigmoid(s) equals the card's probability
softmax([z_no, z_yes])[1]. It is also the raw score the card's Sentence Transformers example
prints. Training (D, E) uses the same score, so ``score_inputs`` keeps gradients.

The instruction asks about inspiration rather than relevance. Neither the model card nor
ScholarCatalyst gives a pointwise inspiration instruction (the paper's Appendix G.2 prompt is
listwise), so ours is condensed from that listwise prompt (decision log, Nov 9).

The module also holds the thinking variant (`think_score`: the model reasons before it answers),
`rerank_run` and `sort_run` (rescore a shortlist and re-sort it, equal scores in shortlist order),
and `per_question` (the per-question metric table every condition reports).

Usage (scripts/run_rerank.py does this for a whole shortlist):

    rr = Reranker(RerankConfig.from_yaml("configs/C.yaml"))
    s = rr.score(["a research question"], ["paper title\\npaper abstract"])
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from insight.data import doc_texts  # noqa: F401  (re-exported: scripts call rerank.doc_texts)

# Model card, Transformers usage: the text before and after "<Instruct>: ...<Document>: ...".
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    "the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CARD_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

# Ours (decision log, Nov 9), condensed from ScholarCatalyst's listwise reranking prompt
# (arXiv:2610.02202, Appendix G.2): "Rank a paper higher when its scientific contribution would
# meaningfully inform how a researcher thinks about or approaches this question. Rank it lower
# when it is merely topically related and does not provide insight for this research."
INSPIRATION_INSTRUCTION = (
    "Given a research question, judge whether the paper could inspire the research: its scientific "
    "contribution would meaningfully inform how a researcher thinks about or approaches the "
    "question, rather than being merely topically related"
)


@dataclass
class RerankConfig:
    """Reranker settings, filled from the `rerank` section of configs/C.yaml (condition C,
    scripts/run_rerank.py) and of configs/D.yaml, D_core.yaml, E.yaml and E_rq3.yaml
    (scripts/train_rerankers.py), whose sections must equal C's so that only training differs.
    scripts/run_rerank.py can override model, dtype, batch_size and depth on the command line.

    Fields:
    - model: Hugging Face id (or local path) of the Qwen3-Reranker checkpoint.
    - instruction: the text after "<Instruct>: " in the prompt. Default INSPIRATION_INSTRUCTION;
      CARD_INSTRUCTION is the model card's relevance instruction.
    - fields, field_sep: corpus columns joined into the paper text and the separator between
      them (insight.data.doc_texts).
    - max_length: cap on the whole prompt, in tokens; only the middle part is truncated.
    - batch_size: (question, paper) pairs per forward pass when scoring.
    - dtype: torch dtype name of the weights, "bfloat16" or "float32".
    - attn_implementation: attention kernel passed to Transformers ("sdpa"), or None for the
      library's default.
    - depth: shortlist papers rescored per question (the top `depth` ranks).
    - top_k: reranked papers written per question.
    """

    model: str = "Qwen/Qwen3-Reranker-0.6B"
    instruction: str = INSPIRATION_INSTRUCTION
    fields: list[str] = field(default_factory=lambda: ["title", "text"])
    field_sep: str = "\n"
    max_length: int = 8192  # whole prompt, in tokens (the card's value; nothing here comes close)
    batch_size: int = 16
    dtype: str = "bfloat16"  # "float32" on CPU for exact checks
    attn_implementation: str | None = "sdpa"
    depth: int = 100  # shortlist papers rescored per question
    top_k: int = 100  # reranked papers written per question

    @classmethod
    def from_yaml(cls, path):
        """Read the `rerank` section of a condition config; a missing section gives the defaults."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**raw.get("rerank", {}))


def format_pair(query: str, doc: str, instruction: str = INSPIRATION_INSTRUCTION) -> str:
    """The user turn exactly as the card's format_instruction builds it."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


class Reranker:
    """Qwen3-Reranker wrapper: (question, paper text) pairs in, scores z_yes - z_no out."""

    def __init__(self, cfg: RerankConfig = RerankConfig(), device: str | None = None, model=None):
        """Load the tokenizer and model and look up the token ids the score needs.

        cfg: model id, instruction, prompt cap, batch size, dtype and attention kernel.
        device: "cuda" or "cpu"; None picks cuda when it is available.
        model: an already loaded causal LM to use instead of loading cfg.model (used as given:
            not moved to `device` and not put in eval mode). The tokenizer always comes from
            cfg.model and pads on the left, so the last position of every row is the answer slot.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, padding_side="left")
        if model is None:
            kwargs = {"dtype": getattr(torch, cfg.dtype)}
            if cfg.attn_implementation:
                kwargs["attn_implementation"] = cfg.attn_implementation
            model = AutoModelForCausalLM.from_pretrained(cfg.model, **kwargs).to(self.device).eval()
        self.model = model
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")
        self.prefix_ids = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

    def token_ids(self, query: str, doc: str, suffix_ids: list[int] | None = None) -> list[int]:
        """Prompt token ids for one pair, as the card's process_inputs builds them.

        The middle part is truncated so the whole prompt fits in cfg.max_length (the card's
        truncation, applied before the fixed prefix and suffix are added). `suffix_ids` replaces
        the card's suffix (think_score uses it to leave the think block open).
        """
        suffix_ids = self.suffix_ids if suffix_ids is None else suffix_ids
        room = self.cfg.max_length - len(self.prefix_ids) - len(suffix_ids)
        mid = self.tokenizer(format_pair(query, doc, self.cfg.instruction), add_special_tokens=False,
                             truncation=True, max_length=room)["input_ids"]
        return self.prefix_ids + mid + suffix_ids

    def collate(self, ids: list[list[int]]):
        """Left-pad a batch of token id lists into model inputs on the device."""
        batch = self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    def score_inputs(self, inputs):
        """s = z_yes - z_no at the last position, as a float tensor (gradients kept).

        logits_to_keep=1 makes the model project only the last position onto the vocabulary
        (151,669 tokens) instead of every position, which is what dominates memory in training.
        """
        logits = self.model(**inputs, logits_to_keep=1).logits[:, -1, :]
        return (logits[:, self.yes_id] - logits[:, self.no_id]).float()

    def score(self, queries: list[str], docs: list[str], batch_size: int | None = None,
              show_progress: bool = False) -> np.ndarray:
        """Scores for pairs (queries[i], docs[i]), batched by similar length, in input order."""
        torch = self.torch
        assert len(queries) == len(docs)
        bs = batch_size or self.cfg.batch_size
        ids = [self.token_ids(q, d) for q, d in zip(queries, docs)]
        order = np.argsort([len(x) for x in ids], kind="stable")[::-1]  # longest first
        out = np.empty(len(ids), dtype=np.float64)
        it = range(0, len(ids), bs)
        if show_progress:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="rerank", unit="batch")
        with torch.inference_mode():
            for start in it:
                idx = order[start:start + bs]
                out[idx] = self.score_inputs(self.collate([ids[i] for i in idx])).cpu().numpy()
        return out


# Reasoning first (Qwen3 thinking mode). The Qwen3-4B chat template with enable_thinking=True ends
# the prompt at "<|im_start|>assistant\n" and the model writes "<think>...</think>" itself; with
# enable_thinking=False it appends the empty block that SUFFIX already holds. So a thinking prompt
# is C's prompt with SUFFIX cut back to THINK_SUFFIX, and nothing else changes.
THINK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
# Qwen3-4B model card, thinking mode: Temperature 0.6, TopP 0.95, TopK 20, MinP 0; "DO NOT use
# greedy decoding".
THINK_SAMPLING = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


def close_trace(gen: list[int], end_id: int, stop_ids: set[int], pad_id: int | None,
                close_ids: list[int]) -> tuple[list[int], bool]:
    """Cut one generated sequence to its reasoning block, ending in </think>.

    Kept up to and including the first `end_id` (</think>). A sequence that stops on another
    `stop_ids` token, or runs out of tokens, gets `close_ids` ("\\n</think>") appended instead.
    Padding (`pad_id`, which generate() adds after a finished sequence) is dropped.
    Returns (trace ids, closed by the model itself).
    """
    out = []
    for t in gen:
        if t == end_id:
            return out + [t], True
        if t in stop_ids or t == pad_id:
            break
        out.append(t)
    return out + close_ids, False


def think_score(rr: "Reranker", queries: list[str], docs: list[str], batch_size: int | None = None,
                max_think_tokens: int = 2048, seed: int = 0, show_progress: bool = False,
                log: list | None = None) -> np.ndarray:
    """s = z_yes - z_no after the model reasons about the pair first.

    1. Prompt: C's prompt with the think block left open (THINK_SUFFIX).
    2. Sample a reasoning trace with the model card's settings until </think>, at most
       max_think_tokens; close_trace closes a trace that hits the cap.
    3. Append "\\n\\n" (what the chat template puts after </think>) and score the next token exactly
       as C does, so the only difference from the same model's no-thinking score is the trace.
    `log`, if given, receives one dict per pair in input order: think_tokens, closed, trace.
    """
    torch = rr.torch
    tok = rr.tokenizer
    end_id = tok.convert_tokens_to_ids("</think>")
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    close_ids = tok.encode("\n</think>", add_special_tokens=False)
    after_ids = tok.encode("\n\n", add_special_tokens=False)
    suffix = tok.encode(THINK_SUFFIX, add_special_tokens=False)
    prompts = [rr.token_ids(q, d, suffix) for q, d in zip(queries, docs)]
    bs = batch_size or rr.cfg.batch_size
    order = np.argsort([len(x) for x in prompts], kind="stable")[::-1]
    out = np.empty(len(prompts), dtype=np.float64)
    info = [None] * len(prompts)
    torch.manual_seed(seed)
    it = range(0, len(prompts), bs)
    if show_progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="think", unit="batch")
    with torch.inference_mode():
        for start in it:
            idx = order[start:start + bs]
            batch = rr.collate([prompts[i] for i in idx])
            gen = rr.model.generate(**batch, max_new_tokens=max_think_tokens, eos_token_id=[end_id, *stop_ids],
                                    pad_token_id=tok.pad_token_id, **THINK_SAMPLING)
            gen = gen[:, batch["input_ids"].shape[1]:].tolist()
            finals = []
            for i, g in zip(idx, gen):
                trace, closed = close_trace(g, end_id, stop_ids, tok.pad_token_id, close_ids)
                finals.append(prompts[i] + trace + after_ids)
                info[i] = {"think_tokens": len(trace), "closed": closed,
                           "trace": tok.decode(trace, skip_special_tokens=False)}
            out[idx] = rr.score_inputs(rr.collate(finals)).cpu().numpy()
    if log is not None:
        log.extend(info)
    return out


def rerank_run(shortlist: pd.DataFrame, question_of: dict, text_of: dict, score_fn,
               depth: int = 100, top_k: int = 100, **score_kw) -> pd.DataFrame:
    """Rescore each question's top `depth` shortlist papers and re-sort them.

    shortlist: long table (query_id, rank, doc_id, score) from a retriever.
    question_of: {query id: question text}; text_of: {paper id: paper text}.
    score_fn(queries, docs, **score_kw) -> array of scores, e.g. Reranker.score.
    Returns a long table (query_id, rank, doc_id, score, first_rank), best first, where
    first_rank is the paper's rank in the shortlist. Equal scores keep the shortlist order
    (sort_run).
    """
    sl = shortlist[shortlist["rank"] <= depth].sort_values(["query_id", "rank"])
    # One score_fn call for every pair of every question, in shortlist order.
    scores = score_fn([question_of[q] for q in sl.query_id], [text_of[d] for d in sl.doc_id], **score_kw)
    df = pd.DataFrame({"query_id": sl.query_id.to_numpy(), "doc_id": sl.doc_id.to_numpy(),
                       "score": np.asarray(scores, dtype=np.float64), "first_rank": sl["rank"].to_numpy()})
    df = sort_run(df)
    df = df[df["rank"] <= top_k]
    return df[["query_id", "rank", "doc_id", "score", "first_rank"]].reset_index(drop=True)


def sort_run(df: pd.DataFrame) -> pd.DataFrame:
    """Order each question's papers by descending score and set `rank` (1 = best).

    Equal scores keep the shortlist order (`first_rank`). Reranker scores come from bf16 logits,
    so they move in steps of about 0.06 to 0.125 and 8% to 39% of neighbouring scores in a run tie; ordering
    ties by paper id, as before Nov 28, put arXiv ids before OpenAlex (oa_) and Semantic Scholar
    (s2_) ids, a bias unrelated to the paper (decision log, Nov 28).
    """
    # Sort key: question, then score descending (as -score), then shortlist rank ascending.
    df = df.assign(neg=-df.score).sort_values(["query_id", "neg", "first_rank"], kind="stable")
    df = df.drop(columns="neg").reset_index(drop=True)
    df["rank"] = df.groupby("query_id").cumcount() + 1
    return df


def labeled_pairs(table: pd.DataFrame, query_ids) -> pd.DataFrame:
    """Every (question, credited or rejected paper) pair: query_id, doc_id, label (1 or 0).

    These are scored separately from the shortlist so pairwise accuracy covers all labeled
    papers, not only those the retriever happened to shortlist.
    """
    rows = []
    for qid in query_ids:
        r = table.loc[qid]
        rows += [(qid, d, 1) for d in r.positives] + [(qid, d, 0) for d in r.negatives]
    return pd.DataFrame(rows, columns=["query_id", "doc_id", "label"])


METRIC_COLS = ["ndcg@20", "recall@5", "recall@20", "recall@100", "mrr", "pairwise_acc"]


def per_question(run_df: pd.DataFrame, pairs: pd.DataFrame, table: pd.DataFrame, qids) -> pd.DataFrame:
    """One row per question: ranking metrics from run_df plus pairwise accuracy from pair scores.

    run_df: long table (query_id, rank, doc_id, ...); pairs: (query_id, doc_id, label, score).
    Either may be empty: a question missing from run_df scores 0 (insight.metrics convention)
    and pairwise accuracy is NaN where a question has no scored pairs.
    """
    from insight import metrics, retrieve_bm25

    per_q = metrics.evaluate(retrieve_bm25.as_ranked_lists(run_df), table.positives.loc[list(qids)].to_dict())
    acc = {}
    for qid, g in pairs.groupby("query_id"):
        s = dict(zip(g.doc_id, g.score))
        acc[qid] = metrics.pairwise_accuracy(s, g.doc_id[g.label == 1], g.doc_id[g.label == 0])
    per_q["pairwise_acc"] = pd.Series(acc, dtype=float).reindex(per_q.index)
    per_q.insert(0, "kind", table.kind.loc[per_q.index])
    return per_q
