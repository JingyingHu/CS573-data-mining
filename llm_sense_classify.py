"""
LLM-based word sense / temporal usage classification for LSCD lemmas.

Reads sentence files (such as the dataset's .jsonl files), groups usages by lemma,
calls a Gemini model with structured JSON output, and appends resumable results
to a CSV file.
"""

from __future__ import annotations

import argparse
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from tqdm.auto import tqdm

COLUMN_CANDIDATES = {
    "lemma": ["lemma", "target", "target_word", "targetword", "word"],
    "text": ["sentence", "text", "usage", "context", "example", "sentence_text"],
    "sense": ["sense_id", "sense", "gold_sense", "gold_sense_id", "sense_key", "label"],
    "period": ["period", "time_period", "decade", "year", "epoch", "time"],
}

DATA_EXTS = (
    ".csv", ".tsv", ".tab", ".jsonl", ".ndjson", ".json", ".parquet", ".pq",
    ".csv.gz", ".tsv.gz", ".jsonl.gz", ".json.gz",
)


class UsageClassification(BaseModel):
    usage_idx: int = Field(description="0-based index of the usage within the lemma prompt.")
    pred_sense: str = Field(
        description="Concise sense label or sense ID assigned to this usage in context."
    )
    is_novel_or_shifted: bool = Field(
        description="True if the usage reflects a later/shifted/figurative sense relative to earlier usages."
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0."
    )


class LemmaClassificationResult(BaseModel):
    usages: List[UsageClassification]
    semantic_change_summary: str = Field(
        description="Brief 1-2 sentence summary of sense stability or shift across periods for this lemma."
    )


class RatePacer:
    """Thread-safe minimum spacing between API calls."""

    def __init__(self, min_interval_s: float = 4.2):
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self.min_interval_s
            else:
                sleep_for = 0.0
                self._next_allowed = now + self.min_interval_s
        if sleep_for > 0:
            time.sleep(sleep_for)


def _extract_retry_seconds(exc: Exception) -> Optional[float]:
    msg = str(exc)
    m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"'retryDelay':\s*'([0-9]+)s'", msg)
    if m2:
        return float(m2.group(1))
    return None


def read_table(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith((".parquet", ".pq")):
        return pd.read_parquet(path)
    if suffixes.endswith((".jsonl", ".jsonl.gz", ".ndjson")):
        return pd.read_json(path, lines=True)
    if suffixes.endswith((".json", ".json.gz")):
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    if suffixes.endswith((".tsv", ".tsv.gz", ".tab")):
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def pick_col(df: pd.DataFrame, role: str, explicit: Optional[str]) -> Optional[str]:
    if explicit and explicit in df.columns:
        return explicit
    lowered = {c.lower(): c for c in df.columns}
    for cand in COLUMN_CANDIDATES[role]:
        if cand in lowered:
            return lowered[cand]
    return None


def load_usages_df(
    data_path: Path,
    lemma_col: Optional[str] = None,
    text_col: Optional[str] = None,
    sense_col: Optional[str] = None,
    period_col: Optional[str] = None,
) -> pd.DataFrame:
    if data_path.is_file():
        files = [data_path]
    elif data_path.is_dir():
        files = sorted(
            f
            for f in data_path.rglob("*")
            if f.is_file()
            and not f.name.startswith(".")
            and "".join(f.suffixes).lower().endswith(DATA_EXTS)
        )
    else:
        raise FileNotFoundError(f"Path does not exist: {data_path}")

    frames = []
    for f in files:
        if f.stat().st_size == 0:
            continue
        try:
            df = read_table(f)
        except Exception as exc:
            print(f"Skipping {f.name}: {exc}")
            continue
        if df.empty:
            continue

        l_col = pick_col(df, "lemma", lemma_col)
        t_col = pick_col(df, "text", text_col)
        if not l_col or not t_col:
            continue

        s_col = pick_col(df, "sense", sense_col)
        p_col = pick_col(df, "period", period_col)

        sub = pd.DataFrame({
            "lemma": df[l_col].astype(str),
            "sentence": df[t_col].astype(str),
            "gold_sense": df[s_col].astype(str) if s_col else "",
            "period": df[p_col].astype(str) if p_col else "",
        })
        frames.append(sub)

    if not frames:
        raise RuntimeError(f"No readable usage rows found under {data_path}")

    out = pd.concat(frames, ignore_index=True)
    out = out[out["lemma"].str.strip().ne("") & out["sentence"].str.strip().ne("")].reset_index(
        drop=True
    )
    return out


def build_prompt(lemma: str, chunk_df: pd.DataFrame) -> str:
    lines = [
        f"Target lemma: '{lemma}'",
        "Classify each numbered usage sentence by its contextual word sense.",
        "If multiple usages share the same meaning, give them consistent sense labels.",
        "Also indicate whether a usage represents a shifted/later sense compared to earlier periods.",
        "",
        "Usages:",
    ]
    for idx, row in enumerate(chunk_df.itertuples(index=False)):
        period_tag = f" [period={row.period}]" if row.period else ""
        lines.append(f"{idx}{period_tag}: {row.sentence}")
    return "\n".join(lines)


def classify_lemma_chunk(
    client: genai.Client,
    model: str,
    lemma: str,
    chunk_idx: int,
    chunk_df: pd.DataFrame,
    pacer: Optional[RatePacer] = None,
    max_retries: int = 6,
) -> List[dict]:
    prompt = build_prompt(lemma, chunk_df)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=LemmaClassificationResult,
        temperature=0.0,
    )

    last_err = None
    for attempt in range(max_retries):
        try:
            if pacer is not None:
                pacer.wait()
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            parsed = LemmaClassificationResult.model_validate_json(resp.text)
            by_idx = {u.usage_idx: u for u in parsed.usages}

            rows_out = []
            for i, src_row in enumerate(chunk_df.itertuples(index=False)):
                u = by_idx.get(i)
                rows_out.append({
                    "lemma": lemma,
                    "chunk_idx": chunk_idx,
                    "usage_idx": i,
                    "period": src_row.period,
                    "gold_sense": src_row.gold_sense,
                    "sentence": src_row.sentence,
                    "pred_sense": u.pred_sense if u else "UNKNOWN",
                    "is_novel_or_shifted": bool(u.is_novel_or_shifted) if u else False,
                    "confidence": float(u.confidence) if u else 0.0,
                    "semantic_change_summary": parsed.semantic_change_summary,
                })
            return rows_out
        except Exception as exc:
            last_err = exc
            hint_s = _extract_retry_seconds(exc)
            if hint_s is not None:
                sleep_s = hint_s + 2.0
            else:
                sleep_s = min(90.0, (2 ** attempt) * 3.0)
            time.sleep(sleep_s)

    raise RuntimeError(
        f"Failed lemma='{lemma}' chunk={chunk_idx} after {max_retries} retries: {last_err}"
    )


def run_classification(
    data: str | Path,
    out_csv: str | Path,
    model: str = "gemini-3.5-flash-lite",
    max_usages_per_call: int = 50,
    max_workers: int = 2,
    min_interval_s: float = 4.2,
    limit_lemmas: Optional[int] = None,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_key:
        raise ValueError("Set GEMINI_API_KEY in the environment or pass api_key=...")

    client = genai.Client(api_key=resolved_key)
    pacer = RatePacer(min_interval_s=min_interval_s)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    csv_lock = threading.Lock()

    df = load_usages_df(Path(data))
    all_lemmas = sorted(df["lemma"].unique())
    if limit_lemmas is not None:
        all_lemmas = all_lemmas[:limit_lemmas]

    done_lemmas = set()
    if out_path.exists():
        existing = pd.read_csv(out_path)
        if "lemma" in existing.columns:
            done_lemmas = set(existing["lemma"].astype(str).unique())
        print(f"Resuming: {len(done_lemmas)} lemmas already in {out_path}")

    todo_lemmas = [l for l in all_lemmas if l not in done_lemmas]
    print(f"Total target lemmas: {len(all_lemmas)} | Remaining: {len(todo_lemmas)}")

    tasks = []
    for lemma in todo_lemmas:
        ldf = df[df["lemma"] == lemma].reset_index(drop=True)
        for c_idx, start in enumerate(range(0, len(ldf), max_usages_per_call)):
            tasks.append((lemma, c_idx, ldf.iloc[start : start + max_usages_per_call]))

    if not tasks:
        return pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                classify_lemma_chunk, client, model, lemma, c_idx, chunk_df, pacer
            ): (lemma, c_idx)
            for lemma, c_idx, chunk_df in tasks
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="LLM calls", unit="call"):
            lemma, c_idx = futures[fut]
            try:
                rows_out = fut.result()
            except Exception as exc:
                tqdm.write(f"Error on {lemma} (chunk {c_idx}): {exc}")
                continue

            chunk_out_df = pd.DataFrame(rows_out)
            with csv_lock:
                write_header = not out_path.exists()
                chunk_out_df.to_csv(out_path, mode="a", header=write_header, index=False)

    elapsed = time.time() - t0
    print(f"Finished {len(futures)} API calls in {elapsed:.1f}s ({elapsed / 60:.2f} min).")
    return pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()


def main():
    p = argparse.ArgumentParser(description="Classify LSCD lemma usages using Gemini.")
    p.add_argument("--data", required=True, help="Path to data directory or file.")
    p.add_argument("--out", required=True, help="Output CSV path.")
    p.add_argument("--model", default="gemini-3.5-flash-lite", help="Gemini model ID.")
    p.add_argument("--max-usages-per-call", type=int, default=50)
    p.add_argument("--max-workers", type=int, default=2)
    p.add_argument("--min-interval-s", type=float, default=4.2)
    p.add_argument("--limit-lemmas", type=int, default=None)
    args = p.parse_args()

    run_classification(
        data=args.data,
        out_csv=args.out,
        model=args.model,
        max_usages_per_call=args.max_usages_per_call,
        max_workers=args.max_workers,
        min_interval_s=args.min_interval_s,
        limit_lemmas=args.limit_lemmas,
    )
