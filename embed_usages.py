"""
Contextual embeddings for lexical semantic change detection (LSCD).

For every usage sentence, this script finds the target word, runs the sentence
through a pre-trained transformer, and keeps the vector of the target word
(averaged over its sub-word tokens and over the chosen layers). These vectors
are the features for the clustering step (diachronic word sense induction).

Output, per model, in <out_dir>/<model-name>/:
    index.csv        one row per usage, same order as the embeddings:
                     row_id, lemma, sense, period, target_start, target_end,
                     target_found, n_subwords
    emb_00000.npy    embedding shards (float16), rows in index order
    ...              (shards make long runs resumable: rerun the same command
                     and finished shards are skipped)
    config.json      the settings used

Usage
-----
    python embed_usages.py --data sentences.csv --out embeddings \
        --models bert-base-uncased xlm-roberta-base

    # optional column names, if auto-detection picks the wrong ones
    python embed_usages.py --data sentences.csv --out embeddings \
        --lemma-col lemma --text-col sentence --sense-col sense_id --period-col period

    # quick trial on a few lemmas before the full run
    python embed_usages.py --data sentences.csv --out emb_test --limit-lemmas 20

Loading for clustering
----------------------
    from embed_usages import load_embeddings
    store = load_embeddings("embeddings/bert-base-uncased")
    X, rows = store.for_lemma("plane")   # X: (n_usages, hidden), rows: DataFrame
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 1. Reading the data and finding the columns
# --------------------------------------------------------------------------

COLUMN_CANDIDATES = {
    "lemma": ["lemma", "target", "target_word", "targetword", "word"],
    "text": ["sentence", "text", "usage", "context", "example", "sentence_text"],
    "sense": ["sense_id", "sense", "gold_sense", "gold_sense_id", "sense_key", "label"],
    "period": ["period", "time_period", "decade", "year", "epoch", "time"],
    "pos": ["pos", "pos_tag", "part_of_speech"],
    "start": ["target_start", "start", "char_start", "offset_start", "begin", "start_offset"],
    "end": ["target_end", "end", "char_end", "offset_end", "end_offset"],
}


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV, TSV, JSON/JSONL or Parquet, chosen by file extension."""
    path = Path(path)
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


DATA_EXTS = (".csv", ".tsv", ".tab", ".jsonl", ".ndjson", ".json", ".parquet", ".pq",
             ".csv.gz", ".tsv.gz", ".jsonl.gz", ".json.gz")


def read_data(path: str | Path, limit_lemmas: int | None = None,
              lemma_col: str | None = None) -> pd.DataFrame:
    """
    Read one data file, or every data file inside a folder (searched recursively,
    e.g. the dataset's 'generated sentences' folder). Files are combined into one
    table; a 'source_file' column records where each row came from.
    """
    path = Path(path)
    if path.is_file():
        return read_table(path)
    if not path.is_dir():
        sys.exit(f"{path} does not exist.")
    files = sorted(f for f in path.rglob("*")
                   if f.is_file() and not f.name.startswith(".")
                   and "".join(f.suffixes).lower().endswith(DATA_EXTS))
    if not files:
        sys.exit(f"No csv/tsv/json/jsonl/parquet files found inside {path}.")
    print(f"Found {len(files):,} files in {path}"
          + (f" (trial: stopping once {limit_lemmas} lemmas are read)" if limit_lemmas else ""))
    parts, seen = [], set()
    t0 = time.time()
    for i, f in enumerate(files, 1):
        try:
            t = read_table(f)
        except Exception as e:  # skip unreadable side files (readme etc.), but say so
            print(f"   skipped {f.name}: {e}")
            continue
        t["source_file"] = str(f.relative_to(path))
        parts.append(t)
        if i % 200 == 0 or i == len(files):
            print(f"   read {i:,}/{len(files):,} files ({time.time() - t0:,.0f}s)", flush=True)
        if limit_lemmas:
            col = lemma_col or next((c for c in t.columns if c.lower() in COLUMN_CANDIDATES["lemma"]), None)
            if col is not None:
                seen.update(t[col].astype(str).unique())
            if len(seen) >= limit_lemmas:
                print(f"   read {i:,} files, enough for the trial.")
                break
    if not parts:
        sys.exit("None of the files could be read.")
    return pd.concat(parts, ignore_index=True)


def pick_column(df: pd.DataFrame, role: str, explicit: str | None, required: bool) -> str | None:
    """Use the column the user named, or the first matching candidate name."""
    if explicit:
        if explicit not in df.columns:
            sys.exit(f"Column '{explicit}' for {role} not found. Columns are: {list(df.columns)}")
        return explicit
    lowered = {c.lower(): c for c in df.columns}
    for cand in COLUMN_CANDIDATES[role]:
        if cand in lowered:
            return lowered[cand]
    if required:
        sys.exit(
            f"Could not find a column for '{role}'. Columns are: {list(df.columns)}. "
            f"Pass it with --{role}-col."
        )
    return None


# --------------------------------------------------------------------------
# 2. Finding the target word inside each sentence
# --------------------------------------------------------------------------

IRREGULAR = {
    # nouns
    "man": ["men"], "woman": ["women"], "child": ["children"], "mouse": ["mice"], "louse": ["lice"],
    "goose": ["geese"], "foot": ["feet"], "tooth": ["teeth"], "person": ["people"], "ox": ["oxen"],
    "die": ["dice"], "leaf": ["leaves"], "life": ["lives"], "knife": ["knives"], "wife": ["wives"],
    "half": ["halves"], "self": ["selves"], "wolf": ["wolves"], "calf": ["calves"], "loaf": ["loaves"],
    "crisis": ["crises"], "analysis": ["analyses"], "thesis": ["theses"], "basis": ["bases"],
    "datum": ["data"], "medium": ["media"], "criterion": ["criteria"], "phenomenon": ["phenomena"],
    "cactus": ["cacti"], "fungus": ["fungi"], "nucleus": ["nuclei"], "index": ["indices"],
    # verbs
    "be": ["am", "is", "are", "was", "were", "been", "being"], "have": ["has", "had", "having"],
    "do": ["does", "did", "done", "doing"], "go": ["goes", "went", "gone"], "get": ["got", "gotten"],
    "make": ["made"], "take": ["took", "taken"], "give": ["gave", "given"], "come": ["came"],
    "see": ["saw", "seen"], "know": ["knew", "known"], "think": ["thought"], "say": ["said"],
    "tell": ["told"], "find": ["found"], "leave": ["left"], "feel": ["felt"], "keep": ["kept"],
    "hold": ["held"], "stand": ["stood"], "understand": ["understood"], "bring": ["brought"],
    "buy": ["bought"], "catch": ["caught"], "teach": ["taught"], "fight": ["fought"],
    "seek": ["sought"], "run": ["ran"], "begin": ["began", "begun"], "drink": ["drank", "drunk"],
    "sing": ["sang", "sung"], "ring": ["rang", "rung"], "swim": ["swam", "swum"], "sink": ["sank", "sunk"],
    "write": ["wrote", "written"], "ride": ["rode", "ridden"], "rise": ["rose", "risen"],
    "drive": ["drove", "driven"], "strike": ["struck", "stricken"], "fly": ["flew", "flown"],
    "draw": ["drew", "drawn"], "grow": ["grew", "grown"], "throw": ["threw", "thrown"],
    "blow": ["blew", "blown"], "show": ["shown"], "fall": ["fell", "fallen"], "eat": ["ate", "eaten"],
    "break": ["broke", "broken"], "speak": ["spoke", "spoken"], "steal": ["stole", "stolen"],
    "choose": ["chose", "chosen"], "freeze": ["froze", "frozen"], "wake": ["woke", "woken"],
    "wear": ["wore", "worn"], "tear": ["tore", "torn"], "bear": ["bore", "borne", "born"],
    "swear": ["swore", "sworn"], "lie": ["lay", "lain", "lying"], "lay": ["laid"], "pay": ["paid"],
    "sell": ["sold"], "send": ["sent"], "spend": ["spent"], "build": ["built"], "lend": ["lent"],
    "bend": ["bent"], "lose": ["lost"], "shoot": ["shot"], "sit": ["sat"], "win": ["won"],
    "meet": ["met"], "lead": ["led"], "feed": ["fed"], "bleed": ["bled"], "flee": ["fled"],
    "hear": ["heard"], "mean": ["meant"], "deal": ["dealt"], "sleep": ["slept"], "sweep": ["swept"],
    "weep": ["wept"], "creep": ["crept"], "dig": ["dug"], "hang": ["hung"], "stick": ["stuck"],
    "strike": ["struck"], "spin": ["spun"], "shake": ["shook", "shaken"], "forget": ["forgot", "forgotten"],
    "hide": ["hid", "hidden"], "bite": ["bit", "bitten"], "slide": ["slid"], "shine": ["shone"],
    "light": ["lit"], "become": ["became"], "forgive": ["forgave", "forgiven"], "bind": ["bound"],
    "wind": ["wound"], "grind": ["ground"], "dive": ["dove"], "tread": ["trod", "trodden"],
    # adjectives
    "good": ["better", "best"], "bad": ["worse", "worst"], "far": ["farther", "further", "farthest", "furthest"],
}


def surface_forms(lemma: str) -> list[str]:
    """Likely inflected forms of an English lemma (regular morphology + common irregulars)."""
    w = lemma.strip().replace("_", " ")
    forms = {w, w + "s", w + "es", w + "ed", w + "d", w + "ing", w + "er", w + "est", w + "'s"}
    forms |= set(IRREGULAR.get(w.lower(), []))
    if len(w) > 2 and w.endswith("y") and w[-2] not in "aeiou":
        stem = w[:-1]
        forms |= {stem + "ies", stem + "ied", stem + "ier", stem + "iest"}
    if w.endswith("e"):
        forms |= {w[:-1] + "ing", w[:-1] + "ed"}
    if len(w) >= 3 and w[-1] not in "aeiouwxy" and w[-2] in "aeiou" and w[-3] not in "aeiou":
        forms |= {w + w[-1] + "ed", w + w[-1] + "ing", w + w[-1] + "er"}
    if w.endswith(("s", "x", "z", "ch", "sh")):
        forms.add(w + "es")
    if w.endswith("f"):
        forms.add(w[:-1] + "ves")
    if w.endswith("fe"):
        forms.add(w[:-2] + "ves")
    # longest first, so "planes" wins over "plane" at the same position
    return sorted(forms, key=len, reverse=True)


_pattern_cache: dict[str, tuple[re.Pattern, re.Pattern | None]] = {}


def _patterns(lemma: str) -> tuple[re.Pattern, re.Pattern | None]:
    if lemma not in _pattern_cache:
        forms = surface_forms(lemma)
        exact = re.compile(r"(?<!\w)(" + "|".join(re.escape(f) for f in forms) + r")(?!\w)", re.IGNORECASE)
        base = lemma.strip().replace("_", " ")
        prefix = None
        if len(base) >= 4 and " " not in base:
            stem = re.escape(base[: max(3, len(base) - 2)])
            prefix = re.compile(r"(?<!\w)" + stem + r"\w*", re.IGNORECASE)
        _pattern_cache[lemma] = (exact, prefix)
    return _pattern_cache[lemma]


def locate_target(sentence: str, lemma: str) -> tuple[int, int, bool]:
    """
    Character span (start, end) of the target word in the sentence.
    Tries exact inflected forms first, then a stem prefix (catches irregular
    or unusual forms such as 'flying' for 'fly'). Returns found=False if
    neither works; the caller then falls back to the whole sentence.
    """
    exact, prefix = _patterns(lemma)
    m = exact.search(sentence)
    if m is None and prefix is not None:
        m = prefix.search(sentence)
    if m is None:
        return 0, len(sentence), False
    return m.start(), m.end(), True


def crop_around(sentence: str, start: int, end: int, window: int) -> tuple[str, int, int]:
    """Keep at most `window` characters on each side of the target (for long sentences)."""
    if len(sentence) <= 2 * window + (end - start):
        return sentence, start, end
    left = max(0, start - window)
    right = min(len(sentence), end + window)
    return sentence[left:right], start - left, end - left


# --------------------------------------------------------------------------
# 3. The model: target-token embeddings
# --------------------------------------------------------------------------

def parse_layers(spec: str, n_layers: int) -> list[int]:
    """
    'last4' -> mean of the last 4 layers (a common choice in LSCD work)
    'last'  -> last layer only
    '8'     -> layer 8 ;  '9,10,11,12' -> mean of those layers
    Layer 0 is the input embeddings; 1..n_layers are the transformer layers.
    """
    spec = spec.strip().lower()
    if spec == "last":
        return [n_layers]
    m = re.fullmatch(r"last(\d+)", spec)
    if m:
        k = int(m.group(1))
        return list(range(n_layers - k + 1, n_layers + 1))
    layers = [int(x) for x in spec.split(",")]
    for layer in layers:
        if not 0 <= layer <= n_layers:
            sys.exit(f"Layer {layer} out of range 0..{n_layers}")
    return layers


class TargetEmbedder:
    def __init__(self, model_name: str, layers: str = "last4", device: str | None = None,
                 max_length: int = 256, fp16: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if not self.tokenizer.is_fast:
            sys.exit(f"{model_name} has no fast tokenizer; offsets are needed to find the target.")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        n_layers = self.model.config.num_hidden_layers
        self.layers = parse_layers(layers, n_layers)
        self.hidden_size = self.model.config.hidden_size
        self.max_length = max_length
        self.use_amp = fp16 and self.device == "cuda"

    def embed_batch(self, texts: list[str], spans: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (vectors [B, hidden] float32, n_subwords [B])."""
        torch = self.torch
        enc = self.tokenizer(texts, return_offsets_mapping=True, return_special_tokens_mask=True,
                             padding=True, truncation=True, max_length=self.max_length,
                             return_tensors="pt")
        offsets = enc.pop("offset_mapping")              # [B, T, 2]
        special = enc.pop("special_tokens_mask", None)
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad(), torch.autocast(device_type="cuda" if self.device == "cuda" else "cpu",
                                                enabled=self.use_amp):
            out = self.model(**enc, output_hidden_states=True)
        hidden = torch.stack([out.hidden_states[i] for i in self.layers]).mean(0).float()  # [B, T, H]

        starts = torch.tensor([s for s, _ in spans]).view(-1, 1)
        ends = torch.tensor([e for _, e in spans]).view(-1, 1)
        tok_s, tok_e = offsets[..., 0], offsets[..., 1]
        is_real = (tok_e > tok_s)                         # special / padding tokens have (0, 0)
        if special is not None:
            is_real &= special == 0
        in_target = is_real & (tok_s < ends) & (tok_e > starts)

        # fallback: if the target was cut off by truncation, average the whole sentence
        none_found = in_target.sum(1) == 0
        mask = torch.where(none_found.view(-1, 1), is_real, in_target).to(self.device)

        m = mask.unsqueeze(-1).float()
        vec = (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)
        n_sub = torch.where(none_found, torch.zeros_like(none_found, dtype=torch.long),
                            in_target.sum(1))
        return vec.cpu().numpy(), n_sub.numpy()

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Whole-text embeddings (mean over tokens, same layers). Use this for the
        sense definitions in the hypothesis-driven task, then compare with the
        usage vectors by cosine similarity.
        """
        vecs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            spans = [(0, len(t)) for t in chunk]
            v, _ = self.embed_batch(chunk, spans)
            vecs.append(v)
        return np.concatenate(vecs) if vecs else np.zeros((0, self.hidden_size), dtype=np.float32)


# --------------------------------------------------------------------------
# 4. Running over the dataset in resumable shards
# --------------------------------------------------------------------------

def slug(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name.split("/")[-1])


def build_index(df: pd.DataFrame, cols: dict, window: int) -> tuple[pd.DataFrame, list[str]]:
    texts, starts, ends, found = [], [], [], []
    use_offsets = cols["start"] is not None and cols["end"] is not None
    for i, row in enumerate(df.itertuples(index=False)):
        sentence = str(getattr(row, cols["text"]))
        lemma = str(getattr(row, cols["lemma"]))
        if use_offsets:
            s, e = int(getattr(row, cols["start"])), int(getattr(row, cols["end"]))
            ok = 0 <= s < e <= len(sentence)
            if not ok:
                s, e, ok = locate_target(sentence, lemma)
        else:
            s, e, ok = locate_target(sentence, lemma)
        text, s, e = crop_around(sentence, s, e, window)
        texts.append(text)
        starts.append(s)
        ends.append(e)
        found.append(ok)

    index = pd.DataFrame({
        "row_id": np.arange(len(df)),
        "lemma": df[cols["lemma"]].astype(str).values,
        "sense": df[cols["sense"]].values if cols["sense"] else None,
        "period": df[cols["period"]].values if cols["period"] else None,
        "pos": df[cols["pos"]].values if cols["pos"] else None,
        "target_start": starts,
        "target_end": ends,
        "target_found": found,
    })
    return index, texts


def run_model(model_name: str, index: pd.DataFrame, texts: list[str], out_root: Path, args) -> None:
    out_dir = out_root / slug(model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(index)
    n_shards = math.ceil(n / args.shard_size)
    todo = [k for k in range(n_shards) if not (out_dir / f"emb_{k:05d}.npy").exists()]
    if not todo:
        print(f"[{model_name}] all {n_shards} shards already done, skipping.")
        return

    print(f"\n[{model_name}] loading ...")
    embedder = TargetEmbedder(model_name, layers=args.layers, device=args.device,
                              max_length=args.max_length, fp16=not args.no_fp16)
    print(f"[{model_name}] device={embedder.device}  layers={embedder.layers}  "
          f"hidden={embedder.hidden_size}  shards to do: {len(todo)}/{n_shards}")

    n_sub_all = np.zeros(n, dtype=np.int16)
    sub_path = out_dir / "n_subwords.npy"
    if sub_path.exists():
        n_sub_all = np.load(sub_path)

    t0 = time.time()
    done_rows = 0
    for k in todo:
        lo, hi = k * args.shard_size, min(n, (k + 1) * args.shard_size)
        shard = np.zeros((hi - lo, embedder.hidden_size), dtype=np.float16)
        # sort by length inside the shard so batches need little padding
        order = sorted(range(lo, hi), key=lambda i: len(texts[i]))
        for b in range(0, len(order), args.batch_size):
            ids = order[b:b + args.batch_size]
            spans = [(int(index.target_start.iat[i]), int(index.target_end.iat[i])) for i in ids]
            vec, n_sub = embedder.embed_batch([texts[i] for i in ids], spans)
            rel = np.array(ids) - lo
            shard[rel] = vec.astype(np.float16)
            n_sub_all[np.array(ids)] = n_sub
        np.save(out_dir / f"emb_{k:05d}.npy", shard)
        np.save(sub_path, n_sub_all)
        done_rows += hi - lo
        rate = done_rows / max(time.time() - t0, 1e-9)
        left = sum(min(n, (j + 1) * args.shard_size) - j * args.shard_size for j in todo if j > k)
        print(f"  shard {k + 1}/{n_shards}: rows {lo}-{hi - 1}  "
              f"({rate:,.0f} usages/s, ~{left / max(rate, 1e-9) / 60:,.1f} min left)")

    idx = index.copy()
    idx["n_subwords"] = n_sub_all
    idx.to_csv(out_dir / "index.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps({
        "model": model_name, "layers": embedder.layers, "hidden_size": embedder.hidden_size,
        "max_length": args.max_length, "context_window_chars": args.window,
        "shard_size": args.shard_size, "n_usages": n, "n_shards": n_shards,
        "pooling": "mean over target sub-word tokens; whole sentence if target not located",
    }, indent=2))
    cut = int(((idx.n_subwords == 0) & idx.target_found).sum())
    if cut:
        print(f"[{model_name}] note: {cut:,} usages had the target cut off by --max-length; "
              f"they use the sentence average (n_subwords=0). Raise --max-length or lower --window.")
    print(f"[{model_name}] done -> {out_dir}")


# --------------------------------------------------------------------------
# 5. Loading the embeddings back for clustering
# --------------------------------------------------------------------------

@dataclass
class EmbeddingStore:
    index: pd.DataFrame
    X: np.ndarray

    def for_lemma(self, lemma: str, only_found: bool = False) -> tuple[np.ndarray, pd.DataFrame]:
        rows = self.index[self.index.lemma == lemma]
        if only_found:
            rows = rows[rows.target_found]
        return self.X[rows.row_id.values].astype(np.float32), rows.reset_index(drop=True)

    def lemmas(self) -> list[str]:
        return sorted(self.index.lemma.unique())


def load_embeddings(model_dir: str | Path) -> EmbeddingStore:
    model_dir = Path(model_dir)
    index = pd.read_csv(model_dir / "index.csv")
    shards = sorted(model_dir.glob("emb_*.npy"))
    X = np.concatenate([np.load(p) for p in shards])
    if len(X) != len(index):
        raise ValueError(f"{len(X)} embeddings but {len(index)} index rows; is a run unfinished?")
    return EmbeddingStore(index=index, X=X)


# --------------------------------------------------------------------------
# 6. Command line
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True,
                   help="sentence file, or a folder of them (csv, tsv, jsonl, json, parquet)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--models", nargs="+", default=["bert-base-uncased"],
                   help="Hugging Face model names, e.g. bert-base-uncased roberta-base xlm-roberta-base")
    p.add_argument("--layers", default="last4", help="'last4' (default), 'last', '8', or '9,10,11,12'")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=256, help="max sub-word tokens per sentence")
    p.add_argument("--window", type=int, default=600, help="chars kept on each side of the target")
    p.add_argument("--shard-size", type=int, default=20000, help="usages per saved shard")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (auto if omitted)")
    p.add_argument("--no-fp16", action="store_true", help="disable half precision on GPU")
    p.add_argument("--limit-lemmas", type=int, default=None, help="only the first N lemmas (for a trial run)")
    for role in ["lemma", "text", "sense", "period", "pos", "start", "end"]:
        p.add_argument(f"--{role}-col", default=None, help=f"column holding the {role}")
    args = p.parse_args(argv)

    df = read_data(args.data, args.limit_lemmas, args.lemma_col)
    cols = {
        "lemma": pick_column(df, "lemma", args.lemma_col, required=True),
        "text": pick_column(df, "text", args.text_col, required=True),
        "sense": pick_column(df, "sense", args.sense_col, required=False),
        "period": pick_column(df, "period", args.period_col, required=False),
        "pos": pick_column(df, "pos", args.pos_col, required=False),
        "start": pick_column(df, "start", args.start_col, required=False),
        "end": pick_column(df, "end", args.end_col, required=False),
    }
    print("Columns used:", {k: v for k, v in cols.items() if v})

    df = df.dropna(subset=[cols["lemma"], cols["text"]]).reset_index(drop=True)
    if args.limit_lemmas:
        keep = df[cols["lemma"]].astype(str).drop_duplicates().head(args.limit_lemmas)
        df = df[df[cols["lemma"]].astype(str).isin(set(keep))].reset_index(drop=True)
    print(f"{len(df):,} usages, {df[cols['lemma']].nunique():,} lemmas")

    index, texts = build_index(df, cols, args.window)
    miss = (~index.target_found).sum()
    print(f"Target located in {len(index) - miss:,} usages; not found in {miss:,} "
          f"({miss / max(len(index), 1):.2%}) -> those use the whole-sentence average.")
    if miss:
        ex = index[~index.target_found].head(5)
        for _, r in ex.iterrows():
            print(f"   e.g. lemma='{r.lemma}': {texts[r.row_id][:120]!r}")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for model_name in args.models:
        run_model(model_name, index, texts, out_root, args)


if __name__ == "__main__":
    main()
