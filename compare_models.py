"""
Compare embedding models WITHOUT clustering, using the gold sense labels.

Question answered: in which model's embedding space are usages of the same
sense close together and usages of different senses far apart? A model that
scores well here gives the clustering step an easier job.

Metrics (computed per lemma, then averaged over lemmas):
  1nn_acc      leave-one-out nearest-neighbour sense accuracy (cosine).
               For each usage, is its closest other usage of the same lemma
               labelled with the same sense? Chance level is shown as 1nn_chance.
  silhouette   silhouette score with the gold senses as clusters (cosine),
               -1 .. 1, higher = senses better separated.
  sep_gap      mean between-sense cosine distance - mean within-sense distance.
               > 0 means senses are separated; higher is better.

Results are also broken down by polysemy (2, 3-4, 5+ senses, matching the EDA)
and by how many usages the rarest sense has.

Usage
-----
    python compare_models.py --emb embeddings --out model_comparison.csv
    # or only some models / a sample of lemmas for speed:
    python compare_models.py --emb embeddings --models bert-base-uncased roberta-base --sample-lemmas 500
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_usages import load_embeddings  # noqa: E402


def lemma_metrics(X: np.ndarray, senses: np.ndarray) -> dict | None:
    """Metrics for one lemma. Needs >= 2 senses and >= 3 usages."""
    n = len(senses)
    labels, counts = np.unique(senses, return_counts=True)
    if len(labels) < 2 or n < 3:
        return None

    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    sim = Xn @ Xn.T
    dist = 1.0 - sim
    same = senses[:, None] == senses[None, :]
    off_diag = ~np.eye(n, dtype=bool)

    # 1-NN leave-one-out
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    nn = s.argmax(1)
    acc = float((senses[nn] == senses).mean())
    # chance: probability a random other usage has the same sense
    chance = float(((counts * (counts - 1)).sum()) / (n * (n - 1)))

    # silhouette (cosine), singleton senses get 0 as in sklearn
    sil = np.zeros(n)
    for i in range(n):
        own = same[i] & off_diag[i]
        if own.sum() == 0:
            continue
        a = dist[i, own].mean()
        b = min(dist[i, senses == lab].mean() for lab in labels if lab != senses[i])
        sil[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0

    within = dist[same & off_diag]
    between = dist[~same]
    gap = float(between.mean() - within.mean()) if len(within) else np.nan

    return {
        "n_usages": n,
        "n_senses": len(labels),
        "min_sense_count": int(counts.min()),
        "1nn_acc": acc,
        "1nn_chance": chance,
        "silhouette": float(sil.mean()),
        "sep_gap": gap,
    }


def polysemy_bin(k: int) -> str:
    return "2 senses" if k == 2 else "3-4 senses" if k <= 4 else "5+ senses"


def rarity_bin(c: int) -> str:
    return "rarest sense <5" if c < 5 else "rarest sense 5-19" if c < 20 else "rarest sense 20+"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--emb", required=True, help="folder given as --out to embed_usages.py")
    p.add_argument("--models", nargs="*", default=None, help="model sub-folders (default: all)")
    p.add_argument("--out", default="model_comparison.csv", help="per-lemma results CSV")
    p.add_argument("--sample-lemmas", type=int, default=None, help="random subset of lemmas")
    p.add_argument("--max-usages", type=int, default=2000,
                   help="subsample lemmas with more usages than this (keeps it fast)")
    p.add_argument("--only-found", action="store_true", help="drop usages where the target was not located")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    root = Path(args.emb)
    model_dirs = [root / m for m in args.models] if args.models else \
        sorted(d for d in root.iterdir() if (d / "index.csv").exists())
    if not model_dirs:
        sys.exit(f"No finished model folders in {root}")

    rng = np.random.default_rng(args.seed)
    lemma_subset = None
    rows = []
    for d in model_dirs:
        store = load_embeddings(d)
        idx = store.index
        if "sense" not in idx or idx["sense"].isna().all():
            sys.exit("index.csv has no sense labels; rerun embed_usages.py with --sense-col.")
        if args.only_found:
            idx = idx[idx.target_found]
        if lemma_subset is None:  # same lemmas for every model, so the comparison is fair
            lemmas = idx.lemma.unique()
            if args.sample_lemmas and args.sample_lemmas < len(lemmas):
                lemmas = rng.choice(lemmas, args.sample_lemmas, replace=False)
            lemma_subset = set(lemmas)
        idx = idx[idx.lemma.isin(lemma_subset)]

        print(f"[{d.name}] {idx.lemma.nunique():,} lemmas ...")
        for lemma, g in idx.groupby("lemma"):
            if len(g) > args.max_usages:
                g = g.sample(args.max_usages, random_state=args.seed)
            m = lemma_metrics(store.X[g.row_id.values].astype(np.float32), np.asarray(g.sense.astype(str).to_numpy(), dtype=object))
            if m:
                rows.append({"model": d.name, "lemma": lemma, **m})

    res = pd.DataFrame(rows)
    if res.empty:
        sys.exit("No lemma had at least 2 senses and 3 usages.")
    res["polysemy"] = res.n_senses.map(polysemy_bin)
    res["rarest_sense"] = res.min_sense_count.map(rarity_bin)
    res.to_csv(args.out, index=False)

    metrics = ["1nn_acc", "1nn_chance", "silhouette", "sep_gap"]
    pd.set_option("display.width", 140)
    print("\n=== Overall (mean over lemmas; higher is better, compare 1nn_acc with 1nn_chance) ===")
    print(res.groupby("model")[metrics].mean().round(3).sort_values("1nn_acc", ascending=False))
    for col in ["polysemy", "rarest_sense"]:
        print(f"\n=== 1-NN accuracy by {col} ===")
        print(res.pivot_table(index="model", columns=col, values="1nn_acc", aggfunc="mean").round(3))
    print(f"\nPer-lemma results -> {args.out}")


if __name__ == "__main__":
    main()
