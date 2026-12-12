"""Evaluate word sense induction on contextual embeddings."""

import argparse
import json
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def read_sample(sample_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    vectors = np.load(sample_dir / "vectors.npy", allow_pickle=False)
    usages = pd.read_csv(sample_dir / "usages.csv", dtype={"lemma": str, "sense": str})
    if vectors.ndim != 2 or len(vectors) != len(usages) or len(usages) == 0:
        raise ValueError("Expected one embedding row per usage in a nonempty sample.")
    if not {"lemma", "sense"}.issubset(usages.columns) or usages[["lemma", "sense"]].isna().any().any():
        raise ValueError("usages.csv must have a lemma and a sense label for every row.")
    if not np.isfinite(vectors).all():
        raise ValueError("vectors.npy contains nonfinite values.")

    return vectors, usages


def read_embedding_directory(model_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Load the numbered vector files and match their rows to index.csv."""
    columns = ["row_id", "lemma", "sense", "period"]
    usages = pd.read_csv(
        model_dir / "index.csv", usecols=columns,
        dtype={"row_id": "int64", "lemma": str, "sense": str},
    ).sort_values("row_id", ignore_index=True)
    if usages.empty or usages.isna().any().any():
        raise ValueError("index.csv must contain row IDs, lemmas, senses and periods.")
    if not np.array_equal(usages["row_id"].to_numpy(), np.arange(len(usages))):
        raise ValueError("index.csv row IDs must cover every vector in order without gaps.")

    shards = sorted(model_dir.glob("emb_*.npy"))
    if not shards or any(path.name != f"emb_{i:05d}.npy" for i, path in enumerate(shards)):
        raise ValueError(f"Expected consecutive embedding shards in {model_dir}.")
    vectors = np.concatenate([
        np.load(path, mmap_mode="r", allow_pickle=False) for path in shards
    ])
    if vectors.ndim != 2 or len(vectors) != len(usages):
        raise ValueError("The embedding shards and index.csv have different row counts.")
    return vectors, usages


def evaluate_sample(sample_dir: Path) -> pd.DataFrame:
    """Run the baseline with the known number of senses per lemma."""
    vectors, usages = read_sample(sample_dir)
    normalized_vectors = normalize(vectors.astype(np.float32))
    summary = []
    for lemma, group in usages.groupby("lemma", sort=True):
        gold_senses = group["sense"]
        # Use gold labels to supply k for this baseline. Fit on embeddings only.
        n_senses = gold_senses.nunique()
        assignments = KMeans(n_clusters=n_senses, n_init=10, random_state=42).fit_predict(
            normalized_vectors[group.index.to_numpy()]
        )
        counts = np.bincount(assignments, minlength=n_senses)
        summary.append({
            "lemma": lemma,
            "n_usages": len(group),
            "n_gold_senses": n_senses,
            "cluster_sizes": json.dumps(counts.tolist()),
            "ari": adjusted_rand_score(gold_senses, assignments),
        })
    return pd.DataFrame(summary)


def choose_partition(
    vectors: np.ndarray, distances: np.ndarray, method: str, max_k: int,
    kmeans_estimator=KMeans,
) -> tuple[np.ndarray, float]:
    """Select a partition by silhouette, breaking ties toward fewer clusters."""
    ks = range(2, min(max_k, len(vectors) - 1, len(np.unique(vectors, axis=0))) + 1)
    if not ks:
        return np.zeros(len(vectors), dtype=int), np.nan
    if method == "ward":
        partitions = cut_tree(linkage(vectors, method="ward"), n_clusters=list(ks)).T
    else:
        partitions = (
            kmeans_estimator(n_clusters=k, n_init=10, random_state=42).fit_predict(vectors)
            for k in ks
        )
    candidates = []
    for k, labels in zip(ks, partitions):
        if np.unique(labels).size == k:
            score = silhouette_score(distances, labels, metric="precomputed")
            candidates.append((labels, score))
    if not candidates:
        raise ValueError(f"No valid partition for {method} with {len(vectors)} usages.")
    return max(candidates, key=lambda candidate: candidate[1])


def bcubed_f1(gold: np.ndarray, predicted: np.ndarray) -> float:
    """Average item-level precision and recall, then take the harmonic mean."""
    counts = contingency_matrix(gold, predicted).astype(float)
    total = counts.sum()
    precision = ((counts ** 2) / counts.sum(axis=0)).sum() / total
    recall = ((counts ** 2) / counts.sum(axis=1, keepdims=True)).sum() / total
    return float(2 * precision * recall / (precision + recall))


def sense_profiles(periods: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Get relative label frequencies from each period's observed usages."""
    counts = pd.crosstab(periods, labels, rownames=["period"], colnames=["label"])
    return counts.div(counts.sum(axis=1), axis=0)


def profile_rows(profile: pd.DataFrame, lemma: str, method: str) -> pd.DataFrame:
    return profile.stack().rename("proportion").reset_index().assign(lemma=lemma, method=method)


def evaluate_unsupervised(
    vectors: np.ndarray, usages: pd.DataFrame, max_k: int, limit_lemmas: int | None = None,
    kmeans_estimator=KMeans,
) -> dict[str, pd.DataFrame]:
    if "period" not in usages.columns or usages["period"].isna().any():
        raise ValueError("Every usage must have a historical period.")
    if limit_lemmas is not None:
        lemmas = usages["lemma"].unique()
        selected = np.random.default_rng(42).choice(
            lemmas, size=min(limit_lemmas, len(lemmas)), replace=False
        )
        usages = usages[usages["lemma"].isin(selected)]

    summary, profiles, changes = [], [], []
    groups = usages.groupby("lemma", sort=True)
    total = groups.ngroups
    show_each_lemma = limit_lemmas is not None
    print(f"Clustering {total:,} lemmas.", flush=True)
    for count, (lemma, group) in enumerate(groups, start=1):
        if show_each_lemma:
            started = perf_counter()
            print(f"Starting {count:,}/{total:,}: {lemma}", flush=True)
        word_vectors = normalize(vectors[group.index.to_numpy()].astype(np.float32))
        distances = pairwise_distances(word_vectors, metric="euclidean")
        periods = group["period"].to_numpy()
        gold = group["sense"].to_numpy()
        gold_profile = sense_profiles(periods, gold)
        profiles.append(profile_rows(gold_profile, lemma, "gold"))

        for method in ("kmeans", "ward"):
            labels, silhouette = choose_partition(
                word_vectors, distances, method, max_k, kmeans_estimator
            )
            counts = np.bincount(labels)
            summary.append({
                "lemma": lemma,
                "method": method,
                "n_usages": len(group),
                "n_gold_senses": group["sense"].nunique(),
                "selected_k": len(counts),
                "cluster_sizes": json.dumps(counts.tolist()),
                "silhouette": silhouette,
                "bcubed_f1": bcubed_f1(gold, labels),
                "ari": adjusted_rand_score(gold, labels),
            })

            predicted_profile = sense_profiles(periods, labels)
            profiles.append(profile_rows(predicted_profile, lemma, method))
            observed_periods = predicted_profile.index
            for start, end in zip(observed_periods[:-1], observed_periods[1:]):
                if end - start != 20:
                    continue
                changes.append({
                    "lemma": lemma,
                    "method": method,
                    "start_period": start,
                    "end_period": end,
                    # SciPy returns the square root of the divergence.
                    "predicted_jsd": jensenshannon(predicted_profile.loc[start], predicted_profile.loc[end], base=2) ** 2,
                    "gold_jsd": jensenshannon(gold_profile.loc[start], gold_profile.loc[end], base=2) ** 2,
                })
        if show_each_lemma:
            elapsed = perf_counter() - started
            print(f"Finished {count:,}/{total:,}: {lemma} ({elapsed:.1f} s)", flush=True)
        elif count % 25 == 0 or count == total:
            print(f"Finished {count:,}/{total:,} lemmas.", flush=True)

    change_table = pd.DataFrame(changes, columns=[
        "lemma", "method", "start_period", "end_period", "predicted_jsd", "gold_jsd",
    ])
    return {
        "summary": pd.DataFrame(summary),
        "profiles": pd.concat(profiles, ignore_index=True),
        "jsd": change_table,
    }


def calculate_spearman(change_table: pd.DataFrame) -> pd.DataFrame:
    correlations = []
    for (method, start, end), group in change_table.groupby(["method", "start_period", "end_period"]):
        predicted, gold = group["predicted_jsd"], group["gold_jsd"]
        rho = np.nan
        if predicted.nunique() > 1 and gold.nunique() > 1:
            rho = float(spearmanr(predicted, gold).statistic)
        correlations.append((method, start, end, len(group), rho))
    return pd.DataFrame(correlations, columns=[
        "method", "start_period", "end_period", "n_lemmas", "spearman_rho",
    ])


def evaluate_in_batches(vectors, usages, max_k, kmeans_estimator, checkpoint_dir, run_config):
    """Persist complete 25-lemma batches so interrupted runs can resume."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    lemmas = sorted(usages["lemma"].unique())
    tables = {"summary": [], "profiles": [], "jsd": []}
    batch_size = 25
    config = json.dumps(run_config, sort_keys=True)
    for start in range(0, len(lemmas), batch_size):
        end = min(start + batch_size, len(lemmas))
        path = checkpoint_dir / f"batch_{start // batch_size:04d}.zip"
        print(f"Lemmas {start + 1:,}–{end:,} of {len(lemmas):,}", flush=True)
        if path.is_file():
            with ZipFile(path) as archive:
                if archive.read("config.json").decode() != config:
                    raise ValueError(f"Checkpoint settings differ in {path}. Use a new checkpoint directory.")
                batch = {
                    name: pd.read_csv(
                        BytesIO(archive.read(f"{name}.csv")),
                        dtype={"lemma": str}, keep_default_na=False, na_values=[""],
                        float_precision="round_trip",
                    )
                    for name in tables
                }
            print(f"Resumed {path.name}", flush=True)
        else:
            batch = evaluate_unsupervised(
                vectors, usages[usages["lemma"].isin(lemmas[start:end])],
                max_k, kmeans_estimator=kmeans_estimator,
            )
            with NamedTemporaryFile(dir=checkpoint_dir, delete=False) as temp:
                temp_path = Path(temp.name)
            try:
                with ZipFile(temp_path, "w", compression=ZIP_DEFLATED) as archive:
                    archive.writestr("config.json", config)
                    for name, table in batch.items():
                        archive.writestr(f"{name}.csv", table.to_csv(index=False))
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)
            print(f"Saved checkpoint {path.name}", flush=True)
        for name, table in batch.items():
            tables[name].append(table)
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Sample folder or a model's embedding directory.")
    parser.add_argument("--out", type=Path, required=True, help="Path for the per-lemma summary CSV.")
    parser.add_argument("--unsupervised", action="store_true", help="Select k by silhouette and evaluate temporal change.")
    parser.add_argument("--max-k", type=int, default=10, help="Largest candidate k in unsupervised mode.")
    parser.add_argument("--limit-lemmas", type=int, help="Run on a reproducible subset of lemmas.")
    parser.add_argument("--gpu-kmeans", action="store_true", help="Use RAPIDS cuML for K-means.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Save and resume complete 25-lemma batches.")
    args = parser.parse_args()
    if args.max_k < 2:
        parser.error("--max-k must be at least 2")
    if args.limit_lemmas is not None and (args.limit_lemmas < 1 or not args.unsupervised):
        parser.error("--limit-lemmas must be positive and requires --unsupervised")
    if args.gpu_kmeans and not args.unsupervised:
        parser.error("--gpu-kmeans requires --unsupervised")
    if args.checkpoint_dir is not None and (not args.unsupervised or args.limit_lemmas is not None):
        parser.error("--checkpoint-dir requires a full unsupervised run")

    if args.unsupervised:
        kmeans_estimator = KMeans
        backend = "scikit-learn"
        if args.gpu_kmeans:
            from cuml import __version__ as cuml_version
            from cuml.cluster import KMeans as GpuKMeans

            backend = f"cuML {cuml_version}"
            print(f"K-means backend: {backend} (GPU)", flush=True)
            kmeans_estimator = partial(GpuKMeans, init="k-means++", output_type="numpy")

        if (args.input_dir / "index.csv").is_file():
            vectors, usages = read_embedding_directory(args.input_dir)
            inputs = [args.input_dir / "index.csv", *sorted(args.input_dir.glob("emb_*.npy"))]
        else:
            vectors, usages = read_sample(args.input_dir)
            inputs = [args.input_dir / "usages.csv", args.input_dir / "vectors.npy"]
        with threadpool_limits(limits=1):
            if args.checkpoint_dir is None:
                tables = evaluate_unsupervised(
                    vectors, usages, args.max_k, args.limit_lemmas, kmeans_estimator
                )
            else:
                run_config = {
                    "max_k": args.max_k, "kmeans": backend,
                    "inputs": [(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
                               for path in inputs],
                }
                tables = evaluate_in_batches(
                    vectors, usages, args.max_k, kmeans_estimator, args.checkpoint_dir, run_config
                )
        tables["spearman"] = calculate_spearman(tables["jsd"])
    else:
        tables = {"summary": evaluate_sample(args.input_dir)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = tables["summary"]
    preview = summary if len(summary) <= 20 else summary.head(10)
    print(preview.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    for name, table in tables.items():
        path = args.out if name == "summary" else args.out.with_name(f"{args.out.stem}_{name}.csv")
        table.to_csv(path, index=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
