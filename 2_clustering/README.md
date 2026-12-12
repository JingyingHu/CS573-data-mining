# 2. Discovering Senses through Unsupervised Clustering

This folder contains the clustering component of the CS573 group project.
The experiment uses precomputed BERT usage embeddings and compares K-means with
Ward hierarchical clustering. The main entry point is
[`run_clustering.ipynb`](run_clustering.ipynb), documented with Markdown for the
complete pipeline; it calls [`cluster_usages.py`](cluster_usages.py).

## Files

```text
2_clustering/
  README.md
  environment.yml
  requirements.txt
  cluster_usages.py
  run_clustering.ipynb
  results/
    pilot/
      clustering_summary.csv
      clustering_summary_profiles.csv
      clustering_summary_jsd.csv
      clustering_summary_spearman.csv
    reference/
      gold_sense_groups.csv
      gold_sense_groups_with_baseline.csv
      single_cluster_baseline_per_lemma.csv
```

The hidden `.gitignore` keeps generated analysis files, caches, raw data and
embedding arrays out of Git. **The result CSVs listed above are tracked.**

## Included CSVs and their scope

| Folder / file | Scope and origin |
| --- | --- |
| `results/pilot/clustering_summary.csv` | Four-lemma unsupervised pilot: eight rows, one per lemma and method |
| `results/pilot/clustering_summary_profiles.csv` | Observed gold and predicted period profiles for those four lemmas |
| `results/pilot/clustering_summary_jsd.csv` | Predicted and gold adjacent-period JSD for those four lemmas |
| `results/pilot/clustering_summary_spearman.csv` | Eighteen pilot correlations: two methods across nine period pairs; each uses four lemmas |
| `results/reference/gold_sense_groups.csv` | Full-experiment group means and k=2 shares, transcribed from the supplied results and rounded to three decimals |
| `results/reference/gold_sense_groups_with_baseline.csv` | Supplied full-experiment group means plus the independently computed single-cluster baseline |
| `results/reference/single_cluster_baseline_per_lemma.csv` | Baseline scores for 2,344 lemmas, computed from the original gold-label counts |

The pilot demonstrates the pipeline and file formats; **it is not the full
benchmark evaluation**. The complete historical per-lemma K-means/Ward summary,
profile, JSD and Spearman output files were not available in the local project
and are not included. Group-level B³ F1 values cannot reconstruct those files
or the complete-benchmark semantic-change correlation curve.

The raw sentence data, BERT embedding arrays and BERT index are intentionally
not included. Dataset source: [A Synthetic Dataset for Lexical Semantic Change
Detection over Multiple Time Points](https://zenodo.org/records/21703081).

## Run the included CSV analysis in Google Colab

This workflow does **not** require BERT arrays or an index.

1. Open `run_clustering.ipynb` in Colab using a CPU runtime.
2. Opening a notebook from GitHub does not automatically copy its companion
   files into the runtime. Clone the repository in a new Colab cell first:

   ```python
   !git clone https://github.com/JingyingHu/CS573-data-mining.git /content/CS573-data-mining
   ```

   Alternatively, copy the whole group repository to Google Drive, set
   `USE_DRIVE = True` and set `PROJECT` to its `2_clustering` folder.
3. In Section 1, use `PROJECT = Path("/content/CS573-data-mining/2_clustering")`,
   `RESULT_SET = "pilot"` and `LOAD_EMBEDDINGS = False`.
4. If dependencies are missing, set `INSTALL_DEPENDENCIES = True` in Section 2.
5. Run the remaining cells. Embedding validation and clustering computation are
   skipped unless explicitly enabled. The notebook analyzes the pilot CSVs,
   verifies their Spearman values and separately displays the full-experiment
   reference group tables and baseline figure.

Generated tables and PNG/SVG figures go to `results/analysis/`, with pilot/full/
reference names that distinguish their source. This generated folder is ignored
by Git. Do not present the pilot's mean scores or correlations as full results.

## Environment

`requirements.txt` lists the Python packages for both clustering and analysis.
For local Jupyter, run from `2_clustering`:

```bash
conda env create -f environment.yml
conda activate cs573-clustering
jupyter lab
```

`environment.yml` suggests Python 3.12. These dependency files are not an exact
lock of the historical Colab session: its package versions were not saved with
the source. The notebook records the versions actually used in a new session.

## Recompute clustering with external BERT inputs

To rerun the experiment, obtain the BERT outputs from the embedding component.
Set `EMBEDDINGS` in the notebook to their directory:

```text
bert-base-uncased/
  index.csv
  emb_00000.npy
  emb_00001.npy
  ...
```

`index.csv` must contain `row_id`, `lemma`, `sense` and `period`. Consecutive
embedding shards must align with sorted row IDs. The full input has 672,120
usages across 2,344 lemmas; not every lemma appears in all ten periods.

1. Set `LOAD_EMBEDDINGS = True` and validate the inputs.
2. Set `RUN_PILOT = True` to run a new 20-lemma pilot. This can replace the
   bundled four-lemma pilot outputs, so retain a copy if needed.
3. Set `RUN_FULL = True` to compute the full experiment. This is a long CPU run
   and switches analysis to the generated `results/full/` files.
4. To analyze full per-lemma outputs supplied separately, place the four CSVs
   in `results/full/`, set `RESULT_SET = "full"` and leave the run flags False.
   The included per-lemma baseline supports analysis without loading an index
   when the same benchmark lemmas are used; sample and sense counts are checked.

Equivalent command, run from `2_clustering`:

```bash
python cluster_usages.py /path/to/bert-base-uncased --unsupervised --max-k 40 --out results/full/clustering_summary.csv
```

The script writes `clustering_summary.csv` and the corresponding `_profiles.csv`,
`_jsd.csv` and `_spearman.csv` files. They have the same schemas as the pilot.

## Method and evaluation

1. **Pool per lemma:** combine usage vectors across available periods, retaining
   one vector per usage. This creates shared cluster definitions across time.
2. **Normalize:** L2-normalize each vector and use Euclidean distances.
3. **Cluster:** compare scikit-learn K-means (`n_init=10`, `random_state=42`) with
   Ward agglomerative hierarchical clustering.
4. **Select k:** separately for each lemma and method, maximize Euclidean
   silhouette over k=2–40, subject to sample and distinct-vector counts. Gold
   labels are not used in fitting or k selection.
5. **Recover senses:** compute B³ F1 and adjusted Rand index per lemma, then
   average equally across lemmas. Group analysis uses the number of observed
   gold sense IDs, not predicted cluster counts or inventory folder names.
6. **Compare a baseline:** assigning all usages of a lemma to one cluster gives
   precision `P = sum(p_s**2)`, recall 1 and B³ F1 `2P/(1+P)`, where `p_s` is the
   gold sense proportion. Average these scores per lemma, then within groups.
7. **Track change:** calculate base-2 Jensen–Shannon divergence between adjacent
   20-year profiles, separately for predicted and gold distributions. The script
   squares SciPy's returned Jensen–Shannon distance to obtain the divergence.
8. **Rank change:** calculate Spearman rho across lemmas separately for each
   period pair. Each graph point is one correlation, not an average of word-level
   correlations. Constant inputs produce NaN.

The script retains an older sample mode that supplies the gold sense count to
K-means. That is not this experiment; the notebook uses `--unsupervised`.
The k=2–40 range describes the current code's new-run configuration; the bundled
historical pilot CSVs do not contain a complete run-settings record.

## Interpretation and verification

B³ F1 is not classification accuracy. An imbalanced sense distribution can make
its single-cluster baseline strong. Starting the search at two is a limitation
for one-sense lemmas. Pooling is retrospective analysis, not future forecasting.
A decline in Spearman rho means weaker ranking agreement, not less semantic
change. Merged/split senses are possible explanations for weak rho and require
word-level checking. Small method differences are descriptive; no significance
or repeated-seed study is included.

The clustering Python source is unchanged. Python/notebook syntax and CSV
consistency were checked; aggregation and baseline calculations were exercised
on the bundled pilot. The full clustering experiment was not rerun during
repository preparation.
