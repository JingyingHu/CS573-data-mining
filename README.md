# My part: contextual embeddings + model comparison

## What's in this folder

| File | What it does |
|---|---|
| `run_my_part.ipynb` | Colab notebook. Runs everything, top to bottom. **Start here.** |
| `embed_usages.py` | Turns every sentence into a vector for the target word, for each model. |
| `compare_models.py` | Checks which model's vectors separate the gold senses best (no clustering). |
| `requirements.txt` | Libraries needed (Colab already has most of them). |

## Step by step

1. **Get the data.** From the dataset's Zenodo page (https://zenodo.org/records/21703081),
   download the generated-sentences data. **Keep it as a zip if you can** (faster to upload).
   Inside it are folders `1_senses` ... `36_senses` full of `.jsonl` files; don't change anything.
2. **Upload to Google Drive.** Create a folder `lsc_my_part` in *My Drive* and put in it:
   `embed_usages.py`, `compare_models.py`, and the dataset zip (or the whole sentences folder).
3. **Open the notebook.** Go to colab.research.google.com → *Upload* tab → choose
   `run_my_part.ipynb`.
4. **Turn on the GPU.** *Runtime → Change runtime type → T4 GPU → Save.*
5. **Run cells 1–5.** In cell 2, set `FOLDER` to your Drive folder and `DATA` to the zip
   (or folder) name. Cell 3 copies the data to Colab's fast disk (do this every new session).
   Cell 5 shows the column names.
6. **Run the trial (cells 6–7).** Your part works if:
   - the target was located in almost all sentences (under ~5% not found), and
   - `1nn_acc` is clearly higher than `1nn_chance`.
7. **Run the full job (cells 8–9).** If Colab disconnects, run cells 2 and 3 again, then cell 8;
   it resumes.
8. **Hand off.** Give your teammate the `embeddings` folder and the name of the best model.

## If something goes wrong

| Problem | Fix |
|---|---|
| A cell runs "forever" with no output | Cell 3 (copying a folder) can be silent for 10+ min; upload the zip instead. Other cells print progress. |
| `Could not find a column for 'text'` (or lemma/sense) | add `--text-col NAME` (or `--lemma-col`, `--sense-col`, `--period-col`) to the commands in cells 6 and 8 |
| many targets "not found" | look at the `e.g.` lines printed |
| `note: ... target cut off` with a big number | add `--max-length 512` |
| `CUDA out of memory` | add `--batch-size 16` |
| Very slow full run | check cell 1 shows a T4 GPU; on CPU it takes many hours |
| Colab disconnected | run cells 2 and 3, then the same cell again; finished chunks are skipped |
