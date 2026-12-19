# CO3029 Data Mining – Kaggle "Assignment Data Mining - 261"

Team **SukaMura**: Đỗ Minh Huy, Nguyễn Nhật Quang. Final result: Private 0.64429 (rank 14/28), Public 0.66675.
Competition: https://www.kaggle.com/competitions/assignment-data-mining-261

The task is to recommend which of 596 logic / knowledge-representation papers one researcher should read, and in
what order. The score is the harmonic mean of Q (position-weighted relevance, gain (y−1)/4, weight 1/log2(r+1))
and R (recall of papers rated above 1). Papers with priority 0 are not recommended.

**Method (course technique: regression).** Each paper gets a predicted rating 1–5 from its title. Two model
families are averaged by rank, and only the top 55% of test papers get a positive priority:

| Family | Inputs | Model |
| --- | --- | --- |
| E (0.7 / 0.3) | 6 frozen sentence-transformer title embeddings + venue one-hot; sparse TF-IDF of title (word + char), venue, year, DOI type, authors, OpenAlex abstract / tags / citations | RBF kernel ridge (α 0.3, γ 1.0) per embedding, rank-averaged; Ridge (α 5) on the sparse matrix |
| FT | `"VENUE: title"` | 5 small encoders fine-tuned as regressors (mean pooling + linear head, MSE, 4 epochs) |

Final file L = 0.5 · rank(E) + 0.5 · rank(FT), top 55% recommended.

## Repository layout

| Path | Content |
| --- | --- |
| `src/io_utils.py` | Loaders. `test.csv` is **not quoted**: commas inside titles and author lists split fields, so each test row is parsed by anchoring on the rightmost `,<venue>,<year>,`. |
| `src/metric.py` | Exact re-implementation of the competition metric (ties by ascending id as text) and the pseudo-split simulator. |
| `src/cv.py` | Local validation (see below). |
| `src/features.py`, `src/external.py` | Sparse features; OpenAlex join. Every transformer is fit on the training part only. |
| `src/models.py`, `src/emb_models.py` | Ridge, logistic, LightGBM stack (with KMeans clusters), kernel ridge on embeddings. |
| `src/embed.py` | Title embeddings with sentence-transformers (normalized, no prefix, `&apos;` → `'`). |
| `src/finetune.py` | Fine-tuning a small encoder as a regressor (`cv` mode → out-of-fold, `full` mode → test). |
| `src/fetch_openalex.py` | OpenAlex lookup: DOI batches of 50, then exact / fuzzy title search (similarity ≥ 0.93, year ± 1). |
| `src/make_sub*.py` | The scripts that produced the submissions, day by day (write to `out/`). |
| `reproduce_final.py` | Rebuilds all 15 submitted files from cached predictions and compares them byte by byte. |
| `experiments/` | Every experiment in `docs/experiments_log.md`; `report_analysis.py` prints the numbers used in the report. |
| `submissions/` | The 15 files exactly as submitted to Kaggle. |
| `cache/` | Test predictions of every model (`test_scores_*.npy`, `ft/*_full_s*.npy`) and out-of-fold predictions used for CV (`ft/*_s0.npy`, `oof/`). |
| `data/external/openalex.jsonl` | Cached OpenAlex records (CC0). Kaggle CSVs go in `data/` (see `data/README.md`). |

## Environment

- Python 3.13, CPU only (2 cores, Intel Xeon 2.3 GHz), no GPU. Library versions in `requirements.txt`
  (numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.15.0,
  transformers 5.24.0, sentence-transformers 6.3.0).
- Internet access is needed once to download the pretrained models from Hugging Face (and for OpenAlex, only if
  the cache is rebuilt). No model needs `trust_remote_code`.

```
pip install -r requirements.txt
# put train.csv, test.csv, sample_submission.csv in data/
```

## Reproduce

All commands run from the repository root.

**1. Check the submitted files (about 5 seconds).**

```
python reproduce_final.py
```

Expected output ends with `15/15 files identical to the submitted ones`. The final, Private-scored files are
`day4_L…` (Kaggle submission 58972930), `day3_I…` (58920718) and `day5_N…` (59028564).

**2. Rebuild family E from scratch (about 3.5 minutes).**

```
python src/embed.py sentence-transformers/all-MiniLM-L6-v2 title cache/emb/minilm_title.npy
python src/embed.py sentence-transformers/all-MiniLM-L12-v2 title cache/emb/minilm12_title.npy
python src/embed.py sentence-transformers/paraphrase-MiniLM-L6-v2 title cache/emb/paraminilm_title.npy
python src/embed.py BAAI/bge-small-en-v1.5 title cache/emb/bgesmall_title.npy
python src/embed.py BAAI/bge-base-en-v1.5 title cache/emb/bgebase_title.npy
python src/embed.py intfloat/e5-base-v2 title cache/emb/e5base_title.npy
python src/make_sub_v3.py        # rewrites cache/test_scores_v3.npy and out/day1_E…
```

On the original machine this reproduced `cache/test_scores_v3.npy` exactly (max abs difference 0.0) and
`out/day1_E…` byte for byte. Files A–D come from `python src/make_sub.py` (ridge and LightGBM with seeds 0–2,
8 s) and `python src/make_sub_v2.py` (2 s, needs `cache/emb/minilm_title.npy`); both reproduced the submitted
files byte for byte.

**3. Rebuild family FT (about 1 hour on 2 CPU cores).**

```
for s in 0 1 2; do
  python src/finetune.py full BAAI/bge-small-en-v1.5               $s cache/ft/bgesmall_full_s$s.npy   4 4e-5
  python src/finetune.py full sentence-transformers/all-MiniLM-L12-v2 $s cache/ft/minilm12_full_s$s.npy 4 4e-5
  python src/finetune.py full intfloat/e5-small-v2                 $s cache/ft/e5small_full_s$s.npy    4 4e-5
  python src/finetune.py full sentence-transformers/all-MiniLM-L6-v2  $s cache/ft/minilm6_full_s$s.npy  4 5e-5
  python src/finetune.py full sentence-transformers/paraphrase-MiniLM-L6-v2 $s cache/ft/paraminilm_full_s$s.npy 4 5e-5
done
python reproduce_final.py
```

A full fit takes 260–290 s for a 12-layer model and 145–155 s for a 6-layer model. Training uses
`torch.manual_seed`, `numpy` and `random` seeds and 2 threads. Re-running the bge-small seed-0 full fit on the original machine gave exactly the cached predictions (max abs difference 0.0).

Note: `src/make_sub_v4.py` … `v7.py` average all seeds found in `cache/ft/`, which were added over several days.
`reproduce_final.py` lists the seeds each file used: files F–L used seeds 0–2 for bge-small and 0–1 for the other
models; files M–O used seeds 0–2 for all five.

## Local validation

- 5-fold `StratifiedGroupKFold`, stratified on venue × label, grouped by normalized title (duplicate titles stay
  in one fold). Cheap models use 3 fold seeds (0, 1, 2); fine-tuned models use seed 0 only.
- Scoring uses the competition metric, not RMSE: out-of-fold predictions of the non-ICLP training papers
  (the test set has no ICLP papers) are scored on 400–800 random pseudo-splits of 298 papers with the venue mix of
  half the test set (CAV 110, LICS 94, KR 75, LPNMR 19), and the fraction of recommended papers is tuned on the
  same splits.
- Noise: the standard deviation of F on one 298-paper split is about 0.021; the paired standard deviation of the
  difference between two models on the same split is about 0.007.

| Model | CV F | Public | Private |
| --- | --- | --- | --- |
| Random, recommend all | 0.478 | – | – |
| Venue mean | 0.515 | – | – |
| Ridge, file A | 0.5957 | 0.62958 | 0.61706 |
| Family E, file E | 0.6201 | 0.64871 | 0.63520 |
| 0.5 E + 0.5 FT, file L (1 fold seed) | 0.6279 | 0.66675 | 0.64429 |

`python experiments/report_analysis.py` prints the cutoff curve of file L (peak F 0.628 at 55%) and the error
analysis used in the report.

## External data and pretrained models

- OpenAlex (https://openalex.org, CC0): abstracts, topics, keywords, concepts, citation counts; 2,827 of 3,090
  papers matched. Test metadata (DOI, title) was used only to look up these public records; no labels or
  leaderboard feedback were used to infer labels.
- Hugging Face models: sentence-transformers/all-MiniLM-L6-v2, all-MiniLM-L12-v2, paraphrase-MiniLM-L6-v2;
  BAAI/bge-small-en-v1.5, BAAI/bge-base-en-v1.5; intfloat/e5-base-v2, intfloat/e5-small-v2. Also tested and not
  used in the final file: allenai-specter, bge-large-en-v1.5, mxbai-embed-large-v1, all-mpnet-base-v2,
  gte-base, multi-qa-MiniLM-L6-cos-v1.

## Limitations

- Fine-tuned models were validated with one fold seed, which over-rated the fine-tune-only file K.
- The final submissions were not selected by hand; Kaggle picked the three best Public files.
- HTML entities `&amp;` and `&quot;` are kept in all branches, and `&apos;` is kept in the sparse ridge.
- Exact fine-tuning results can vary slightly across hardware and library versions; the cached predictions make
  the submitted files reproducible regardless.
