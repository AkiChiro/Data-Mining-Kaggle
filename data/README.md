# Data

Download `train.csv`, `test.csv` and `sample_submission.csv` from the
[competition Data tab](https://www.kaggle.com/competitions/assignment-data-mining-261/data)
and put them in this folder. They are not committed because the competition data is not ours to redistribute.

`external/openalex.jsonl` is committed: one OpenAlex record per matched paper (abstract, topics,
keywords, concepts, citation and reference counts), fetched on 24/11/2026 with
`python src/fetch_openalex.py data data/external/openalex.jsonl`. OpenAlex data is CC0.
