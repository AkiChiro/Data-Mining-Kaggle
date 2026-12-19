"""Compute sentence embeddings for all papers with pretrained models (cited in README).
Usage: python src/embed.py <model_name> <field: title|title_abs> <out.npy> [prefix]"""
import sys, time; sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
from io_utils import load_train, load_test
from external import load_openalex, attach
torch.set_num_threads(2)
name, field, out = sys.argv[1], sys.argv[2], sys.argv[3]
prefix = sys.argv[4] if len(sys.argv) > 4 else ""  # e.g. "query: " for e5 models
oa = load_openalex("data/external/openalex.jsonl")
al = pd.concat([load_train("data/train.csv"), load_test("data/test.csv")], ignore_index=True)
al = attach(al, oa)
title = al.title.str.replace("&apos;", "'").str.strip()
if field == "title":
    texts = (prefix + title).tolist()
else:
    sep = " [SEP] " if "specter" in name.lower() else ". "
    texts = (title + sep + al.abstract.fillna("")).tolist()
m = SentenceTransformer(name, device="cpu")
m.max_seq_length = min(m.max_seq_length or 256, 256)
t = time.time()
E = m.encode(texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True)
np.save(out, {"id": al.id.values, "E": E.astype(np.float32)}, allow_pickle=True)
print(name, field, E.shape, f"{time.time()-t:.0f}s")
