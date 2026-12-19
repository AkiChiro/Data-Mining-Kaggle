"""Data loading.

train.csv is a well-formed quoted CSV.
test.csv is NOT quoted: commas inside titles and author lists split fields.
Each test row is therefore parsed with the anchor ",<venue>,<year>," where
venue is one of the five known venues; everything before it is the title,
the last field is the DOI/URL and the fields in between are authors.
"""
import re
import pandas as pd

VENUES = ("kr", "cav", "lics", "iclp", "lpnmr")
_ANCHOR = re.compile(r",(%s),(\d{4})," % "|".join(VENUES))


def split_authors(s):
    return [a.strip() for a in str(s).split(",") if a.strip()]


def load_train(path):
    df = pd.read_csv(path, keep_default_na=False)
    df["author_list"] = df["authors"].map(split_authors)
    df["year"] = df["year"].astype(int)
    return df


def load_test(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        header = fh.readline()
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            pid, rest = line.split(",", 1)
            m = list(_ANCHOR.finditer("," + rest))[-1]  # rightmost anchor
            title = ("," + rest)[1:m.start()]
            tail = ("," + rest)[m.end():]
            parts = tail.split(",")
            doi = parts[-1]
            authors = [a.strip() for a in parts[:-1] if a.strip()]
            rows.append({"id": int(pid), "title": title, "venue": m.group(1),
                         "year": int(m.group(2)), "authors": ", ".join(authors),
                         "doi": doi, "author_list": authors})
    return pd.DataFrame(rows)
