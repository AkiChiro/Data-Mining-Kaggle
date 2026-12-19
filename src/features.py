"""Feature construction. Every function is fit on the training part only."""
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

VENUES = ["cav", "iclp", "kr", "lics", "lpnmr"]


def norm_title(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def doi_type(s):
    if "semanticscholar" in s:
        return "s2"
    if s.startswith("10."):
        return "doi:" + s.split("/")[0]
    return "other"


def add_basic(df):
    df = df.copy()
    df["tnorm"] = df["title"].map(norm_title)
    df["n_auth"] = df["author_list"].map(len)
    df["has_auth"] = (df["n_auth"] > 0).astype(int)
    df["title_len"] = df["title"].str.split().map(len)
    df["doi_t"] = df["doi"].map(doi_type)
    df["is_s2"] = df["doi"].str.contains("semanticscholar").astype(int)
    df["auth_tokens"] = df["author_list"].map(
        lambda l: " ".join("A_" + re.sub(r"\W+", "_", a.lower()) for a in l))
    return df


class SparseBuilder:
    """Sparse design matrix: title word/char TF-IDF + venue/year/doi one-hot + author tokens."""

    def __init__(self, use_char=True, use_auth=True, auth_min_df=1, word_ngram=(1, 2)):
        self.use_char, self.use_auth = use_char, use_auth
        self.wv = TfidfVectorizer(ngram_range=word_ngram, min_df=2, sublinear_tf=True, stop_words="english")
        self.cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=30000)
        self.av = TfidfVectorizer(token_pattern=r"\S+", min_df=auth_min_df, lowercase=False, use_idf=False, norm=None, binary=True)
        self.oh = OneHotEncoder(handle_unknown="ignore")

    def _cat(self, df):
        return pd.DataFrame({"venue": df["venue"], "year": df["year"].astype(str),
                             "doi": df["doi_t"], "has_auth": df["has_auth"].astype(str)})

    def fit_transform(self, df):
        mats = [self.wv.fit_transform(df["tnorm"]), self.oh.fit_transform(self._cat(df))]
        if self.use_char:
            mats.append(self.cv.fit_transform(df["tnorm"]))
        if self.use_auth:
            mats.append(self.av.fit_transform(df["auth_tokens"]) * 0.5)
        return sp.hstack(mats).tocsr()

    def transform(self, df):
        mats = [self.wv.transform(df["tnorm"]), self.oh.transform(self._cat(df))]
        if self.use_char:
            mats.append(self.cv.transform(df["tnorm"]))
        if self.use_auth:
            mats.append(self.av.transform(df["auth_tokens"]) * 0.5)
        return sp.hstack(mats).tocsr()


def author_te(train_df, apply_df, target, prior_w=2.0, exclude_self=False):
    """Smoothed author target encoding. Returns DataFrame of aggregates for apply_df.
    If exclude_self, apply_df must be train_df and each paper's own label is removed."""
    glob = train_df[target].mean()
    sums, cnts = {}, {}
    for l, y in zip(train_df["author_list"], train_df[target]):
        for a in l:
            sums[a] = sums.get(a, 0.0) + y
            cnts[a] = cnts.get(a, 0) + 1
    rows = []
    ys = apply_df[target].values if exclude_self else None
    for i, l in enumerate(apply_df["author_list"]):
        vals, ns = [], []
        for a in l:
            s, c = sums.get(a, 0.0), cnts.get(a, 0)
            if exclude_self:
                s, c = s - ys[i], c - 1
            if c > 0:
                vals.append((s + prior_w * glob) / (c + prior_w))
                ns.append(c)
        if vals:
            rows.append((np.mean(vals), np.max(vals), np.min(vals), len(vals), np.sum(ns)))
        else:
            rows.append((glob, glob, glob, 0, 0))
    return pd.DataFrame(rows, columns=[f"te_{target}_mean", f"te_{target}_max", f"te_{target}_min",
                                       f"te_{target}_nknown", f"te_{target}_npapers"], index=apply_df.index)


class SparseBuilderX(SparseBuilder):
    """SparseBuilder + abstract TF-IDF + OpenAlex tag tokens + citation numerics."""

    def __init__(self, use_abs=True, use_tags=True, use_cites=True, abs_w=1.0, tag_w=0.5, **kw):
        super().__init__(**kw)
        self.use_abs, self.use_tags, self.use_cites = use_abs, use_tags, use_cites
        self.abs_w, self.tag_w = abs_w, tag_w
        self.abv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5, sublinear_tf=True,
                                   stop_words="english", max_features=40000)
        self.tgv = TfidfVectorizer(token_pattern=r"\S+", min_df=2, lowercase=False, sublinear_tf=True)

    def _num(self, df):
        X = np.c_[df["log_cites"], df["cites_per_year"], df["n_refs"], df["has_abs"], df["oa_matched"]]
        return sp.csr_matrix(X * 0.3)

    def fit_transform(self, df):
        mats = [super().fit_transform(df)]
        if self.use_abs: mats.append(self.abv.fit_transform(df["abstract"].map(norm_title)) * self.abs_w)
        if self.use_tags: mats.append(self.tgv.fit_transform(df["oa_tags"]) * self.tag_w)
        if self.use_cites:
            self.mu = self._num(df).toarray().mean(0); self.sd = self._num(df).toarray().std(0) + 1e-9
            mats.append(sp.csr_matrix((self._num(df).toarray() - self.mu) / self.sd * 0.3))
        return sp.hstack(mats).tocsr()

    def transform(self, df):
        mats = [super().transform(df)]
        if self.use_abs: mats.append(self.abv.transform(df["abstract"].map(norm_title)) * self.abs_w)
        if self.use_tags: mats.append(self.tgv.transform(df["oa_tags"]) * self.tag_w)
        if self.use_cites: mats.append(sp.csr_matrix((self._num(df).toarray() - self.mu) / self.sd * 0.3))
        return sp.hstack(mats).tocsr()
