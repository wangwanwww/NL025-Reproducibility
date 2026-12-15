# -*- coding: utf-8 -*-
"""Overlap probe v2: higher capacity (less regularization) + class weights + binary option."""
import json, re, math, hashlib, unicodedata, sys
from collections import Counter
import numpy as np

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
MEMD = BASE / "MEMD-ABSA/MEMD_ABSA_Dataset/Laptop"
ACOS = BASE / "ACOS/data/Laptop-ACOS"
D = 16384
LABELS = ["NEG", "NEU", "POS"]
L2I = {l: i for i, l in enumerate(LABELS)}


def norm(s):
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def tok(s):
    s = s.lower()
    s = re.sub(r"([.,!?;:()\[\]\"'])", r" \1 ", s)
    return [t for t in s.split() if t]


def load_memd(path):
    out = []
    for rec in json.load(open(path, encoding="utf-8")):
        for q in rec["quadruples"]:
            a = q["aspect"]
            term = " ".join(a["term"]) if a.get("from", -1) >= 0 else ""
            out.append({"text": rec["raw_words"], "tn": norm(rec["raw_words"]),
                        "aspect": term, "label": q["sentiment"]})
    return out


def load_acos(path):
    out = []
    for ln in open(path, encoding="utf-8").read().splitlines():
        parts = ln.split("\t")
        text = parts[0]
        toks = text.split()
        for q in parts[1:]:
            f = q.split()
            if len(f) < 4:
                continue
            a0, a1 = [int(x) for x in f[0].split(",")]
            term = " ".join(toks[a0:a1]) if a0 >= 0 else ""
            out.append({"text": text, "tn": norm(text), "aspect": term,
                        "label": {"0": "NEG", "1": "NEU", "2": "POS"}[f[2]]})
    return out


def grams(s):
    seq = tok(s["text"]) + ["[ASP]"] + tok(s["aspect"]) + ["[ASP]"] + tok(s["aspect"])
    g = list(seq)
    g += [seq[i] + "_" + seq[i + 1] for i in range(len(seq) - 1)]
    return g


def hid(g):
    return int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16) % D


def build(samples, idf=None):
    df = np.zeros(D)
    mats = []
    for s in samples:
        c = Counter(hid(g) for g in grams(s))
        mats.append(c)
        for i in c:
            df[i] += 1
    if idf is None:
        N = len(samples)
        idf = np.log((1 + N) / (1 + df)) + 1.0
    X = np.zeros((len(samples), D), dtype=np.float32)
    for r, c in enumerate(mats):
        for i, v in c.items():
            X[r, i] = (1 + math.log(v)) * idf[i]
        n = np.linalg.norm(X[r])
        if n:
            X[r] /= n
    return X, idf


def train(X, y, K, epochs=80, lr=0.5, bs=128, l2=0.0, cw=None):
    N = X.shape[0]
    W = np.zeros((D, K), dtype=np.float32)
    b = np.zeros(K, dtype=np.float32)
    rng = np.random.default_rng(42)
    if cw is None:
        cw = np.ones(K, dtype=np.float32)
    for _ in range(epochs):
        idx = rng.permutation(N)
        for st in range(0, N, bs):
            bi = idx[st:st + bs]
            logits = X[bi] @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=1, keepdims=True)
            Y = np.zeros_like(p)
            Y[np.arange(len(bi)), y[bi]] = 1
            gr = (p - Y) * cw[y[bi]][:, None] / len(bi)
            W -= lr * (X[bi].T @ gr + l2 * W)
            b -= lr * gr.sum(axis=0)
        lr *= 0.97
    return W, b


def prf(y, p, K):
    acc = float((y == p).mean())
    f1s = []
    for c in range(K):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        pre = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pre * rec / (pre + rec) if pre + rec else 0.0)
    return acc, float(np.mean(f1s)), f1s


def run(binary, tag):
    tr = load_memd(MEMD / "Train.json")
    te = load_acos(ACOS / "laptop_quad_test.tsv")
    ats = set(s["tn"] for s in te)
    ovt = set(s["tn"] for s in tr) & ats

    if binary:
        tr = [s for s in tr if s["label"] in ("NEG", "POS")]
        te = [s for s in te if s["label"] in ("NEG", "POS")]
        labs = ["NEG", "POS"]; m = {"NEG": 0, "POS": 1}
    else:
        labs = LABELS; m = L2I

    A = tr
    B = [s for s in tr if s["tn"] not in ats]
    XA, idf = build(A); XB, _ = build(B, idf)
    yA = np.array([m[s["label"]] for s in A]); yB = np.array([m[s["label"]] for s in B])
    K = len(labs)
    cw = np.array([len(yA) / (K * (yA == c).sum()) for c in range(K)], dtype=np.float32)
    WA, bA = train(XA, yA, K, cw=cw)
    WB, bB = train(XB, yB, K, cw=cw)

    XT, _ = build(te, idf); yT = np.array([m[s["label"]] for s in te])
    pA = (XT @ WA + bA).argmax(1); pB = (XT @ WB + bB).argmax(1)
    ov = np.array([s["tn"] in ovt for s in te])

    print("\n===== %s =====" % tag)
    print("train A/B: %d / %d ; test: %d (overlap %d, non-overlap %d); classes %s"
          % (len(A), len(B), len(te), ov.sum(), (~ov).sum(), labs))
    print("%-30s %7s %7s" % ("condition", "acc", "mF1"))
    for name, pred in [("A full", pA), ("B no-overlap", pB)]:
        for sub, mask in [("all", np.ones(len(te), bool)), ("overlap", ov), ("non-overlap", ~ov)]:
            acc, mf, f1s = prf(yT[mask], pred[mask], K)
            print("%-30s %7.4f %7.4f  %s" % (name + " / " + sub, acc, mf,
                  " ".join("%s=%.3f" % (labs[i], f1s[i]) for i in range(K))))


if __name__ == "__main__":
    run(False, "3-class NEG/NEU/POS")
    run(True, "binary NEG/POS")
