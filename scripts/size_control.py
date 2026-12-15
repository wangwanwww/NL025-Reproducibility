# -*- coding: utf-8 -*-
"""Training-size control for the linear probe: A' = A randomly downsampled to |B|."""
import numpy as np
import run_overlap_experiment2 as m

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
MEMD = BASE / "MEMD-ABSA/MEMD_ABSA_Dataset/Laptop"
ACOS = BASE / "ACOS/data/Laptop-ACOS"

tr = m.load_memd(MEMD / "Train.json")
te = m.load_acos(ACOS / "laptop_quad_test.tsv")
ats = set(s["tn"] for s in te)
ovt = set(s["tn"] for s in tr) & ats
A = tr
B = [s for s in tr if s["tn"] not in ats]
rng = np.random.default_rng(42)
A2 = [A[i] for i in rng.choice(len(A), size=len(B), replace=False)]

ov = np.array([s["tn"] in ovt for s in te])
print("A", len(A), "A'", len(A2), "B", len(B), "overlap", ov.sum(), "non", (~ov).sum())

XA, idf = m.build(A)
XA2, _ = m.build(A2, idf)
XB, _ = m.build(B, idf)
yA = np.array([m.L2I[s["label"]] for s in A])
yA2 = np.array([m.L2I[s["label"]] for s in A2])
yB = np.array([m.L2I[s["label"]] for s in B])
yT = np.array([m.L2I[s["label"]] for s in te])
XT, _ = m.build(te, idf)


def cw(y):
    c = np.bincount(y, minlength=3).astype(np.float32)
    return (len(y) / (3 * np.maximum(c, 1))).astype(np.float32)


for tag, X, y in [("A", XA, yA), ("A'", XA2, yA2), ("B", XB, yB)]:
    W, b = m.train(X, y, 3, epochs=80, lr=0.5, bs=128, l2=0.0, cw=cw(y))
    p = (XT @ W + b).argmax(1)
    for sub, mask in [("all", np.ones(len(te), bool)), ("overlap", ov), ("non", ~ov)]:
        acc, mf, f1s = m.prf(yT[mask], p[mask], 3)
        print("%s %-8s acc %.4f mF1 %.4f  NEG %.3f NEU %.3f POS %.3f" %
              (tag, sub, acc, mf, f1s[0], f1s[1], f1s[2]))
