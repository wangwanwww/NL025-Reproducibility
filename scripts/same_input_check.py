# -*- coding: utf-8 -*-
"""Check whether the same (text, aspect) input maps to different polarity labels."""
import json, re, unicodedata
from collections import defaultdict

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()


def norm(s):
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def key(s):
    asp = s["aspect"].strip().lower() if s["aspect"].strip() else "[implicit]"
    return (s["tn"], asp)


def load_memd(p):
    out = []
    for rec in json.load(open(p, encoding="utf-8")):
        for q in rec["quadruples"]:
            a = q["aspect"]
            term = " ".join(a["term"]) if a.get("from", -1) >= 0 else ""
            out.append({"tn": norm(rec["raw_words"]), "aspect": term, "label": q["sentiment"]})
    return out


def load_acos(p):
    out = []
    for ln in open(p, encoding="utf-8").read().splitlines():
        parts = ln.split("\t")
        text = parts[0]
        toks = text.split()
        for q in parts[1:]:
            f = q.split()
            if len(f) < 4:
                continue
            a0, a1 = [int(x) for x in f[0].split(",")]
            term = " ".join(toks[a0:a1]) if a0 >= 0 else ""
            out.append({"tn": norm(text), "aspect": term,
                        "label": {"0": "NEG", "1": "NEU", "2": "POS"}[f[2]]})
    return out


def report(name, samples):
    groups = defaultdict(list)
    for s in samples:
        groups[key(s)].append(s["label"])
    conflict = {k: v for k, v in groups.items() if len(set(v)) > 1}
    n_inst = sum(len(v) for v in conflict.values())
    print("%-22s inst=%d groups=%d conflict_groups=%d conflict_inst=%d" %
          (name, len(samples), len(groups), len(conflict), n_inst))


tr = load_memd(BASE / "MEMD-ABSA/MEMD_ABSA_Dataset/Laptop/Train.json")
te = load_acos(BASE / "ACOS/data/Laptop-ACOS/laptop_quad_test.tsv")
ats = set(s["tn"] for s in te)
ovt = set(s["tn"] for s in tr) & ats
A = tr
B = [s for s in tr if s["tn"] not in ats]
te_ov = [s for s in te if s["tn"] in ovt]
te_non = [s for s in te if s["tn"] not in ovt]

report("A train (full)", A)
report("B train (no overlap)", B)
report("test overlap", te_ov)
report("test non-overlap", te_non)
report("test all", te)
