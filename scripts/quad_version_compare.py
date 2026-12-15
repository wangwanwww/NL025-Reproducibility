# -*- coding: utf-8 -*-
"""Compare ACOS vs MEMD-ABSA annotation versions for shared laptop texts."""
import os, csv, json, re, unicodedata
from collections import defaultdict

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("AUDIT_OUT", ROOT / "generated")).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
EQ = {"FANS_COOLING": "FANS&COOLING", "HARD_DISK": "HARD_DISC", "OUTOFSCOPE": "OUT_OF_SCOPE"}
SENT = {"0": "NEG", "1": "NEU", "2": "POS", "NEG": "NEG", "NEU": "NEU", "POS": "POS"}


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def canon_cat(c):
    return "#".join(EQ.get(p.strip().upper(), p.strip().upper()) for p in str(c).split("#"))


def acos(path):
    out = []
    for line in open(path, encoding="utf-8").read().splitlines():
        parts = line.split("\t")
        if not parts or not parts[0].strip():
            continue
        toks = parts[0]
        quads = []
        for q in parts[1:]:
            f = q.split()
            if len(f) < 4:
                continue
            a0, a1 = [int(x) for x in f[0].split(",")]
            o0, o1 = [int(x) for x in f[3].split(",")]
            quads.append((a0, a1, canon_cat(f[1]), SENT[f[2]], o0, o1))
        out.append((norm(toks), frozenset(quads)))
    return out


def memd(path):
    out = []
    for rec in json.load(open(path, encoding="utf-8")):
        quads = []
        for q in rec["quadruples"]:
            a, o = q["aspect"], q["opinion"]
            quads.append((a.get("from", -1), a.get("to", -1), canon_cat(q.get("category", "")),
                          SENT[q.get("sentiment", "")], o.get("from", -1), o.get("to", -1)))
        out.append((norm(rec["raw_words"]), frozenset(quads)))
    return out


A = defaultdict(set)
for s in ["train", "dev", "test"]:
    for t, qs in acos(os.path.join(BASE, "ACOS", "data", "Laptop-ACOS", "laptop_quad_%s.tsv" % s)):
        A[t].add(qs)
M = defaultdict(set)
for s in ["Train", "Dev", "Test"]:
    for t, qs in memd(os.path.join(BASE, "MEMD-ABSA", "MEMD_ABSA_Dataset", "Laptop", s + ".json")):
        M[t].add(qs)

shared = set(A) & set(M)
both_single_equal = 0
union_equal = 0
union_a_extra = 0
union_m_extra = 0
a_extra_total = 0
m_extra_total = 0
for t in shared:
    va, vm = A[t], M[t]
    if len(va) == 1 and len(vm) == 1 and next(iter(va)) == next(iter(vm)):
        both_single_equal += 1
    ua = frozenset().union(*va) if va else frozenset()
    um = frozenset().union(*vm) if vm else frozenset()
    if ua == um:
        union_equal += 1
    else:
        if ua - um:
            union_a_extra += 1
            a_extra_total += len(ua - um)
        if um - ua:
            union_m_extra += 1
            m_extra_total += len(um - ua)

with open(os.path.join(OUT, "quad_version_compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["指标", "数值"])
    w.writerow(["共有文本组", len(shared)])
    w.writerow(["单版本且逐项相同", both_single_equal])
    w.writerow(["并集相同", union_equal])
    w.writerow(["ACOS并集多出四元组的文本组", union_a_extra])
    w.writerow(["ACOS并集多出四元组总数", a_extra_total])
    w.writerow(["MEMD并集多出四元组的文本组", union_m_extra])
    w.writerow(["MEMD并集多出四元组总数", m_extra_total])

print("shared", len(shared), "single_equal", both_single_equal, "union_equal", union_equal,
      "acos_extra", union_a_extra, a_extra_total, "memd_extra", union_m_extra, m_extra_total)
