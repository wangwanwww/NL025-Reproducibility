# -*- coding: utf-8 -*-
"""Strict structure audit: missing fields, field counts, types, reversed ranges,
index bounds, sentiment labels, term consistency, and polarity conflicts.

Every malformed item is counted; nothing is silently skipped or defaulted to -1.
"""
import os, csv, json, re, unicodedata
from collections import Counter

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("AUDIT_OUT", ROOT / "generated")).expanduser()
OUT.mkdir(parents=True, exist_ok=True)


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def span(s0, s1, L, c):
    if s0 == -1 and s1 == -1:
        c["implicit"] += 1
        return False
    if (s0 == -1) != (s1 == -1):
        c["single_endpoint"] += 1
        return False
    if s0 < -1 or s1 < -1:
        c["negative_other"] += 1
        return False
    if s0 > s1:
        c["reverse_range"] += 1
        return False
    if s0 == s1:
        c["zero_len"] += 1
    if s0 < 0 or s1 > L or s0 >= L:
        c["out_of_range"] += 1
        return False
    return True


def load_acos(path, c):
    recs = []
    for line in open(path, encoding="utf-8").read().splitlines():
        parts = line.split("\t")
        if not parts or not parts[0].strip():
            c["missing_field"] += 1
            continue
        toks = parts[0].split()
        quads = []
        for q in parts[1:]:
            f = q.split()
            if len(f) != 4:
                c["field_count"] += 1
                continue
            try:
                a = [int(x) for x in f[0].split(",")]
                o = [int(x) for x in f[3].split(",")]
            except Exception:
                c["type_error"] += 1
                continue
            if len(a) != 2 or len(o) != 2:
                c["field_count"] += 1
                continue
            sent = f[2]
            if sent not in {"0", "1", "2"}:
                c["invalid_sent"] += 1
            quads.append((a[0], a[1], f[1], sent, o[0], o[1], None, None))
        recs.append({"tokens": toks, "quads": quads})
    return recs


def load_memd(path, c):
    recs = []
    data = json.load(open(path, encoding="utf-8"))
    for rec in data:
        if not isinstance(rec, dict) or "raw_words" not in rec or "quadruples" not in rec:
            c["missing_field"] += 1
            continue
        toks = rec["raw_words"].split()
        quads = []
        for q in rec["quadruples"]:
            if not isinstance(q, dict):
                c["missing_field"] += 1
                continue
            miss = [k for k in ("aspect", "opinion", "category", "sentiment") if k not in q]
            if miss:
                c["missing_field"] += len(miss)
                continue
            a, o = q["aspect"], q["opinion"]
            if not isinstance(a, dict) or not isinstance(o, dict):
                c["missing_field"] += 1
                continue
            if "from" not in a or "to" not in a or "from" not in o or "to" not in o:
                c["missing_field"] += 1
                continue
            try:
                a0, a1, o0, o1 = int(a["from"]), int(a["to"]), int(o["from"]), int(o["to"])
            except Exception:
                c["type_error"] += 1
                continue
            if not isinstance(q["sentiment"], str) or q["sentiment"] not in {"NEG", "NEU", "POS"}:
                c["invalid_sent"] += 1
            quads.append((a0, a1, q["category"], q["sentiment"], o0, o1, a.get("term"), o.get("term")))
        recs.append({"tokens": toks, "quads": quads})
    return recs


FILES = []
for s in ["train", "dev", "test"]:
    FILES.append(("ACOS", "Restaurant-ACOS", s,
                  os.path.join(BASE, "ACOS", "data", "Restaurant-ACOS", "rest16_quad_%s.tsv" % s)))
    FILES.append(("ACOS", "Laptop-ACOS", s,
                  os.path.join(BASE, "ACOS", "data", "Laptop-ACOS", "laptop_quad_%s.tsv" % s)))
for dom in ["Books", "Clothing", "Hotel", "Restaurant", "Laptop"]:
    for s in ["Train", "Dev", "Test"]:
        FILES.append(("MEMD-ABSA", dom, s,
                      os.path.join(BASE, "MEMD-ABSA", "MEMD_ABSA_Dataset", dom, s + ".json")))

rows = []
tot = Counter()
term_checks = 0
term_mismatch = 0
for bench, dom, split, path in FILES:
    c = Counter()
    recs = load_acos(path, c) if bench == "ACOS" else load_memd(path, c)
    for r in recs:
        L = len(r["tokens"])
        c["records"] += 1
        for a0, a1, cat, sent, o0, o1, aterm, oterm in r["quads"]:
            c["quads"] += 1
            if bench == "MEMD-ABSA":
                for (s0, s1, term) in [(a0, a1, aterm), (o0, o1, oterm)]:
                    if s0 >= 0 and s1 >= 0 and term is not None:
                        term_checks += 1
                        seg = " ".join(r["tokens"][s0:s1])
                        ts = " ".join(term) if isinstance(term, list) else str(term)
                        if ts != seg:
                            term_mismatch += 1
                            c["term_mismatch"] += 1
            span(a0, a1, L, c)
            span(o0, o1, L, c)
    groups = {}
    for r in recs:
        text = norm(" ".join(r["tokens"]))
        for a0, a1, cat, sent, o0, o1, aterm, oterm in r["quads"]:
            key = "[IMPLICIT]" if a0 < 0 else " ".join(r["tokens"][a0:a1])
            groups.setdefault((text, key.lower()), set()).add(str(sent))
    c["polarity_conflict_groups"] = sum(1 for v in groups.values() if len(v) > 1)
    rows.append([bench, dom, split, c["records"], c["quads"], c["missing_field"], c["field_count"],
                 c["type_error"], c["reverse_range"], c["single_endpoint"], c["negative_other"],
                 c["zero_len"], c["out_of_range"], c["invalid_sent"], c["term_mismatch"],
                 c["polarity_conflict_groups"]])
    for k, v in c.items():
        tot[k] += v

with open(os.path.join(OUT, "structure_check.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["基准", "领域", "划分", "记录数", "四元组数", "缺字段", "字段数异常", "类型异常",
                "反向区间", "单端点", "其他负索引", "零长度", "越界", "非法极性", "term不一致",
                "同输入极性冲突组"])
    w.writerows(rows)

with open(os.path.join(OUT, "structure_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["指标", "数值"])
    for k in ["records", "quads", "missing_field", "field_count", "type_error", "reverse_range",
              "single_endpoint", "negative_other", "zero_len", "out_of_range", "invalid_sent",
              "term_mismatch", "polarity_conflict_groups"]:
        w.writerow([k, tot[k]])
    w.writerow(["term_checks", term_checks])
    w.writerow(["term_mismatch_total", term_mismatch])

print("files", len(FILES), "term_checks", term_checks, "term_mismatch", term_mismatch)
print("summary", dict(tot))
