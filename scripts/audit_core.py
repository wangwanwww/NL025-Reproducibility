# -*- coding: utf-8 -*-
"""Core audit program: file counts, implicit markers, duplicates, cross-split and
cross-benchmark text overlap, shared-text split combinations, category mapping.

The CSV file numbers are historical identifiers, not manuscript table numbers.
"""
import os, csv, json, re, unicodedata
from collections import defaultdict, Counter

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("AUDIT_OUT", ROOT / "generated")).expanduser()
OUT.mkdir(parents=True, exist_ok=True)

SENT = {"0": "NEG", "1": "NEU", "2": "POS", "NEG": "NEG", "NEU": "NEU", "POS": "POS"}
EQ = {"FANS_COOLING": "FANS&COOLING", "HARD_DISK": "HARD_DISC", "OUTOFSCOPE": "OUT_OF_SCOPE"}


def norm(s):
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def load_acos(path):
    recs = []
    for line in open(path, encoding="utf-8").read().splitlines():
        parts = line.split("\t")
        if not parts or not parts[0].strip():
            continue
        text = parts[0]
        quads = []
        for q in parts[1:]:
            f = q.split()
            if len(f) < 4:
                continue
            a0, a1 = [int(x) for x in f[0].split(",")]
            o0, o1 = [int(x) for x in f[3].split(",")]
            quads.append((a0, a1, f[1], SENT[f[2]], o0, o1))
        recs.append({"text": text, "tn": norm(text), "quads": quads})
    return recs


def load_memd(path):
    recs = []
    for rec in json.load(open(path, encoding="utf-8")):
        text = rec["raw_words"]
        quads = []
        for q in rec["quadruples"]:
            a, o = q["aspect"], q["opinion"]
            quads.append((a.get("from", -1), a.get("to", -1), q["category"],
                          SENT[q["sentiment"]], o.get("from", -1), o.get("to", -1)))
        recs.append({"text": text, "tn": norm(text), "quads": quads})
    return recs


def canon_cat(c):
    # category strings look like ENTITY#ATTRIBUTE; mapping keys are components
    parts = [p.strip().upper() for p in str(c).split("#")]
    return "#".join(EQ.get(p, p) for p in parts)


ACOS = {
    "Restaurant-ACOS": {
        s: load_acos(os.path.join(BASE, "ACOS", "data", "Restaurant-ACOS", "rest16_quad_%s.tsv" % s))
        for s in ["train", "dev", "test"]},
    "Laptop-ACOS": {
        s: load_acos(os.path.join(BASE, "ACOS", "data", "Laptop-ACOS", "laptop_quad_%s.tsv" % s))
        for s in ["train", "dev", "test"]},
}
MEMD = {}
for dom in ["Books", "Clothing", "Hotel", "Restaurant", "Laptop"]:
    MEMD[dom] = {s: load_memd(os.path.join(BASE, "MEMD-ABSA", "MEMD_ABSA_Dataset", dom, s + ".json"))
                 for s in ["Train", "Dev", "Test"]}

# Output 2: records / quad entries / dedup quads
rows = []
for name, splits in [("Restaurant-ACOS", ACOS["Restaurant-ACOS"]), ("Laptop-ACOS", ACOS["Laptop-ACOS"])]:
    recs = [r for s in splits.values() for r in s]
    rows.append([name, len(recs), sum(len(r["quads"]) for r in recs),
                 sum(len(set(r["quads"])) for r in recs)])
for dom, splits in MEMD.items():
    recs = [r for s in splits.values() for r in s]
    rows.append(["MEMD-ABSA-" + dom, len(recs), sum(len(r["quads"]) for r in recs),
                 sum(len(set(r["quads"])) for r in recs)])
with open(os.path.join(OUT, "table2_file_counts.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["数据", "文件记录数", "四元组条目数", "记录内去重四元组数"])
    w.writerows(rows)
print("table2", rows)

# Output 3: implicit markers
rows = []
for name, splits in list(ACOS.items()) + [("MEMD-ABSA-" + d, s) for d, s in MEMD.items()]:
    for split, recs in splits.items():
        ia = sum(1 for r in recs if any(q[0] == -1 and q[1] == -1 for q in r["quads"]))
        io = sum(1 for r in recs if any(q[4] == -1 and q[5] == -1 for q in r["quads"]))
        anyi = sum(1 for r in recs if any((q[0] == -1 and q[1] == -1) or (q[4] == -1 and q[5] == -1)
                                          for q in r["quads"]))
        rows.append([name, split, len(recs), ia, io, anyi, round(anyi / len(recs) * 100, 2) if recs else 0])
with open(os.path.join(OUT, "table3_implicit.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["基准", "划分", "记录数", "含隐式方面", "含隐式观点", "至少含一项", "比例%"])
    w.writerows(rows)
print("table3 rows", len(rows))

# Output 4: duplicates and cross-split text overlap
rows = []
for name, splits in list(ACOS.items()) + [("MEMD-ABSA-" + d, s) for d, s in MEMD.items()]:
    allrecs = [r for s in splits.values() for r in s]
    seen = set()
    extra_rec = 0
    for r in allrecs:
        key = (r["tn"], frozenset(r["quads"]))
        if key in seen:
            extra_rec += 1
        seen.add(key)
    text_count = Counter(r["tn"] for r in allrecs)
    dup_text_groups = sum(1 for v in text_count.values() if v > 1)
    extra_text_rec = sum(v - 1 for v in text_count.values() if v > 1)
    vers = defaultdict(set)
    for r in allrecs:
        vers[r["tn"]].add(frozenset(r["quads"]))
    multi = sum(1 for v in vers.values() if len(v) > 1)
    dup_quad = sum(len(r["quads"]) - len(set(r["quads"])) for r in allrecs)
    sets = {s: set(r["tn"] for r in recs) for s, recs in splits.items()}
    names = list(sets)
    overlaps = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n = len(sets[names[i]] & sets[names[j]])
            if n:
                overlaps.append("%s-%s:%d" % (names[i], names[j], n))
    rows.append([name, extra_rec, "%d(%d)" % (dup_text_groups, extra_text_rec), multi, dup_quad,
                 ";".join(overlaps) if overlaps else "0"])
with open(os.path.join(OUT, "table4_duplicates_overlap.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["数据", "完全重复记录额外条数", "重复文本组数(额外记录数)", "含多套四元组文本组数",
                "记录内重复四元组额外条目", "划分间共有文本组"])
    w.writerows(rows)
print("table4 rows", len(rows))

# Output 5: cross-benchmark overlap (Restaurant, Laptop)
rows = []
for dom_a, dom_m in [("Restaurant-ACOS", "Restaurant"), ("Laptop-ACOS", "Laptop")]:
    A = set(r["tn"] for s in ACOS[dom_a].values() for r in s)
    M = set(r["tn"] for s in MEMD[dom_m].values() for r in s)
    inter = A & M
    rows.append([dom_m, len(A), len(M), len(inter), round(len(inter) / len(A) * 100, 2) if A else 0,
                 round(len(inter) / len(M) * 100, 2) if M else 0,
                 round(len(inter) / len(A | M) * 100, 2) if (A | M) else 0])
with open(os.path.join(OUT, "table5_cross_benchmark.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["领域", "ACOS唯一文本组", "MEMD唯一文本组", "原文相同", "交集/ACOS%", "交集/MEMD%", "Jaccard%"])
    w.writerows(rows)
print("table5", rows)

# Output 6: split combinations of shared laptop texts
def split_map(splits):
    d = defaultdict(set)
    for s, recs in splits.items():
        for r in recs:
            d[r["tn"]].add(s)
    return d


a_splits = split_map(ACOS["Laptop-ACOS"])
m_splits = split_map(MEMD["Laptop"])
shared = set(a_splits) & set(m_splits)
A_ROWS = [("仅训练集", {"train"}), ("仅验证集", {"dev"}), ("仅测试集", {"test"}),
          ("训练集和验证集", {"train", "dev"}), ("训练集和测试集", {"train", "test"})]
M_COLS = [("MEMD-ABSA训练集", {"Train"}), ("MEMD-ABSA验证集", {"Dev"}),
          ("MEMD-ABSA训练集和验证集", {"Train", "Dev"})]
mat = []
for label, aset in A_ROWS:
    row = [label]
    tot = 0
    for _, mset in M_COLS:
        n = sum(1 for t in shared if a_splits[t] == aset and m_splits[t] == mset)
        row.append(n)
        tot += n
    row.append(tot)
    mat.append(row)
with open(os.path.join(OUT, "table6_shared_split_combinations.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["ACOS中的划分"] + [c[0] for c in M_COLS] + ["合计"])
    w.writerows(mat)
print("table6", mat)

# Category mapping and statistics
rows = []
for name, splits in list(ACOS.items()) + [("MEMD-ABSA-" + d, s) for d, s in MEMD.items()]:
    cats = [q[2] for s in splits.values() for r in s for q in r["quads"]]
    normed = [c.strip().upper() for c in cats]
    canon = [canon_cat(c) for c in cats]
    rows.append([name, len(set(cats)), len(set(normed)), len(set(canon))])
with open(os.path.join(OUT, "category_stats.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["数据", "原始类别写法数", "统一大写后", "按等价规则归一后"])
    w.writerows(rows)

with open(os.path.join(OUT, "category_mapping.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["原始写法", "归一写法", "规则"])
    w.writerow(["FANS_COOLING", "FANS&COOLING", "等价写法"])
    w.writerow(["HARD_DISK", "HARD_DISC", "等价写法"])
    w.writerow(["OUTOFSCOPE", "OUT_OF_SCOPE", "等价写法"])
    w.writerow(["其余类别", "大写形式", "仅统一字母大小写"])

# Output 3 aggregated by dataset
from collections import OrderedDict
agg = OrderedDict()
with open(os.path.join(OUT, "table3_implicit.csv"), encoding="utf-8-sig") as f:
    r3 = list(csv.DictReader(f))
for r in r3:
    name = r["基准"]
    if name not in agg:
        agg[name] = [0, 0, 0, 0]
    agg[name][0] += int(r["记录数"])
    agg[name][1] += int(r["含隐式方面"])
    agg[name][2] += int(r["含隐式观点"])
    agg[name][3] += int(r["至少含一项"])
with open(os.path.join(OUT, "table3_by_dataset.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["基准", "记录数", "含隐式方面", "含隐式观点", "至少含一项", "比例%", "完全显式"])
    for name, v in agg.items():
        w.writerow([name, v[0], v[1], v[2], v[3], round(v[3] / v[0] * 100, 2), v[0] - v[3]])

# Category comparison for the laptop domain
a_cats = set(q[2].strip().upper() for s in ACOS["Laptop-ACOS"].values() for r in s for q in r["quads"])
m_cats = set(q[2].strip().upper() for s in MEMD["Laptop"].values() for r in s for q in r["quads"])
a_c = set(canon_cat(c) for c in a_cats)
m_c = set(canon_cat(c) for c in m_cats)
with open(os.path.join(OUT, "category_compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["口径", "ACOS", "MEMD-ABSA", "共同", "ACOS独有", "MEMD独有"])
    w.writerow(["统一大写", len(a_cats), len(m_cats), len(a_cats & m_cats),
                len(a_cats - m_cats), len(m_cats - a_cats)])
    w.writerow(["按等价规则归一", len(a_c), len(m_c), len(a_c & m_c),
                len(a_c - m_c), len(m_c - a_c)])

print("done", OUT)
