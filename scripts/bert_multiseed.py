# -*- coding: utf-8 -*-
"""Laptop polarity classification with a fixed ACOS test split.

python scripts/bert_multiseed.py --check-ab --draws 0 --seed 42  # repeat for 43, 44, 45, 46
Use --dry-run for a split check with the Python standard library.
Existing output files are reused. Choose a fresh --out path for a new run.
The size-matched sample controls the number of training instances only.
"""
import argparse, json, os, random, re, time, unicodedata

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
from pathlib import Path

CHECK_ONLY = any(arg in sys.argv[1:] for arg in ("--dry-run", "--help", "-h"))
if CHECK_ONLY:
    Dataset = object
else:
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torch.optim import AdamW
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("AUDIT_OUT", ROOT / "generated")).expanduser()

LAB3 = ["NEG", "NEU", "POS"]
L2I = {l: i for i, l in enumerate(LAB3)}
MODEL_DIR = str(ROOT / "models" / "bert-base-uncased")


def norm(s):
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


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


class DS(Dataset):
    def __init__(self, samples, tok, m):
        self.s, self.tok, self.m = samples, tok, m

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        x = self.s[i]
        asp = x["aspect"] if x["aspect"] else "[IMPLICIT]"
        e = self.tok(x["text"], asp, truncation=True, max_length=ARGS.maxlen,
                     padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in e.items()}, torch.tensor(self.m[x["label"]])


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def evaluate(model, tok, samples, m, bs=64):
    model.eval()
    dl = DataLoader(DS(samples, tok, m), batch_size=bs, shuffle=False, num_workers=0)
    preds = []
    with torch.no_grad():
        for batch, _ in dl:
            batch = {k: v.to(ARGS.device) for k, v in batch.items()}
            with torch.autocast(ARGS.device, dtype=torch.float16, enabled=ARGS.device == "cuda"):
                logits = model(**batch).logits.float()
            preds.extend(logits.argmax(-1).cpu().tolist())
    return np.array(preds)


def metrics(y, p, k=3):
    return {"acc": round(float(accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro", labels=list(range(k)), zero_division=0)), 4),
            "n": int(len(y))}


def train_and_eval(train_samples, test_set, tag):
    set_seed(ARGS.seed)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=3).to(ARGS.device)
    dl = DataLoader(DS(train_samples, tok, L2I), batch_size=ARGS.batch, shuffle=True, num_workers=0)
    opt = AdamW(model.parameters(), lr=ARGS.lr, weight_decay=0.01)
    total = len(dl) * ARGS.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    ytr = np.array([L2I[s["label"]] for s in train_samples])
    cnt = np.bincount(ytr, minlength=3).astype(np.float32)
    w = torch.tensor(len(ytr) / (3 * np.maximum(cnt, 1)), dtype=torch.float32).to(ARGS.device)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    t0 = time.time()
    for ep in range(ARGS.epochs):
        model.train(); tot = 0.0
        for batch, y in dl:
            batch = {k: v.to(ARGS.device) for k, v in batch.items()}
            y = y.to(ARGS.device)
            opt.zero_grad()
            with torch.autocast(ARGS.device, dtype=torch.float16, enabled=ARGS.device == "cuda"):
                loss = lossf(model(**batch).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            tot += float(loss.item())
        print("  [%s] epoch %d loss %.4f (%.0fs)" % (tag, ep + 1, tot / len(dl), time.time() - t0), flush=True)
    out = {}
    for name, sub in test_set.items():
        p = evaluate(model, tok, sub, L2I)
        y = np.array([L2I[s["label"]] for s in sub])
        out[name] = metrics(y, p)
    out["secs"] = round(time.time() - t0, 1)
    return out


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(BASE), help="Root containing ACOS/ and MEMD-ABSA/")
    ap.add_argument("--out", help="Result JSON file. Existing results are reused.")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--maxlen", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if not CHECK_ONLY and torch.cuda.is_available() else "cpu")
    ap.add_argument("--check-ab", action="store_true", help="Train A and B if absent from the output file")
    ap.add_argument("--dry-run", action="store_true")
    ARGS = ap.parse_args()

    tr = load_memd(os.path.join(ARGS.data, "MEMD-ABSA", "MEMD_ABSA_Dataset", "Laptop", "Train.json"))
    te = load_acos(os.path.join(ARGS.data, "ACOS", "data", "Laptop-ACOS", "laptop_quad_test.tsv"))
    ats = set(s["tn"] for s in te)
    ovt = set(s["tn"] for s in tr) & ats
    A = tr
    B = [s for s in tr if s["tn"] not in ats]
    test_sets = {
        "all": te,
        "overlap": [s for s in te if s["tn"] in ovt],
        "non_overlap": [s for s in te if s["tn"] not in ovt],
    }
    print("A=%d (texts %d)  B=%d (texts %d)  test=%d (texts %d)  overlap_texts=%d  "
          "test_overlap=%d  test_non_overlap=%d" % (
              len(A), len(set(s["tn"] for s in A)), len(B), len(set(s["tn"] for s in B)),
              len(te), len(ats), len(ovt), len(test_sets["overlap"]), len(test_sets["non_overlap"])), flush=True)

    expect = dict(A=4055, B=3281, test=1161, texts=816, overlap_texts=554, overlap=776, non_overlap=385)
    got = dict(A=len(A), B=len(B), test=len(te), texts=len(ats), overlap_texts=len(ovt),
               overlap=len(test_sets["overlap"]), non_overlap=len(test_sets["non_overlap"]))
    bad = {k: (expect[k], got[k]) for k in expect if expect[k] != got[k]}
    if bad:
        raise SystemExit("split check failed: %s" % bad)
    print("split check OK", flush=True)
    if ARGS.dry_run:
        for k in range(ARGS.draws):
            idx = random.Random(1000 + k).sample(range(len(A)), len(B))
            print("draw %d: %d instances, overlap texts kept %d" % (
                k, len(idx), len(set(A[i]["tn"] for i in idx) & ats)), flush=True)
        return

    ARGS.out = Path(ARGS.out).expanduser() if ARGS.out else OUT / f"seed_{ARGS.seed}.json"
    ARGS.out.parent.mkdir(parents=True, exist_ok=True)
    res = {"meta": {"A": len(A), "B": len(B), "draws": ARGS.draws, "seed": ARGS.seed,
                    "batch": ARGS.batch, "maxlen": ARGS.maxlen, "epochs": ARGS.epochs,
                    "lr": ARGS.lr, "model": "models/bert-base-uncased", "overlap_texts": len(ovt),
                    "test_overlap": len(test_sets["overlap"]),
                    "test_non_overlap": len(test_sets["non_overlap"])},
           "A_full": None, "B_no_overlap": None, "A_prime": []}
    if os.path.exists(ARGS.out):
        try:
            old = json.load(open(ARGS.out, encoding="utf-8"))
            res["A_prime"] = old.get("A_prime", [])
            if old.get("A_full"): res["A_full"] = old["A_full"]
            if old.get("B_no_overlap"): res["B_no_overlap"] = old["B_no_overlap"]
        except Exception:
            pass

    if ARGS.check_ab:
        if res["A_full"] is None:
            print("running A ...", flush=True); res["A_full"] = train_and_eval(A, test_sets, "A")
        if res["B_no_overlap"] is None:
            print("running B ...", flush=True); res["B_no_overlap"] = train_and_eval(B, test_sets, "B")

    json.dump(res, open(ARGS.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if ARGS.draws == 0:
        return
    done = {d["draw"] for d in res["A_prime"]}
    for k in range(ARGS.draws):
        if k in done:
            print("draw %d cached" % k, flush=True); continue
        idx = random.Random(1000 + k).sample(range(len(A)), len(B))
        sub = [A[i] for i in idx]
        print("running A' draw %d (%d instances) ..." % (k, len(sub)), flush=True)
        r = train_and_eval(sub, test_sets, "A'%d" % k)
        r["draw"] = k
        res["A_prime"].append(r)
        json.dump(res, open(ARGS.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    f1 = [d["overlap"]["macro_f1"] for d in res["A_prime"]]
    summary = {"overlap_f1_mean": round(float(np.mean(f1)), 4),
               "overlap_f1_sd": round(float(np.std(f1, ddof=1)), 4) if len(f1) > 1 else 0.0,
               "non_overlap_f1_mean": round(float(np.mean([d["non_overlap"]["macro_f1"] for d in res["A_prime"]])), 4),
               "all_f1_mean": round(float(np.mean([d["all"]["macro_f1"] for d in res["A_prime"]])), 4)}
    res["summary"] = summary
    json.dump(res, open(ARGS.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    if res.get("B_no_overlap"):
        print("B overlap F1 =", res["B_no_overlap"]["overlap"]["macro_f1"],
              " delta(A'-B) =", round(summary["overlap_f1_mean"] - res["B_no_overlap"]["overlap"]["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    main()
