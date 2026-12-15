"""Recount the 21 fixed ACOS and MEMD-ABSA files using Python 3.8+.

Usage: python verify_audit.py DATA_ROOT --out OUTPUT_DIR
DATA_ROOT contains ACOS/data and MEMD-ABSA/MEMD_ABSA_Dataset.
Only aggregate counts, repository-relative paths and file hashes are written.
The audit does not fit models. A nonzero exit status flags changed input bytes.
"""

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# SHA-256 of the original files (line endings included).
# ACOS 45d179a3dcc6a3dedd848d81b16f2552454805fe
# MEMD-ABSA 34dd1d96d716e076c6b3ac5cea35505a726155ba
HASHES = {
    "ACOS/data/Laptop-ACOS/laptop_quad_dev.tsv": "824d748567199e76c7ad647610127e5f129649d90c0ca78218c18a3b82054c20",
    "ACOS/data/Laptop-ACOS/laptop_quad_test.tsv": "8c745fa5df9dd4ccf2c269f2e1e305b8d3bf63bf83ce2df608fe43c2ca9404d3",
    "ACOS/data/Laptop-ACOS/laptop_quad_train.tsv": "75572e18961f15d6624c037cf4ccc8964744b59a6be4249132229a4dbd967320",
    "ACOS/data/Restaurant-ACOS/rest16_quad_dev.tsv": "9a019761afce0eec4d8d027dcdffa28e3a2677d90e6a17b64f409daa5eccfca9",
    "ACOS/data/Restaurant-ACOS/rest16_quad_test.tsv": "59969ab711c7a6b984ffe2ac1ec2f9ef8aaee54587fc195fe1ace6728ecb3644",
    "ACOS/data/Restaurant-ACOS/rest16_quad_train.tsv": "91ced9328d5992d3715ec70d7cc08a6ccd9dea79136ffdd70556fe54b217edda",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Books/Dev.json": "fc352c95ac8533cca903318a3bd90f2bc35b99d41d3d9555ab2b86e44094ee9d",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Books/Test.json": "024439878ad18fe05473d317bcbe71d99c6d1dfa478d2967285b473ba3dfa0bb",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Books/Train.json": "25e54582c68931d1edcbdfe698ed8ee02e8b89687639ab420359dd1582824da6",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Clothing/Dev.json": "bbde36bbd0cd8d7dac889d21f65815bd48882ec65daed23d32f46211d59103a8",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Clothing/Test.json": "995b727956bb9c89399c3c73995212133c8d173445595b0dc164e9a1e961142d",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Clothing/Train.json": "f6c960f9f3e11cbe790c7852679f5c2bfb77e7efdf4136369e85f01bf72a1b80",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Hotel/Dev.json": "2acea02abf98ff435674ea261ef8597e1d3f26a5f6a40df37c7616805b42f21a",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Hotel/Test.json": "118f77698da1dbe7ed28520f8bd92781385e7f712a753ba0daae0f3fee7dbc5d",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Hotel/Train.json": "ea54ff41d63c6d05fa9abe62e6e231534018d065d2f19efd4978e5363c608e62",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Laptop/Dev.json": "56433a7039fd4be9efce238942694d29bc6422b211580d49e1180df5655ceed2",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Laptop/Test.json": "dfd77f0fe6180f54ef92756f225acd34fd18c4201f0dfc170486930d73c20297",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Laptop/Train.json": "388f1d8393b6b3d4714e521218d2f9344cb3720f3c89e34dafd64ae7bbf51f69",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Restaurant/Dev.json": "7535ddc6b65b2529e371e22cd2ef44ea49da972d9e20c582721db16e24e4cce8",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Restaurant/Test.json": "f8439ba3c3224f57d4984fff551ce378dc321012ad33034a8e7fbad8d22e2261",
    "MEMD-ABSA/MEMD_ABSA_Dataset/Restaurant/Train.json": "ebbcf594f0e4bcda0f90a0a30bd222d44ecf7635a414e98b5fb885ec0837c9b9",
}

LABELS = {"0": "NEG", "1": "NEU", "2": "POS"}
ALIASES = {"FANS_COOLING": "FANS&COOLING", "HARD_DISK": "HARD_DISC",
           "OUTOFSCOPE": "OUT_OF_SCOPE"}
SPLITS = ("train", "dev", "test")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def category(label):
    parts = [p.strip().upper() for p in label.split("#")]
    return "#".join(ALIASES.get(p, p) for p in parts)


def read_acos(data):
    for line in data.splitlines():
        text, *entries = line.split("\t")
        quads = []
        for entry in entries:
            a, c, p, o = entry.split()
            quads.append((tuple(map(int, a.split(","))), c, LABELS[p],
                          tuple(map(int, o.split(",")))))
        yield text, quads


def read_memd(data):
    def span(item):
        return item.get("from", -1), item.get("to", -1)

    for rec in json.loads(data):
        quads = [(span(q["aspect"]), q["category"], q["sentiment"],
                  span(q["opinion"])) for q in rec["quadruples"]]
        yield rec["raw_words"], quads


def counts(records):
    """Each record contributes all its quadruples, including repeated copies."""
    raw = sum(len(q) for _, q in records)
    extra = [len(q) - len(set(q)) for _, q in records]
    implicit = (-1, -1)
    ia = [any(a == implicit for a, _, _, _ in q) for _, q in records]
    io = [any(o == implicit for _, _, _, o in q) for _, q in records]
    return dict(records=len(records),
                unique_texts=len({normalize(t) for t, _ in records}),
                raw_quads=raw, within_record_dedup_quads=raw - sum(extra),
                affected_records=sum(n > 0 for n in extra), extra_quads=sum(extra),
                implicit_aspect_records=sum(ia), implicit_opinion_records=sum(io),
                either_implicit_records=sum(a or o for a, o in zip(ia, io)))


def summarize(benchmark, domain, splits):
    """Pool all splits before counting repeated texts, records and versions."""
    records = [r for s in SPLITS for r in splits[s]]
    groups = defaultdict(list)
    for t, q in records:
        groups[normalize(t)].append(frozenset(q))
    versions = [len(set(v)) for v in groups.values()]
    tr, dv, te = [{normalize(t) for t, _ in splits[s]} for s in SPLITS]
    return dict(benchmark=benchmark, domain=domain, **counts(records),
                extra_identical_records=len(records) - sum(versions),
                repeated_text_groups=sum(len(v) > 1 for v in groups.values()),
                extra_text_occurrences=len(records) - len(groups),
                multiversion_groups=sum(n > 1 for n in versions),
                extra_versions=sum(versions) - len(groups),
                train_dev_texts=len(tr & dv), train_test_texts=len(tr & te),
                dev_test_texts=len(dv & te), all_three_texts=len(tr & dv & te))


def classify(train, test):
    """Labels come from raw quadruple entries. Only B filters training texts."""
    train_keys = {normalize(t) for t, _ in train}
    test_keys = {normalize(t) for t, _ in test}
    subsets = {
        "A": train,
        "B": [r for r in train if normalize(r[0]) not in test_keys],
        "removed": [r for r in train if normalize(r[0]) in test_keys],
        "fixed_test": test,
        "overlap": [r for r in test if normalize(r[0]) in train_keys],
        "non_overlap": [r for r in test if normalize(r[0]) not in train_keys],
    }
    for name, records in subsets.items():
        labels = Counter(p for _, q in records for _, _, p, _ in q)
        if set(labels) - set(LABELS.values()):
            raise ValueError("Unrecognized polarity in classification data")
        size = counts(records)
        yield dict(subset=name, records=size["records"], unique_texts=size["unique_texts"],
                   instances=size["raw_quads"],
                   within_record_dedup_quads=size["within_record_dedup_quads"],
                   NEG=labels["NEG"], NEU=labels["NEU"], POS=labels["POS"])


def compare(domain, acos, memd):
    """Compare exact texts first, preserving each distinct annotation version."""
    def mapped(splits):
        result = defaultdict(set)
        for split in SPLITS:
            for text, quads in splits[split]:
                result[text].add(frozenset((a, category(c), p, o) for a, c, p, o in quads))
        return result

    a, m = mapped(acos), mapped(memd)
    shared = set(a) & set(m)
    normalized = set(map(normalize, a)) & set(map(normalize, m))
    pairs = [(a[t], m[t]) for t in shared]
    return dict(domain=domain, acos_texts=len(a), memd_texts=len(m),
                exact_shared_texts=len(shared), normalized_shared_texts=len(normalized),
                additional_normalized_matches=len(normalized - set(map(normalize, shared))),
                single_version_equal=sum(x == y and len(x) == 1 for x, y in pairs),
                multiple_versions_equal=sum(x == y and len(x) > 1 for x, y in pairs),
                unequal_version_sets=sum(x != y for x, y in pairs),
                partial_matches=sum(x != y and bool(x & y) for x, y in pairs),
                equal_unions=sum(set().union(*x) == set().union(*y) for x, y in pairs))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = []
    data = defaultdict(dict)
    for rel, expected in HASHES.items():
        benchmark, _, folder, filename = rel.split("/")
        domain = folder.split("-")[0]
        split = Path(filename).stem.split("_")[-1].lower()
        raw = (args.data_root / rel).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        parse = read_acos if benchmark == "ACOS" else read_memd
        records = list(parse(raw.decode("utf-8-sig")))
        data[benchmark, domain][split] = records
        files.append(dict(benchmark=benchmark, domain=domain, split=split, file=rel,
                          sha256=sha, sha256_matches=(sha == expected), **counts(records)))
    summaries = [summarize(b, d, s) for (b, d), s in data.items()]
    comparison = [compare(d, data["ACOS", d], data["MEMD-ABSA", d])
                  for d in ("Restaurant", "Laptop")]
    classification = list(classify(data["MEMD-ABSA", "Laptop"]["train"],
                                   data["ACOS", "Laptop"]["test"]))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_file_counts.csv", files)
    write_csv(args.out / "dataset_summary.csv", summaries)
    write_csv(args.out / "cross_benchmark.csv", comparison)
    write_csv(args.out / "classification_counts.csv", classification)
    changed = sum(not f["sha256_matches"] for f in files)
    if changed:
        raise SystemExit(f"{changed} file hash(es) differ. Check commits and line endings.")
    print(f"Verified {len(files)} input hashes and wrote four aggregate CSV files.")


if __name__ == "__main__":
    main()
