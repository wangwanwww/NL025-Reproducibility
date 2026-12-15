"""Recalculate Tables IV and S2 from the archived four-decimal scores."""
from pathlib import Path
from decimal import Decimal
from statistics import mean, stdev
import argparse
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
KEYS = ('A_full', 'B_no_overlap')
SUBSETS = ('overlap', 'non_overlap')
METRICS = ('acc', 'macro_f1')


def load(path):
    return json.loads(path.read_text(encoding='utf8'), parse_float=Decimal)


def write(path, header, rows):
    with path.open('w', encoding='utf-8', newline='') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def compute(source, out):
    out.mkdir(exist_ok=True, parents=True)
    data = {}
    for s in range(42, 47):
        row = load(source / f'seed_{s}.json')
        meta = row['meta']
        if [meta[k] for k in ('seed','A','B','test_overlap','test_non_overlap')] != [s,4055,3281,776,385]:
            raise ValueError(f'Unexpected counts or seed for run {s}')
        data[s] = row

    raw, stats = [], []
    for subset in SUBSETS:
        for metric in METRICS:
            triples = []
            for s, row in data.items():
                a, b = (Decimal(row[k][subset][metric]) for k in KEYS)
                triples.append((a, b, a-b))
                raw.append([s, subset, metric] + [f'{v:.4f}' for v in triples[-1]])
            for condition, series in zip(('A','B','A_minus_B'),zip(*triples)):
                mu, sd = mean(series), stdev(series)
                stats.append([subset, metric, condition, f'{mu:.5f}', f'{sd:.6f}'])
                if condition == 'A_minus_B':
                    print(f'{subset} {metric} A-B  {mu:.5f} +/- {sd:.6f}')
    write(out / 'table_IV_per_seed.csv', ['seed','subset','metric','A','B','A_minus_B'], raw)
    write(out / 'table_IV_summary.csv', ['subset','metric','condition','mean','sample_sd'], stats)

    batch = load(source / 'bert_aprime_results.json')
    draws = sorted(batch['A_prime'],key=lambda r:r['draw'])
    if batch['meta']['seed'] != 42 or [i['draw'] for i in draws] != list(range(5)):
        raise ValueError('Expected five draws and training seed 42')
    results = []
    for subset in SUBSETS:
        for metric in METRICS:
            a, b = (Decimal(batch[k][subset][metric]) for k in KEYS)
            vals = [Decimal(v[subset][metric]) for v in draws]
            mu = mean(vals)
            results.append([subset,metric,f'{a:.4f}',f'{b:.4f}'] + [f'{v:.4f}' for v in vals] +
                           [f'{mu:.5f}', f'{stdev(vals):.6f}', f'{a-b:.4f}',f'{mu-b:.5f}'])
            if subset == 'overlap' and metric == 'macro_f1':
                print(f'Separate sampling batch  A-prime minus B  {mu-b:.5f}')
    write(out / 'table_S2_sampling.csv', ['subset','metric','A','B'] +
          [f'sampling_seed_{s}' for s in range(1000,1005)] +
          ['A_prime_mean','A_prime_sample_sd','A_minus_B','A_prime_mean_minus_B'], results)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=ROOT / 'runs')
    ap.add_argument('--out', type=Path, default=ROOT / 'generated')
    a = ap.parse_args()
    compute(a.source, a.out)

