import csv, hashlib, json, random, re, statistics, unicodedata
from collections import Counter
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("AUDIT_BASE", ROOT / "data")).expanduser()
OUT = Path(os.environ.get("AUDIT_OUT", ROOT / "generated")).expanduser()
OUT.mkdir(parents=True, exist_ok=True)
train_path = BASE / 'MEMD-ABSA/MEMD_ABSA_Dataset/Laptop/Train.json'
test_path = BASE / 'ACOS/data/Laptop-ACOS/laptop_quad_test.tsv'
def norm(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', s)).strip()
A = []
for rec in json.loads(train_path.read_text(encoding='utf-8')):
    for q in rec['quadruples']:
        A.append(dict(text=norm(rec['raw_words']), label=q['sentiment'],
                      category=q['category'], ai=q['aspect'].get('from', -1)<0,
                      oi=q['opinion'].get('from', -1)<0))
test_texts = {norm(line.split('\t')[0]) for line in test_path.read_text(encoding='utf-8').splitlines() if line}
B = [x for x in A if x['text'] not in test_texts]
assert len(A)==4055 and len(B)==3281
rows=[]
for name, sample in [('A', A), ('B', B)] + [(f'Aprime_{k+1}', [A[i] for i in random.Random(1000+k).sample(range(len(A)),len(B))]) for k in range(5)]:
    counts=Counter(x['text'] for x in sample)
    labels=Counter(x['label'] for x in sample)
    patterns=Counter(('I' if x['ai'] else 'E')+('I' if x['oi'] else 'E') for x in sample)
    row=dict(condition=name, instances=len(sample), unique_texts=len(counts),
             overlap_texts=len(set(counts)&test_texts), overlap_instances=sum(x['text'] in test_texts for x in sample),
             text_tokens_mean_unique=statistics.mean(len(t.split()) for t in counts),
             text_tokens_median_unique=statistics.median(len(t.split()) for t in counts),
             instances_per_text=len(sample)/len(counts), categories=len({x['category'] for x in sample}))
    for key in ['NEG','NEU','POS']:
        row[key]=labels[key]; row[key+'_pct']=100*labels[key]/len(sample)
    for key in ['EE','EI','IE','II']:
        row[key]=patterns[key]; row[key+'_pct']=100*patterns[key]/len(sample)
    rows.append(row)
with (OUT/'composition.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
meta={'normalization':'NFC and whitespace collapse; case preserved',
      'patterns':'first letter aspect, second opinion; E explicit, I implicit; from<0 means implicit',
      'length':'whitespace tokens, averaged over unique normalized texts, not BERT tokens',
      'Aprime':'Python random.Random(1000+k).sample, k=0..4; preserves sampled order',
      'sha256':{p.relative_to(BASE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [train_path,test_path]},'rows':rows}
(OUT/'composition.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
for r in rows:
    print(r['condition'],r['instances'],r['unique_texts'],[r[k] for k in ['NEG','NEU','POS']], [r[k] for k in ['EE','EI','IE','II']],round(r['text_tokens_mean_unique'],2))
