from pathlib import Path
import json, csv

PRES = Path("output/labels/label_presence_by_case.csv")
OUT  = Path("output/labels/lut_openmapt1_to_sequential.json")

labels = []
with open(PRES) as f:
    r = csv.DictReader(f)
    for row in r:
        lab = int(row["label"])
        n   = int(row["num_cases_present"])
        if n > 0:           # 出現したラベルのみ採用
            labels.append(lab)

labels = sorted(set(labels))  # 念のためユニーク化
lut = {int(src): i for i, src in enumerate(labels)}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(lut, indent=2))
print(f"[saved] {OUT}")
print(f"[K] num_classes = {len(lut)}")
