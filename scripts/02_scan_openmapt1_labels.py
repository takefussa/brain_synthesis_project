from pathlib import Path
import argparse, csv, os
import numpy as np
import nibabel as nib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

def get_ids(parc_dir: Path):
    return sorted([p.stem for p in parc_dir.glob("*.nii")] + [p.stem for p in parc_dir.glob("*.nii.gz")])

def load_nii(path: Path):
    img = nib.squeeze_image(nib.as_closest_canonical(nib.load(str(path))))
    # 遅延読み出し（メモリ節約）
    return np.asarray(img.dataobj)

def count_one_case(parc_dir: Path, sid: str):
    """1症例ぶんの label 出現（presence）とボクセル数（counts）を返す"""
    p = parc_dir / f"{sid}.nii"
    if not p.exists():
        p = parc_dir / f"{sid}.nii.gz"
    vol = load_nii(p).astype(np.int32)
    labs, cnts = np.unique(vol, return_counts=True)
    # presence: {label:1, ...} / counts: {label:voxel_count, ...}
    presence = {int(l): 1 for l in labs.tolist()}
    counts   = dict(zip([int(l) for l in labs.tolist()], [int(c) for c in cnts.tolist()]))
    return presence, counts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parc_dir", type=Path, required=True, help="例:/data2/.../ADNI3/parcellation")
    ap.add_argument("--limit", type=int, default=50, help="何症例みるか（0=全件）")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="並列プロセス数")
    ap.add_argument("--counts_csv", type=Path, default=Path("output/labels/label_voxel_counts.csv"))
    ap.add_argument("--presence_csv", type=Path, default=Path("output/labels/label_presence_by_case.csv"))
    args = ap.parse_args()

    args.counts_csv.parent.mkdir(parents=True, exist_ok=True)

    ids = get_ids(args.parc_dir)
    if args.limit and args.limit > 0 and args.limit < len(ids):
        ids = ids[:args.limit]

    union_labels = set()
    voxel_counts = Counter()     # label -> total voxels
    presence_counts = Counter()  # label -> num cases present

    # 並列（workers=1 なら逐次）
    if args.workers <= 1:
        for sid in ids:
            presence, counts = count_one_case(args.parc_dir, sid)
            union_labels.update(presence.keys())
            presence_counts.update(presence)
            voxel_counts.update(counts)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(count_one_case, args.parc_dir, sid): sid for sid in ids}
            for fut in as_completed(futures):
                presence, counts = fut.result()
                union_labels.update(presence.keys())
                presence_counts.update(presence)
                voxel_counts.update(counts)

    # 出力（ボクセル頻度）
    with open(args.counts_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label","total_voxels_in_scanned_cases"])
        for lab in sorted(union_labels):
            w.writerow([int(lab), int(voxel_counts.get(int(lab),0))])

    # 出力（症例出現数）
    with open(args.presence_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label","num_cases_present","cases_scanned"])
        n = len(ids)
        for lab in sorted(union_labels):
            w.writerow([int(lab), int(presence_counts.get(int(lab),0)), n])

    print(f"[OK] scanned cases: {len(ids)}")
    print(f"[OK] unique labels over scanned: {len(union_labels)}")
    head = sorted(list(union_labels))[:20]
    print(f"[hint] first 20 labels: {head}")
    print(f"[saved] {args.counts_csv}")
    print(f"[saved] {args.presence_csv}")

if __name__ == "__main__":
    main()
