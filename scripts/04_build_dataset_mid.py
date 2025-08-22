# scripts/04_build_dataset_mid.py
from pathlib import Path
import argparse, json, random, shutil, sys
import numpy as np
import nibabel as nib
from PIL import Image
from tqdm import tqdm

# ---- ユーティリティ ----

def load_nii(p: Path):
    # mmap=True でメモリ節約＆速度安定、as_closest_canonical で向きを統一
    img = nib.squeeze_image(nib.as_closest_canonical(nib.load(str(p), mmap=True)))
    return np.asarray(img.dataobj)

def norm01(x: np.ndarray):
    p1, p99 = np.percentile(x, [1, 99])
    return np.clip((x - p1) / (p99 - p1 + 1e-6), 0, 1)

def build_lut_array(lut_dict: dict, max_label: int):
    """
    dict: {元ラベル -> 連番ラベル} から、配列インデクシング用の LUT 配列を作る。
    未定義ラベルは 0 にフォールバック。
    """
    arr = np.zeros(max_label + 1, dtype=np.int32)
    for k, v in lut_dict.items():
        if 0 <= k <= max_label:
            arr[k] = v
    return arr

def extract_slice(vol: np.ndarray, axis: int, idx: int):
    if axis == 0:
        return vol[idx, :, :]
    elif axis == 1:
        return vol[:, idx, :]
    else:
        return vol[:, :, idx]

def export_split(split_name: str, ids, parc_dir: Path, unif_dir: Path,
                 lut_dict: dict, out_img_root: Path, out_msk_root: Path,
                 img_size: int, axis: int, quiet: bool=False):
    img_out = out_img_root / split_name
    msk_out = out_msk_root / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped_missing = 0
    skipped_shape = 0

    iterator = ids
    if not quiet:
        iterator = tqdm(ids, desc=f"export {split_name}",
                        dynamic_ncols=True, mininterval=0.2)

    try:
        for sid in iterator:
            p_parc = parc_dir / f"{sid}.nii"
            p_unif = unif_dir / f"{sid}.nii"
            if not (p_parc.exists() and p_unif.exists()):
                skipped_missing += 1
                continue

            seg = load_nii(p_parc).astype(np.int32)
            img = load_nii(p_unif).astype(np.float32)
            if seg.shape != img.shape:
                skipped_shape += 1
                continue

            idx = seg.shape[axis] // 2
            seg_sl = extract_slice(seg, axis, idx)
            img_sl = extract_slice(img, axis, idx)

            # 連番 LUT を配列でベクトル化
            max_label = int(seg_sl.max()) if seg_sl.size else 0
            lut_arr = build_lut_array(lut_dict, max_label)
            seg_map = lut_arr[seg_sl]  # 速い & シンプル

            # 画像: BILINEAR, マスク: NEAREST / uint16（クラス数 279 対応）
            pil_img = Image.fromarray((norm01(img_sl) * 255).astype(np.uint8)).resize(
                (img_size, img_size), Image.BILINEAR
            )
            pil_msk = Image.fromarray(seg_map.astype(np.uint16)).resize(
                (img_size, img_size), Image.NEAREST
            )

            # SegDiff 仕様：ファイル名一致
            pil_img.save(img_out / f"{sid}.png")
            pil_msk.save(msk_out / f"{sid}.png")
            processed += 1

    except KeyboardInterrupt:
        # Ctrl-C でも途中結果は残るようにし、概要を出して終了
        print(f"\n[INTERRUPTED] split={split_name} processed={processed} "
              f"skipped_missing={skipped_missing} skipped_shape={skipped_shape}",
              file=sys.stderr)
        return

    print(f"[done] split={split_name} processed={processed} "
          f"skipped_missing={skipped_missing} skipped_shape={skipped_shape}")

# ---- メイン ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parc_dir", type=Path, required=True)
    ap.add_argument("--unif_dir", type=Path, required=True)
    ap.add_argument("--lut_json", type=Path, required=True)
    ap.add_argument("--out_img",  type=Path, default=Path("DATA_FOLDER"))
    ap.add_argument("--out_mask", type=Path, default=Path("MASK_FOLDER/all"))
    ap.add_argument("--lists_dir",type=Path, default=Path("input_lists"))
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--axis",     type=int, default=2, choices=[0,1,2])  # 2=axial
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio",   type=float, default=0.1)
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--limit",    type=int, default=0, help="0=全ID、>0なら先頭から制限")
    ap.add_argument("--clean",    action="store_true", help="既存 DATA_FOLDER / MASK_FOLDER を削除してから作成")
    ap.add_argument("--quiet",    action="store_true", help="tqdm を消して静かに実行")
    args = ap.parse_args()

    # 既存出力の掃除
    if args.clean:
        for p in [args.out_img, args.out_mask]:
            if p.exists():
                shutil.rmtree(p)
        print("[clean] removed old outputs.")

    # ID 収集
    ids = sorted([p.stem for p in args.unif_dir.glob("*.nii")])
    if args.limit and args.limit < len(ids):
        ids = ids[:args.limit]
    assert ids, "No .nii found under --unif_dir."

    # 症例 ID ベースで disjoint split
    random.Random(args.seed).shuffle(ids)
    n = len(ids)
    n_train = int(n * args.train_ratio)
    n_val   = int(n * args.val_ratio)
    train_ids = ids[:n_train]
    val_ids   = ids[n_train:n_train+n_val]
    test_ids  = ids[n_train+n_val:]

    # 分割リスト保存（再現性）
    args.lists_dir.mkdir(parents=True, exist_ok=True)
    (args.lists_dir / "train_ids.txt").write_text("\n".join(train_ids) + "\n")
    (args.lists_dir / "val_ids.txt").write_text("\n".join(val_ids) + "\n")
    (args.lists_dir / "test_ids.txt").write_text("\n".join(test_ids) + "\n")
    print(f"[split] total={n}  train={len(train_ids)}  val={len(val_ids)}  test={len(test_ids)}")
    print(f"[saved] {args.lists_dir/'train_ids.txt'}")
    print(f"[saved] {args.lists_dir/'val_ids.txt'}")
    print(f"[saved] {args.lists_dir/'test_ids.txt'}")

    # LUT 読み込み
    lut_dict = {int(k): int(v) for k, v in json.loads(args.lut_json.read_text()).items()}

    # 各 split の書き出し（途中停止しても作成済みは残ります）
    export_split("train", train_ids, args.parc_dir, args.unif_dir,
                 lut_dict, args.out_img, args.out_mask, args.img_size, args.axis,
                 quiet=args.quiet)
    export_split("val",   val_ids,   args.parc_dir, args.unif_dir,
                 lut_dict, args.out_img, args.out_mask, args.img_size, args.axis,
                 quiet=args.quiet)
    export_split("test",  test_ids,  args.parc_dir, args.unif_dir,
                 lut_dict, args.out_img, args.out_mask, args.img_size, args.axis,
                 quiet=args.quiet)

    # 交差確認
    s_tr, s_val, s_te = set(train_ids), set(val_ids), set(test_ids)
    dup = (s_tr & s_val) | (s_tr & s_te) | (s_val & s_te)
    if dup:
        print("[WARN] split overlap found (should be empty). e.g.", list(sorted(dup))[:10])
    else:
        print("[OK] splits are disjoint (no leakage).")

if __name__ == "__main__":
    main()
