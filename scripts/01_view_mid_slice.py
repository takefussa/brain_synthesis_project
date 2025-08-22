from pathlib import Path
import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from tqdm import tqdm

def load_nii(p: Path):
    return np.asarray(
        nib.squeeze_image(nib.as_closest_canonical(nib.load(str(p)))).dataobj
    )

def save_mid_pair(id_str: str, parc_dir: Path, unif_dir: Path, out_dir: Path, axis: int = 0):
    parc = parc_dir / f"{id_str}.nii"
    unif = unif_dir / f"{id_str}.nii"
    if not parc.exists() or not unif.exists():
        return False

    mask = load_nii(parc).astype(np.int16)
    img  = load_nii(unif).astype(np.float32)
    if mask.shape != img.shape:
        print(f"shape mismatch: {id_str} {mask.shape} vs {img.shape}")
        return False

    idx = mask.shape[axis] // 2
    if axis == 0:
        msl, isl = mask[idx], img[idx]
    elif axis == 1:
        msl, isl = mask[:, idx, :], img[:, idx, :]
    else:
        msl, isl = mask[:, :, idx], img[:, :, idx]

    # 1–99% 正規化
    p1, p99 = np.percentile(isl, [1, 99])
    isl_view = np.clip((isl - p1) / (p99 - p1 + 1e-6), 0, 1)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(isl_view, cmap="gray"); ax[0].set_title(f"{id_str} unified (mid)")
    ax[1].imshow(msl, cmap="tab20");    ax[1].set_title("parcellation (mid)")
    for a in ax: a.axis("off")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{id_str}_mid.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parc_dir", type=Path, required=True)
    ap.add_argument("--unif_dir", type=Path, required=True)
    ap.add_argument("--out_dir",  type=Path, default=Path("output/viz_all"))
    ap.add_argument("--axis", type=int, default=0, choices=[0,1,2], help="中央スライスの軸")
    args = ap.parse_args()

    ids = [p.stem for p in args.unif_dir.glob("*.nii")]
    print(f"found {len(ids)} IDs")
    for id_str in tqdm(ids):
        save_mid_pair(id_str, args.parc_dir, args.unif_dir, args.out_dir, args.axis)

    print("done. saved PNGs to", args.out_dir)
