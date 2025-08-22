# scripts/05_debug_check_mask_png.py
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

MASK_PNG = Path("MASK_FOLDER/all/train/1000691.png")  # 例：存在するPNGに変更
IMG_PNG  = Path("DATA_FOLDER/train/1000691.png")      # 対応する画像

msk = np.array(Image.open(MASK_PNG))  # uint16 のはず
print("mask dtype:", msk.dtype, "shape:", msk.shape)
u = np.unique(msk)
print("unique labels in PNG (head):", u[:20], "count:", len(u), "nonzero ratio:", (msk!=0).mean())

# 見える用のカラー可視化（学習用とは別）
vis = (msk % 256).astype(np.uint8)   # 0-255に折りたたみ
plt.imsave("debug_mask_color.png", vis, cmap="tab20")

# オーバーレイの例：元画像 + マスク境界
img = np.array(Image.open(IMG_PNG))
img = (img - img.min()) / (img.ptp() + 1e-6)
edge = (np.pad(msk, 1, constant_values=0)[1:-1,1:-1] != msk) & (msk!=0)
overlay = np.dstack([img, img, img])
overlay[edge] = [1.0, 0.0, 0.0]  # 赤枠
plt.imsave("debug_overlay.png", overlay)
print("saved: debug_mask_color.png, debug_overlay.png")
