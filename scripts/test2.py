# 例: 1枚確認（0 が含まれているか）
import numpy as np, imageio.v2 as iio
m = iio.imread("MASK_FOLDER/all/test/xxxx.png")
print(np.unique(m)[:10])  # 0 が含まれるか？
