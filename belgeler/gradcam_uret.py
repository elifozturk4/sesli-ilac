"""Grad-CAM figure for the current combined model (birlesik.pt). Usage: python gradcam_uret.py
Target = highest class score over all anchors; activation = Detect input at stride 8 (layer 16)."""
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "egitim" / "v6" / "benim" / "images"
MODEL = ROOT / "belgeler" / "v6-sonuclari" / "weights" / "birlesik.pt"
LAYER = 16
CASES = [("Kutu bulundu (ilaç)", "test", "benim_159.jpg", 0), ("Kutu bulundu (ilaç)", "test", "benim_171.jpg", 0),
         ("Kutu kaçırıldı (ilaç)", "test", "benim_176.jpg", 0), ("Yanlış alarm (ilaç değil)", "test", "benim_121.jpg", 0),
         ("Yanlış alarm (ilaç değil)", "test", "benim_122.jpg", 0), ("Karekod skoru en yüksek", "test2", "benim2_032.jpg", 1)]

net = YOLO(str(MODEL)).model.float().eval()
for p in net.parameters():
    p.requires_grad_(True)
store: dict = {}
net.model[LAYER].register_forward_hook(lambda m, i, o: store.__setitem__("a", o))


def cam(path: Path, cls: int):
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    h, w = rgb.shape[:2]
    s = min(416 / w, 416 / h)
    nw, nh = round(w * s), round(h * s)
    px, py = (416 - nw) // 2, (416 - nh) // 2
    box = np.full((416, 416, 3), 114, np.uint8)
    box[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh))
    x = torch.from_numpy(box).permute(2, 0, 1)[None].float() / 255
    with torch.enable_grad():
        out = net(x)
        y = out[0] if isinstance(out, (tuple, list)) else out
        score = y[0, 4 + cls].max()
        net.zero_grad()
        grads = torch.autograd.grad(score, store["a"])[0]
    a = store["a"].detach()[0]
    heat = torch.relu((grads[0].mean((1, 2))[:, None, None] * a).sum(0)).numpy()
    heat = cv2.resize(heat, (416, 416))[py:py + nh, px:px + nw]
    heat = cv2.resize(heat / (heat.max() + 1e-9), (w, h))
    return rgb, heat, float(score)


fig, axs = plt.subplots(2, len(CASES), figsize=(3.4 * len(CASES), 7.4))
for j, (title, split, name, cls) in enumerate(CASES):
    rgb, heat, score = cam(PHOTOS / split / name, cls)
    axs[0][j].imshow(rgb); axs[0][j].set_title(title, fontsize=11, loc="left")
    axs[1][j].imshow(rgb); axs[1][j].imshow(heat, cmap="jet", alpha=0.5)
    axs[1][j].set_title(f"Grad-CAM {'karekod' if cls else 'kutu'}, skor {score:.2f}", fontsize=11, loc="left")
    for r in (0, 1):
        axs[r][j].axis("off")
fig.tight_layout()
fig.savefig(Path(__file__).parent / "grafikler" / "9_gradcam_guncel.png", dpi=110)
print("tamam")
