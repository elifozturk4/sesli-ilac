import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

d = json.load(open("guven_araligi.json", encoding="utf-8"))
metrics = [("kesinlik", "Kesinlik"), ("duyarlilik", "Duyarlılık"), ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95")]
sets = [("kutu", "İlaç kutusu (159 görüntü)", "#1f77b4"), ("karekod", "Karekod (297 görüntü)", "#ff7f0e")]
plt.rcParams["font.family"] = "Arial"
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
y = 0
ticks, labels = [], []
for key, title in reversed(metrics):
    for i, (s, name, col) in enumerate(sets):
        lo, hi = d[s]["aralik_95"][key]
        pt = d[s]["ozet_json"][key]  # Tablo 8'deki nokta değeri
        yy = y + (0.17 if i == 0 else -0.17)
        ax.plot([lo, hi], [yy, yy], color=col, lw=2.2, solid_capstyle="round")
        ax.plot(pt, yy, "o", color=col, ms=5, label=name if key == "mAP50_95" else None)
        ax.text(hi + 0.004, yy, f"{pt:.3f} [{lo:.3f}–{hi:.3f}]".replace(".", ","), va="center", fontsize=7)
    ticks.append(y); labels.append(title); y += 1
ax.set_yticks(ticks, labels, fontsize=9)
ax.set_xlim(0.69, 1.09)
ax.set_xlabel("Değer (nokta: Tablo 8, çubuk: %95 bootstrap aralığı)", fontsize=8)
ax.tick_params(axis="x", labelsize=8)
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, loc="upper left", frameon=False)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
fig.tight_layout()
fig.savefig("grafikler/10_guven_araligi.png")
