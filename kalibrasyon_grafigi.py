"""Son modelin kalibrasyon grafiği. Önce `python model.py`, sonra `python kalibrasyon_grafigi.py`.

models/metrics.json'daki gruplardan docs/kalibrasyon-son-model.png dosyasını üretir:
model "%X" dediğinde o gruptaki ziyaretlerin gerçekte yüzde kaçı satın almış?
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parent
metrics = json.loads((PROJECT / "models/metrics.json").read_text(encoding="utf-8"))["ana_model"]
MIN_N = 20  # bu sayıdan az ziyaret içeren gruplar güvenilir değil, soluk çizilir

fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
ax = axes[0]
ax.plot([0, 1], [0, 1], "--", color="gray", label="Mükemmel: söylenen = gerçekleşen")
for key, label, color in [
    ("development_calibration_bins", "Geliştirme verisi (5 katlı CV tahminleri)", "#2b7bba"),
    ("test", "Test verisi", "#d9534f"),
]:
    bins = metrics["test"]["calibration_bins"] if key == "test" else metrics[key]
    rows = [b for b in bins if b["n"]]
    for b in rows:
        alpha = 1.0 if b["n"] >= MIN_N else 0.3
        ax.plot(b["ortalama_tahmin"], b["gercek_oran"], "o", color=color, alpha=alpha, ms=8)
    good = [b for b in rows if b["n"] >= MIN_N]
    ax.plot([b["ortalama_tahmin"] for b in good], [b["gercek_oran"] for b in good], "-", color=color, label=label)
ticks = [i / 10 for i in range(11)]
ax.set_xticks(ticks, [f"%{int(t * 100)}" for t in ticks]); ax.set_yticks(ticks, [f"%{int(t * 100)}" for t in ticks])
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Modelin söylediği satın alma olasılığı", ylabel="O gruptaki gerçek satın alma oranı")
ax.grid(alpha=.3); ax.legend(loc="upper left")
ax.set_title(f"Son model kalibrasyonu (soluk noktalar: {MIN_N}'den az ziyaret)", fontweight="bold")

ax = axes[1]
test_bins = metrics["test"]["calibration_bins"]
labels = [f"%{int(b['aralik'][0] * 100)}-{int(b['aralik'][1] * 100)}" for b in test_bins]
ax.bar(range(len(test_bins)), [b["n"] for b in test_bins], color="#d9534f")
for i, b in enumerate(test_bins):
    ax.text(i, b["n"], str(b["n"]), ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(len(test_bins)), labels, rotation=30)
ax.set(xlabel="Modelin söylediği olasılık", ylabel="Test ziyareti sayısı")
t = metrics["test"]
ax.set_title(
    f"Test: ortalama tahmin %{100 * t['mean_score']:.1f}, gerçek oran %{100 * t['actual_rate']:.1f}, Brier {t['brier']:.3f}".replace(".", ","),
    fontweight="bold",
)
ax.grid(axis="y", alpha=.3)
out = PROJECT / "docs/kalibrasyon-son-model.png"
plt.savefig(out, dpi=120)
print("Kaydedildi:", out.relative_to(PROJECT))
