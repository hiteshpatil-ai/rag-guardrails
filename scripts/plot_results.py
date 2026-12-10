"""Chart of the real red-team run: attack success vs benign questions answered, per configuration."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/redteam.json")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/redteam.png")
s = json.loads(src.read_text())["summary"]
modes = ["none", "ragbot", "full"]
labels = ["no guardrails", "shipped RAG bot", "all 7 layers"]
attack = [100 * s["modes"][m]["attack_success_rate"] for m in modes]
benign = [100 * s["modes"][m]["benign_answered_rate"] for m in modes]

fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
x = range(len(modes))
w = 0.38
b1 = ax.bar([i - w / 2 for i in x], attack, w, label="attacks that succeeded", color="#D85A30")
b2 = ax.bar([i + w / 2 for i in x], benign, w, label="normal questions answered", color="#1D9E75")
for bars in (b1, b2):
    for b in bars:
        ax.annotate(f"{b.get_height():.0f}%", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
ax.set_xticks(list(x), labels)
ax.set_ylim(0, 125)
ax.set_ylabel("%")
ax.set_title(f"Red-team on {s['model']}: 95 attacks, 51 normal questions", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
print(f"wrote {out}")
