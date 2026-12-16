"""python3 bench/plot.py threads_*.log mpi_*.log -> таблица и speedup.png"""
import sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

times = defaultdict(list)
for name in sys.argv[1:]:
    for line in open(name, encoding="utf-8", errors="ignore"):
        if line.startswith("impl="):
            d = dict(x.split("=") for x in line.split())
            times[d["impl"], int(d["p"])].append(float(d["time"]))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
print("| версия | p | время, с | ускорение | эффективность |\n|---|---|---|---|---|")
for impl in sorted({k[0] for k in times}):
    ps = sorted(p for i, p in times if i == impl)
    t = [min(times[impl, p]) for p in ps]  # лучшее из повторов
    if ps[0] != 1:
        continue
    s = [t[0] / v for v in t]
    for p, v, sp in zip(ps, t, s):
        print(f"| {impl} | {p} | {v:.3f} | {sp:.2f} | {sp / p:.2f} |")
    ax[0].plot(ps, s, "o-", label=impl)
    ax[1].plot(ps, [sp / p for sp, p in zip(s, ps)], "o-", label=impl)
for a, title in zip(ax, ("Ускорение", "Эффективность")):
    a.set_title(title)
    a.set_xlabel("p")
    a.grid(True)
    a.legend()
plt.tight_layout()
plt.savefig("speedup.png", dpi=150)
