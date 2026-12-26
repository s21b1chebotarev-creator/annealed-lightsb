"""Bilingual figures computed from the recorded benchmark and a separate 2D demo."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiment import fit, logits, moments, score

INK, TEAL, ORANGE = "#173454", "#00776D", "#B44922"
OUT = Path("results")


def dashboard(ru=False):
    """Show the full paired endpoint and all three recorded times, without interpolation."""
    with (OUT/"benchmark.csv").open() as f:
        rows = list(csv.DictReader(f))
    steps = [3000, 6000, 10000]
    index = {(r["regime"], int(r["seed"]), int(r["step"])): float(r["error"]) for r in rows}
    values = np.array([[[index[mode, seed, t] for t in steps] for seed in range(10)]
                       for mode in ("direct", "staged")])
    labels = ["Постоянное ε", "Снижение ε"] if ru else ["Fixed ε", "Annealed ε"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=.075, right=.97, top=.75, bottom=.16, wspace=.28)
    fig.text(.028, .91, "EntropicOTBenchmark    /    64D    /    ε = 0.1", color=INK,
             fontsize=16, weight="bold")
    a.set_title("Ошибка в каждой паре на шаге 10 000" if ru else "Each pair at update 10,000",
                loc="left", color=INK, fontsize=12, pad=12)
    b.set_title("Средняя ошибка по шагам" if ru else "Mean error at each checkpoint",
                loc="left", color=INK, fontsize=12, pad=12)
    a.plot([0, 1], values[:, :, -1], lw=1.5, color="#AABCC7", zorder=1)
    for i, (color, marker) in enumerate([(ORANGE, "o"), (TEAL, "D")]):
        a.scatter([i]*10, values[i, :, -1], color=color, s=35, marker=marker, zorder=2)
        avg = values[i].mean(0)
        x = np.arange(3)+(i-.5)*.24
        b.scatter(x, avg, color=color, s=45, marker=marker)
        for t, v in zip(x, avg):
            b.annotate(f"{v:.3f}", (t,v), xytext=(0, 10 if i == 0 else -18),
                       textcoords="offset points", ha="center", color=color, fontsize=10)
    a.set_xticks([0, 1], labels)
    for label, color in zip(a.get_xticklabels(), (ORANGE, TEAL)):
        label.set_color(color)
    a.set_xlim(-.35, 1.35)
    a.set_ylabel("cBW²-UVP (%)")
    b.set_xticks(range(3), ["3 000", "6 000", "10 000"])
    b.set_yscale("log")
    b.set_xlim(-.45, 2.45)
    b.set_ylim(.11, 15)
    b.set_yticks([.2,.5,1,2,5,10], ["0.2","0.5","1","2","5","10"])
    b.set_ylabel("Лог. шкала, %" if ru else "Log scale (%)")
    for ax in (a,b):
        ax.grid(axis="y", color="#E0E7EC")
        ax.set_axisbelow(True)
        ax.tick_params(which="both", length=0, pad=8)
        ax.spines[:].set_visible(False)
    return fig


def sample(x, params, eps, seed):
    rng = np.random.default_rng(seed)
    u, r, s = logits(x, params, eps)
    idx = (u+rng.gumbel(size=u.shape)).argmax(1)
    return r[idx] + x*s[idx] + np.sqrt(eps*s[idx])*rng.normal(size=x.shape)


def demo(seed=7, steps=3000, eps=.04):
    """Small 2D illustration. It does not enter the research tables."""
    rng = np.random.default_rng(2026)
    x, independent = rng.normal(size=(2, 10000, 2))
    centers = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
    ref = np.column_stack((np.zeros(4), centers, np.full((4,2), np.log(.4))))
    y = sample(independent, ref, eps, 8)
    queries = rng.normal(size=(2000,2))
    truth = moments(queries, ref, eps)
    panels = [queries, sample(queries, ref, eps, 42)]
    errors = {}
    for mode in ("direct", "staged"):
        params = list(fit(x, y, 4, eps, .005, seed, mode, steps, False))[-1][1]
        panels.append(sample(queries, params, eps, 42))
        errors[mode] = sum(score(moments(queries, params, eps), truth, y.var(0).sum()))
    return panels, errors


def transport(panels, ru=False):
    titles = (["Вход", "Эталон", "Постоянное ε", "Снижение ε"] if ru else
              ["Source", "Reference", "Fixed ε", "Annealed ε"])
    x = panels[0]
    colors = np.array([INK, TEAL, "#C64F27", "#9163AB"])[(x[:,0]>0)*2+(x[:,1]>0)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    for ax, data, label in zip(axes, panels, titles):
        ax.scatter(*data.T, c=colors, s=4, alpha=.58, linewidths=0)
        ax.set(xlim=(-3.5,3.5), ylim=(-3.5,3.5), aspect="equal", xticks=[], yticks=[])
        ax.set_title(label, fontsize=12, color=INK)
        ax.set_facecolor("#F4F7F9")
        ax.spines[:].set_visible(False)
    fig.tight_layout(pad=.5)
    return fig


if __name__ == "__main__":
    panels, errors = demo()
    print("Illustrative 2D errors", errors)
    for ru, suffix in [(False, ""), (True, "-ru")]:
        dashboard(ru).savefig(OUT/f"benchmark{suffix}.png", dpi=150)
        transport(panels, ru).savefig(OUT/f"transport{suffix}.png", dpi=150)
