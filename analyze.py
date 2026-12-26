"""Generate paired summaries and the figure used in the paper."""
import csv
import numpy as np
from scipy.stats import t


def paired(study, regime, n):
    with open(f"results/{study}.csv") as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) == 10000]
    def series(key):
        a = {int(r["seed"]): float(r["error"]) for r in rows if r["regime"] == key}
        assert len(a) == n == sum(r["regime"] == key for r in rows)
        return a
    a, b = series("direct"), series(regime)
    assert a.keys() == b.keys()
    return np.array([(a[i], b[i]) for i in sorted(a)]).T


def summarize(x, y):
    d = y-x
    half = t.ppf(.975, len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return dict(n=len(d), direct=x.mean(), annealed=y.mean(), delta=d.mean(),
                low=d.mean()-half, high=d.mean()+half, median=np.median(d),
                wins=int(sum(d<0)))



def latent_summary(source, seeds):
    with open(f"results/{source}.csv") as f:
        rows = list(csv.DictReader(f))
    index = {(int(r['seed']), float(r['epsilon']), r['regime']): r for r in rows}
    assert len(index) == len(rows) == 6*len(seeds)
    for eps in (.001, .01, .1):
        for metric in ("swd", "bw_uvp", "cosine"):
            x, y = [np.array([float(index[s, eps, r][metric]) for s in seeds])
                    for r in ("direct", "staged")]
            yield dict(source=source, epsilon=eps, metric=metric, n=len(seeds),
                       direct=x.mean(), staged=y.mean(), delta=(y-x).mean(),
                       relative_pct=100*(y.mean()/x.mean()-1),
                       wins=int(sum(y>x if metric == "cosine" else y<x)))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    groups = [("pilot", "staged", 10), ("pilot", "short", 10),
              ("fresh", "staged", 20), ("target", "staged", 20),
              ("benchmark", "staged", 10)]
    fig, axes = plt.subplots(1, len(groups), figsize=(12, 3.5), sharey=True)
    with open("results/summary.csv", "w") as f:
        for i, (study, regime, n) in enumerate(groups):
            x, y = paired(study, regime, n)
            row = dict(study=study, regime=regime, **summarize(x, y))
            if not i:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            print(row)
            ax = axes[i]
            ax.set_yscale("symlog", linthresh=.01)
            ax.axhline(0, color="#24364B", lw=1)
            d = y-x
            ax.scatter(np.arange(n), d, c=np.where(d < 0, "#00796C", "#BC4826"), s=22)
            ax.set_title(study.title()+" / "+regime, fontsize=11)
            ax.set_xticks([0,n-1], [1,n])
            ax.set_xlabel("Pair index")
            ax.spines[["top","right","bottom"]].set_visible(False)
            ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Annealed − direct (pp)")
    axes[0].set_yticks([-1,-.1,-.01,0,.01,.1], ["−1","−0.1","−0.01","0","0.01","0.1"])
    fig.tight_layout()
    fig.savefig("results/pairs.png", dpi=180)
    rows = list(latent_summary("draft_ffhq", [41])) + list(latent_summary("ffhq", [41,42,43]))
    with open("results/latent_summary.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open("paper/synthetic.tex", "w") as out:
        for study, regime, n in groups:
            r = summarize(*paired(study, regime, n))
            label = study.title() + (" (short)" if regime == "short" else "")
            print(f"{label} & {r['direct']:.3f} & {r['annealed']:.3f} & "
                  f"${r['delta']:+.3f}$ & ${r['median']:+.4f}$ & {r['wins']}/{n} & "
                  f"$[{r['low']:+.3f}, {r['high']:+.3f}]$" + r" \\", file=out)
    with open("paper/latent.tex", "w") as out:
        for i in range(0, len(rows), 3):
            if i == 9:
                print(r"\midrule", file=out)
            cells = ["Draft" if i < 9 else "New", str(rows[i]["epsilon"])]
            for r in rows[i:i+3]:
                p = 4 if r["metric"] == "bw_uvp" else 5
                cells.append(f"{r['direct']:.{p}f} / {r['staged']:.{p}f}")
            print(" & ".join(cells) + r" \\", file=out)
