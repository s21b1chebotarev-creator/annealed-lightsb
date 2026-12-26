"""Independent validation in ALAE space. No image decoding."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiment import fit, logits, score, STEPS


def evaluate(x, y, params, eps):
    rng = np.random.default_rng(815)
    u, r, s = logits(x, params, eps)
    idx = (u+rng.gumbel(size=u.shape)).argmax(1)
    z = r[idx] + s[idx]*x + np.sqrt(eps*s[idx])*rng.normal(size=x.shape)
    proj = rng.normal(size=(x.shape[1], 256))
    proj /= np.linalg.norm(proj, axis=0)
    swd = np.sqrt(np.mean((np.sort(z@proj, axis=0)-np.sort(y@proj, axis=0))**2))
    def stats(t):
        return t.mean(0)[None, :], np.cov(t.T)[None, :, :]
    ref = stats(y)
    bw = sum(score(stats(z), ref, np.trace(ref[1][0])))
    cosine = np.mean((x*z).sum(1)/(np.linalg.norm(x, axis=1)*np.linalg.norm(z, axis=1)))
    if not np.isfinite(swd+bw+cosine):
        raise ArithmeticError("Nonfinite latent score")
    return swd, bw, cosine


def run(job):
    path, seed, eps, regime = job
    codes = np.load(path/"latents.npy", mmap_mode="r")
    labels = np.load(path/"gender.npy").reshape(-1)
    def split(lo, hi, label):
        return codes[lo:hi][labels[lo:hi] == label].astype(float)
    x, y = [split(0, 60000, l) for l in ("male", "female")]
    a, b = [split(60000, 70000, l) for l in ("male", "female")]
    n = min(len(a), len(b))
    for _, params in fit(x, y, 10, eps, .001, seed, regime, STEPS, True):
        pass
    return seed, eps, regime, *evaluate(a[:n], b[:n], params, eps)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    jobs = [(args.data, seed, eps, regime) for seed in (41, 42, 43)
            for eps in (.001, .01, .1) for regime in ("direct", "staged")]
    out = Path("results/ffhq.csv")
    temp = out.with_suffix(".csv.tmp")
    with ProcessPoolExecutor(args.workers) as pool, temp.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "epsilon", "regime", "swd", "bw_uvp", "cosine"])
        for row in pool.map(run, jobs):
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
    temp.replace(out)
