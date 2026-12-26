"""Paired diagonal LightSB study. Run from repository root with one BLAS thread."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import softmax

D, K, N, TEST, BATCH = 16, 4, 50000, 1000, 128
EPS, STEPS, LR = .01, 10000, .003
SCHEDULES = {"direct": [1], "staged": [10, 5, 2, 1, 1],
             "short": [10, 5, 2, 1, 1, 1, 1, 1, 1, 1]}


def logits(x, params, eps):
    a = params[:, :1]
    r, log_s = np.split(params[:, 1:], 2, axis=1)
    s = np.exp(log_s)
    return a.T + (x @ r.T + .5 * (x*x) @ s.T) / eps, r, s


def gradient(x, y, params, eps, check_loss=False):
    """Gradient of E log c(X) - E log v(Y), for unpaired batches."""
    u, r, s = logits(x, params, eps)
    h = 1 / s
    v = params[:, 0] - .5 * (np.log(2*np.pi*eps*s).sum(1) +
        ((y*y) @ h.T - 2*y @ (r*h).T + (r*r*h).sum(1)) / eps)
    if check_loss:
        return np.logaddexp.reduce(u, axis=1).mean() - np.logaddexp.reduce(v, axis=1).mean()

    def weights(z):
        p = np.exp(z - z.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)).T / len(z)

    p, q = weights(u), weights(v)
    mass, first = q.sum(1, keepdims=True), q @ y
    second = q @ (y*y) - 2*r*first + r*r*mass
    return np.concatenate((p.sum(1, keepdims=True) - mass,
        (p @ x - (first - mass*r)*h) / eps,
        .5 * (mass + (s*(p @ (x*x)) - h*second) / eps)), axis=1)


def moments(x, params, eps=EPS):
    u, r, s = logits(x, params, eps)
    w = softmax(u, axis=1)
    centers = r + x[:, None, :]*s
    mean = (w[:, :, None]*centers).sum(1)
    z = centers - mean[:, None, :]
    cov = z.transpose(0, 2, 1) @ (z*w[:, :, None])
    cov += np.eye(x.shape[1]) * (eps*(w @ s))[:, None, :]
    return mean, cov


def score(pred, truth, variance):
    m, c = pred
    ref, target = truth
    L = np.linalg.cholesky(target)
    eig = np.linalg.eigvalsh(L.transpose(0, 2, 1) @ c @ L)
    loc = ((m-ref)**2).sum(1).mean()
    spread = (np.trace(c+target, axis1=1, axis2=2) -
              2*np.sqrt(eig.clip(min=0)).sum(1)).mean()
    return 100*loc/variance, 100*spread/variance


def data(data_seed=20261217):
    rng = np.random.default_rng(data_seed)
    ref = np.column_stack((np.zeros(K), np.eye(K, D), np.full((K, D), np.log(.65))))
    x, independent = rng.normal(size=(2, N, D))
    u, r, s = logits(independent, ref, EPS)
    idx = (u + rng.gumbel(size=u.shape)).argmax(1)
    y = r[idx] + independent*s[idx] + np.sqrt(EPS*s[idx])*rng.normal(size=x.shape)
    test = rng.normal(size=(TEST, D))
    return x, y, test, moments(test, ref), y.var(0).sum()


def train(job):
    seed, name, steps, study, *paths = job
    if study == "benchmark":
        import benchmark
        target, k, lr = .1, 50, .001
        x, y, test, truth, variance = benchmark.data(paths[0], N, target)
    else:
        target, k, lr = EPS, K, LR
        x, y, test, truth, variance = data(20261217 if study == "pilot" else 30000+seed)
    rows = []
    for i, params in fit(x, y, k, target, lr, seed, name, steps, study in ("target", "benchmark")):
        loc, spread = score(moments(test, params, target), truth, variance)
        if not np.isfinite(loc+spread):
            raise ArithmeticError(job)
        rows.append(dict(seed=seed, regime=name, step=i, mean_term=loc,
                         covariance_term=spread, error=loc+spread))
    return rows


def fit(x, y, k, target, lr, seed, name, steps, target_init):
    dim = x.shape[1]
    rng = np.random.default_rng(seed)
    params = np.zeros((k, 1+2*dim))
    if target_init:
        params[:, 0] = -np.log(k)
        params[:, 1:dim+1] = y[rng.integers(len(y), size=k)]
        params[:, dim+1:] = np.log(.1)
    else:
        params[:, 1:dim+1] = rng.normal(scale=.25, size=(k, dim))
    m = v = 0.
    schedule = SCHEDULES[name]
    for i in range(1, steps+1):
        eps = target * schedule[(i-1)*len(schedule)//steps]
        a = rng.integers(len(x), size=BATCH)
        b = rng.integers(len(y), size=BATCH)
        g = gradient(x[a], y[b], params, eps)
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        params -= lr*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
        if i in (steps*3//10, steps*6//10, steps):
            yield i, params.copy()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--study", choices=["pilot", "fresh", "target", "benchmark"], default="pilot")
    cli.add_argument("--archive", default="benchmark.zip")
    args = cli.parse_args()
    jobs = [(s, name, 100 if args.smoke else STEPS, args.study, args.archive)
            for s in ([0] if args.smoke else
                      range(10) if args.study in ("pilot", "benchmark") else range(10, 30))
            for name in SCHEDULES if args.study == "pilot" or name != "short"]
    out = Path("results/smoke.csv" if args.smoke else f"results/{args.study}.csv")
    temp = out.with_suffix(".csv.tmp")
    with ProcessPoolExecutor(args.workers) as pool, temp.open("w") as f:
        for i, rows in enumerate(pool.map(train, jobs)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(rows[-1], flush=True)
    temp.replace(out)
