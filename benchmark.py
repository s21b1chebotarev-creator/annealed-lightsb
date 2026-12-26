"""Read only raw arrays from the pinned EntropicOTBenchmark archive."""
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import softmax

SHA256 = "564a64d8f6e17bfa702368a6f9118d3bec9bd3cdd989111cb75e10d8602da656"


def data(path, n, eps):
    assert eps == .1
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected benchmark archive")
    with ZipFile(path) as z:
        def read(name, *shape):
            with ZipFile(BytesIO(z.read(name+".torch"))) as inner:
                buf = inner.read(Path(name).name+"/data/0")
            return np.frombuffer(buf, dtype="<f4").astype(float).reshape(shape)

        mu = read("input_mus_dim_64", 64)
        sigma = read("input_sigmas_dim_64", 64, 64)
        test = read("test_inputs/test_data_dim_64", 1000, 64)
        p = read("potential_probs_dim_64_eps_0.1", 5)
        r = read("potential_mus_dim_64_eps_0.1", 5, 64)
        s = read("potential_sigmas_dim_64_eps_0.1", 5, 64, 64)
        var = np.load(BytesIO(z.read("y_vars/y_var_dim_64_eps_0.1.npy"))).item()

    # Gaussian product with the Brownian transition density.
    inv = np.linalg.inv(s + eps*np.eye(64))
    cov = eps*(np.eye(64)-eps*inv)
    bias = np.log(p) - .5*np.linalg.slogdet(s + eps*np.eye(64))[1]

    def weights(x):
        return np.column_stack([b - .5*(((x-m)@a)*(x-m)).sum(1)
                                for b, m, a in zip(bias, r, inv)])

    def center(x, j):
        return x - eps*((x-r[j])@inv[j])

    rng = np.random.default_rng(20261217)
    x, u = mu + rng.normal(size=(2, n, 64))@np.linalg.cholesky(sigma).T
    w = weights(u)
    ids = (w+rng.gumbel(size=w.shape)).argmax(1)
    y = np.empty_like(u)
    for j in range(len(p)):
        part = u[ids == j]
        y[ids == j] = center(part, j) + rng.normal(size=part.shape)@np.linalg.cholesky(cov[j]).T

    prob = softmax(weights(test), axis=1)
    centers = np.stack([center(test, j) for j in range(len(p))], axis=1)
    mean = (prob[:, :, None]*centers).sum(1)
    z = centers - mean[:, None, :]
    total = np.einsum("nk,kij->nij", prob, cov) + z.transpose(0, 2, 1)@(z*prob[:, :, None])
    return x, y, test, (mean, total), var
