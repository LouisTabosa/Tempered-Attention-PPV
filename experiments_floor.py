"""Bayes floor of the synthetic test.

For each blast of the E2 test bank (seed 999), the per-delay geometry (distances D_i, charges W_i,
nominal delay) is kept and the random parts of the generator (amplitude, frequency and phase of
each group, initiation scatter) are drawn again R times with the true site parameters. The mean of
ln PPV over the R realizations is the best possible prediction of the noise-free ln PPV given the
per-delay geometry (Bayes predictor for the squared error); its RMSE against the noise-free value
is the floor that no model using the same inputs can beat.

Usage (from code/): python experiments_floor.py [n_blasts] [R]
Writes results_floor.json.
"""
import sys, json, time
import numpy as np
from ppv_attention import SiteParams, simulate_catalog, _signature

SP = SiteParams()


def realizations(b, R, rng, sp=SP, chunk=25):
    """ln PPV (noise-free) of R new realizations of the generator for the geometry of blast b."""
    D, W, N = b.D, b.W, len(b.W)
    s0 = np.log(sp.K) - sp.beta * np.log(D) + sp.alpha * sp.beta * np.log(W)
    f0 = sp.f0 * (D / 100.0) ** (-sp.gamma)
    t_nom = np.arange(N) * b.dt
    out = []
    for r0 in range(0, R, chunk):
        r = min(chunk, R - r0)
        A = np.exp(s0 + rng.normal(0, sp.sigma_group, (r, N)))
        f = f0 * np.exp(rng.normal(0, sp.sigma_freq, (r, N)))
        ph = rng.normal(0, sp.sigma_phase, (r, N))
        ta = t_nom + rng.normal(0, 1, (r, N)) * (sp.timing_scatter + sp.timing_scatter_rel * t_nom) + D / sp.c
        ta -= ta.min(1, keepdims=True)
        t = np.arange(0, ta.max() + 0.8, 1 / sp.fs)
        tot = np.zeros((r, t.size))
        for i in range(N):
            for k in range(r):
                y = _signature(t - ta[k, i], f[k, i], sp.zeta, ph[k, i])
                tot[k] += A[k, i] * y / np.max(np.abs(y))
        out.append(np.log(np.abs(tot).max(1)))
    return np.concatenate(out)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    t0 = time.time()
    test = simulate_catalog(3000, 999, SP)[:n]                  # same test bank as E2
    rng = np.random.default_rng(2026)
    y_true = np.array([np.log(b.ppv_true) for b in test])
    y_obs = np.array([np.log(b.ppv_obs) for b in test])
    mean, sd = np.empty(n), np.empty(n)
    for j, b in enumerate(test):
        z = realizations(b, R, rng)
        mean[j], sd[j] = z.mean(), z.std(ddof=1)
        if j % 100 == 0:
            print(j, round(time.time() - t0), flush=True)
    e = mean - y_true
    out = {"n_blasts": n, "R": R,
           "bayes_rmse_true": float(np.sqrt(np.mean(e ** 2))),
           "bayes_rmse_true_corrected": float(np.sqrt(max(np.mean(e ** 2) - np.mean(sd ** 2) / R, 0))),
           "bayes_EF_obs": float(np.exp(np.median(np.abs(mean - y_obs)))),
           "mean_within_geometry_sd": float(np.sqrt(np.mean(sd ** 2))),
           "seconds": round(time.time() - t0)}
    json.dump(out, open("results_floor.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
