"""Additional synthetic analyses: more baselines for E2, distribution of x, and sensitivity to the generator (E8).

E2_extended     E2 with additional baselines, on the same pool, test bank and training sets as E2:
      - equal-delay form, ln PPV = s(D_c, W_max) + tau(x) ln N, on aggregate inputs (5 parameters);
      - log-linear regression on ln D_c, ln W_max, ln N, x and x ln N (6 parameters);
      - gradient boosting with hyperparameters tuned by an inner 5-fold cross-validation;
      - signature-hole superposition with a mean signature and the true site law (a reference
        that knows the firing plan and the site but not the hole-to-hole variability).
    The models of E2 that do not need autograd are refitted as well, to check that the
    pool and the test bank are reproduced (their medians must match results.json).
x_distribution  Distribution of x = dt * fhat_d in the test bank and size of destructive interference.
E8_generator    Sensitivity of the comparison to the generator parameters zeta, f0 and gamma (E8).

The three parts are stored under these keys in results_baselines.json.

Usage (from code/):  python experiments_baselines.py   -> results_baselines.json
"""
from __future__ import annotations
import json, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from ppv_attention import *   # noqa: F403

T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


# --------------------------------------------------------------------------- new models
def _x(d, fhat):
    return d.dt * fhat.predict(d.lnDc)


class EqualDelay:
    """ln PPV = ln K - beta ln D_c + alpha beta ln W_max + tau(x) ln N  (aggregate inputs, 5 parameters)."""
    def _pred(self, th, d):
        lnK, a, b, c0, c1 = th
        _, lnWmax, _ = summary_features(d)
        tau = TAU_MIN + (1 - TAU_MIN) * expit(c0 - c1 * _x(d, self.fhat))
        return lnK - b * d.lnDc + a * b * lnWmax + tau * np.log(d.mask.sum(1))

    def fit(self, d, fhat, n_starts=4, seed=0):
        self.fhat = fhat
        u = USBM("max").fit(d)
        base = np.array([u.lnK, np.clip(u.alpha, 0.1, 1.5), np.clip(u.beta, 0.3, 3.0), 1.0, 1.0])
        rng = np.random.default_rng(seed); best = None
        for k in range(n_starts):
            th0 = base if k == 0 else base + rng.normal(0, [0.5, 0.1, 0.2, 1.0, 1.0])
            r = minimize(lambda th: np.mean((self._pred(th, d) - d.y) ** 2), th0, method="L-BFGS-B")
            best = r if best is None or r.fun < best.fun else best
        self.theta = best.x
        return self

    def predict(self, d):
        return self._pred(self.theta, d)


class LogLinear:
    """OLS on [1, ln D_c, ln W_max, ln N, x, x ln N] (6 parameters)."""
    def _X(self, d):
        _, lnWmax, _ = summary_features(d)
        lnN = np.log(d.mask.sum(1)); x = _x(d, self.fhat)
        return np.column_stack([np.ones(len(d)), d.lnDc, lnWmax, lnN, x, x * lnN])

    def fit(self, d, fhat):
        self.fhat = fhat
        self.coef = np.linalg.lstsq(self._X(d), d.y, rcond=None)[0]
        return self

    def predict(self, d):
        return self._X(d) @ self.coef


GRID = {"max_depth": [2, 3, 4], "n_estimators": [100, 300, 600], "learning_rate": [0.03, 0.1],
        "min_samples_leaf": [3, 10]}


class GBRTuned:
    """Gradient boosting on the aggregate variables, hyperparameters tuned by inner 5-fold CV."""
    def fit(self, d, fhat, seed=0):
        self.fhat = fhat
        X, _, _ = summary_features(d, fhat)
        gs = GridSearchCV(GradientBoostingRegressor(subsample=0.8, random_state=seed), GRID,
                          cv=KFold(5, shuffle=True, random_state=seed), scoring="neg_mean_squared_error", n_jobs=-1)
        self.m = gs.fit(X, d.y).best_estimator_; self.best = gs.best_params_
        return self

    def predict(self, d):
        X, _, _ = summary_features(d, self.fhat)
        return self.m.predict(X)


def signature_reference(d, sp=SiteParams()):
    """Superposition of a mean signature (true per-delay law and frequency law, zero phase,
    no hole-to-hole variability) at the nominal firing times plus propagation."""
    out = np.empty(len(d))
    for j in range(len(d)):
        m = d.mask[j]; D = np.exp(d.lnD[j, m]); W = np.exp(d.lnW[j, m]); N = m.sum()
        A = np.exp(np.log(sp.K) - sp.beta * np.log(D) + sp.alpha * sp.beta * np.log(W))
        f = sp.f0 * (D / 100.0) ** (-sp.gamma)
        ta = np.arange(N) * d.dt[j] + D / sp.c; ta -= ta.min()
        t = np.arange(0, ta.max() + 0.8, 1 / sp.fs)
        tot = np.zeros_like(t)
        for i in range(N):
            y = np.where(t >= ta[i], np.exp(-sp.zeta * 2 * np.pi * f[i] * np.clip(t - ta[i], 0, None))
                         * np.sin(2 * np.pi * f[i] * np.clip(t - ta[i], 0, None)), 0.0)
            tot += A[i] * y / np.abs(y).max()
        out[j] = np.log(np.abs(tot).max())
    return out


E2_MODELS = ["USBM_max", "USBM_tot", "GBR", "GBR_res", "LSE_max", "LSE_const", "LSE_dt"]
NEW = ["EqualDelay_dt", "LogLinear_N_x", "GBR_tuned"]


def fit_new(tr, seed, which=NEW):
    fhat = FreqLaw().fit(tr)
    mk = {"EqualDelay_dt": lambda: EqualDelay().fit(tr, fhat, seed=seed),
          "LogLinear_N_x": lambda: LogLinear().fit(tr, fhat),
          "GBR_tuned": lambda: GBRTuned().fit(tr, fhat, seed=seed)}
    return {k: mk[k]() for k in which}


def iqr(a):
    a = np.asarray(a); return f"{np.median(a):.3f} [{np.quantile(a, .25):.3f}; {np.quantile(a, .75):.3f}]"


# --------------------------------------------------------------------------- E2 extended
def e2_extended(pool, test, n_train=150, n_seeds=20):
    res = {k: {"EF": [], "RMSE_true": []} for k in E2_MODELS + NEW}
    best = []
    for sd in range(n_seeds):
        rng = np.random.default_rng(100 + sd)                   # same training sets as E2
        tr = pool.subset(rng.choice(len(pool), n_train, replace=False))
        M = fit_all(tr, seed=sd, which=E2_MODELS); M.update(fit_new(tr, sd))
        for k, m in M.items():
            p = m.predict(test)
            res[k]["EF"].append(error_factor(p, test.y)); res[k]["RMSE_true"].append(rmse(p, test.y_true))
        best.append(M["GBR_tuned"].best)
        log(f"E2 extended, seed {sd}: tau(x) {res['LSE_dt']['RMSE_true'][-1]:.3f}  equal-delay {res['EqualDelay_dt']['RMSE_true'][-1]:.3f}"
            f"  loglin {res['LogLinear_N_x']['RMSE_true'][-1]:.3f}  GB tuned {res['GBR_tuned']['RMSE_true'][-1]:.3f}")
    p_sig = signature_reference(test)
    sig = {"EF": error_factor(p_sig, test.y), "RMSE_true": rmse(p_sig, test.y_true),
           "bias_true": float(np.mean(p_sig - test.y_true))}
    return {"table": {k: {m: iqr(v[m]) for m in v} for k, v in res.items()}, "raw": res,
            "signature_reference": sig, "gb_tuned_best_params": best}


# --------------------------------------------------------------------------- distribution of x
def x_distribution(pool):
    blasts = simulate_catalog(3000, 999, SiteParams())          # same test bank as E2
    d = pack(blasts); x = d.dt * FreqLaw().fit(pool).predict(d.lnDc)
    g = np.array([np.log(b.ppv_true) - b.s_true.max() for b in blasts])   # ln PPV - max_i s_i
    bins = [(0, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 10)]
    return {"x_quantiles_5_25_50_75_95": [round(float(q), 2) for q in np.quantile(x, [.05, .25, .5, .75, .95])],
            "frac_x_gt_1": round(float(np.mean(x > 1)), 3), "frac_x_lt_0.5": round(float(np.mean(x < 0.5)), 3),
            "destructive_frac": round(float(np.mean(g < 0)), 3),
            "destructive_median_lnratio": round(float(np.median(g[g < 0])), 3),
            "destructive_q05_lnratio": round(float(np.quantile(g[g < 0], 0.05)), 3),
            "destructive_frac_by_x": {f"{a}-{b}": round(float(np.mean(g[(x >= a) & (x < b)] < 0)), 3) for a, b in bins}}


# --------------------------------------------------------------------------- E8, sensitivity to the generator
SCEN = {"baseline": {}, "zeta=0.06": {"zeta": 0.06}, "zeta=0.25": {"zeta": 0.25},
        "f0=25 Hz": {"f0": 25.0}, "f0=70 Hz": {"f0": 70.0}, "gamma=0.20": {"gamma": 0.20}, "gamma=0.50": {"gamma": 0.50}}
E8_MODELS = ["USBM_max", "GBR_res", "LSE_max", "LSE_const", "LSE_dt"]


def e8_generator(n_train=150, n_seeds=10):
    out = {}
    for name, kw in SCEN.items():
        sp = SiteParams(**kw)
        pool = pack(simulate_catalog(4000, 1, sp)); test = pack(simulate_catalog(2000, 999, sp))
        res = {k: [] for k in E8_MODELS + ["EqualDelay_dt"]}
        for sd in range(n_seeds):
            rng = np.random.default_rng(100 + sd)
            tr = pool.subset(rng.choice(len(pool), n_train, replace=False))
            M = fit_all(tr, seed=sd, which=E8_MODELS); M.update(fit_new(tr, sd, which=["EqualDelay_dt"]))
            for k, m in M.items():
                res[k].append(rmse(m.predict(test), test.y_true))
        x = test.dt * FreqLaw().fit(pool).predict(test.lnDc)
        out[name] = {"median_RMSE_true": {k: round(float(np.median(v)), 3) for k, v in res.items()},
                     "x_median": round(float(np.median(x)), 2), "frac_x_gt_1": round(float(np.mean(x > 1)), 2)}
        log(f"E8 {name}: {out[name]}")
    return out


if __name__ == "__main__":
    R = {}
    pool, test = pack(simulate_catalog(20000, 1, SiteParams())), pack(simulate_catalog(3000, 999, SiteParams()))
    log("pools")
    R["x_distribution"] = x_distribution(pool); log(f"x_distribution {R['x_distribution']}")
    R["E2_extended"] = e2_extended(pool, test); log("E2_extended done")
    old = json.load(open("results.json"))["E2"]["table"]
    R["E2_extended"]["check_against_results_json"] = {k: {"now": R["E2_extended"]["table"][k]["RMSE_true"], "E2": old[k]["RMSE_true"]}
                                             for k in E2_MODELS if k in old}
    json.dump(R, open("results_baselines.json", "w"), indent=1, default=float)
    R["E8_generator"] = e8_generator(); log("E8_generator done")
    json.dump(R, open("results_baselines.json", "w"), indent=1, default=float)
    log("saved results_baselines.json")
