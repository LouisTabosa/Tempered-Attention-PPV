"""Synthetic analyses of the control variable of the temperature and of a generator with a long coda.

S1  Control variable of the temperature. In the generator, the signature decays with the time
    constant T_d = 1 / (2 pi zeta f), so the delay relative to the decay time is u = dt / T_d = 2 pi zeta x,
    with x = dt f the delay in cycles. For a fixed zeta the two are proportional; varying zeta tells
    which one controls tau.
    a) empirical tau of 3000 noise-free blasts for zeta = 0.06, 0.12 and 0.25 (as in E5), with a single
       sigmoid tau(v) = 1 / (1 + exp(-(a - b v))) fitted to the pooled blasts for v = x and v = u, and
       binned medians for the figure;
    b) a bank where zeta varies between blasts (log-uniform, 0.05 to 0.30): the law with tau(x), with
       tau(u) and with a constant tau, 150 training blasts and 10 seeds.
S2  Generator with a long coda. Each group's waveform is the damped sinusoid of the generator plus a
    band-limited noise coda, independent between groups, with an exponential envelope of level r and
    decay time T_c drawn for each blast (r 0.15 to 0.35 of the pulse peak, T_c 0.2 to 1.0 s,
    log-uniform), so that the 5-95% energy duration of a single signature spans about 0.2 to 0.9 s,
    as in the field. E2-like comparison (150 training blasts, 10 seeds) and E5-like temperature
    against the delay in cycles.

S3  Operational delay over duration, u_op = dt / T_5-95, for the baseline generator and the long coda (control_duration.csv).

Usage (from code/):  python experiments_control_coda.py   -> results_control_coda.json, control_collapse.csv, coda_tau.csv, control_duration.csv
"""
from __future__ import annotations
import json, time
from dataclasses import dataclass
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from ppv_attention import *   # noqa: F403
from experiments_baselines import fit_new

T0 = time.time()
def log(m): print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)
OUT = {}
MODELS = ["USBM_max", "GBR_res", "LSE_max", "LSE_const", "LSE_dt"]


def x_true(d, sp):
    return d.dt * sp.f0 * (np.exp(d.lnDc) / 100.0) ** (-sp.gamma)


def emp_tau(blasts):
    return np.array([empirical_tau(b.s_true, np.log(b.ppv_true)) for b in blasts])


def sig_fit(v, t):
    loss = lambda p: np.mean((t - expit(p[0] - p[1] * v)) ** 2)
    r = minimize(loss, [1.0, 1.0], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
    return r.x, float(np.sqrt(r.fun))


# --------------------------------------------------------------------------- S1a
def s1a():
    rows, fits, V = [], {}, {"x": [], "u": [], "tau": [], "zeta": []}
    for z in (0.06, 0.12, 0.25):
        sp = SiteParams(zeta=z)
        bl = simulate_catalog(3000, 7, sp); d = pack(bl)
        t = emp_tau(bl); x = x_true(d, sp); u = 2 * np.pi * z * x
        V["x"] += list(x); V["u"] += list(u); V["tau"] += list(t); V["zeta"] += [z] * len(t)
        for vname, v in (("x", x), ("u", u)):
            p, e = sig_fit(v, t); fits[f"zeta={z}|{vname}"] = {"a": round(p[0], 3), "b": round(p[1], 3), "rmse": round(e, 4)}
            edges = np.quantile(v, np.linspace(0, 1, 21))
            for a, b in zip(edges[:-1], edges[1:]):
                m = (v >= a) & (v <= b)
                rows.append(dict(zeta=z, var=vname, v_mid=float(np.median(v[m])), tau_med=float(np.median(t[m])),
                                 tau_q25=float(np.quantile(t[m], .25)), tau_q75=float(np.quantile(t[m], .75))))
        log(f"S1a zeta={z}: median tau {np.median(t):.3f}")
    pd.DataFrame(rows).to_csv("control_collapse.csv", index=False)
    V = {k: np.array(v) for k, v in V.items()}
    pooled = {}
    for vname in ("x", "u"):
        p, e = sig_fit(V[vname], V["tau"])
        sep = np.sqrt(np.mean([fits[f"zeta={z}|{vname}"]["rmse"] ** 2 for z in (0.06, 0.12, 0.25)]))
        # spread across zeta of the fitted curves on the common range
        g = np.linspace(np.quantile(V[vname], .05), np.quantile(V[vname], .95), 100)
        curves = np.array([expit(fits[f"zeta={z}|{vname}"]["a"] - fits[f"zeta={z}|{vname}"]["b"] * g) for z in (0.06, 0.12, 0.25)])
        pooled[vname] = {"a": round(p[0], 3), "b": round(p[1], 3), "rmse_pooled": round(e, 4),
                         "rmse_separate": round(float(sep), 4),
                         "mean_sd_between_zeta_curves": round(float(curves.std(0).mean()), 4)}
    return {"per_zeta": fits, "pooled": pooled}


# --------------------------------------------------------------------------- S1b
@dataclass
class DataZ(Data):
    zf: np.ndarray = None      # 2 pi zeta of each blast, so that u = dt f 2 pi zeta = dt / T_d

    def subset(self, idx):
        return DataZ(**{k: getattr(self, k)[idx] for k in self.__dataclass_fields__})


def packz(blasts, zetas):
    d = pack(blasts)
    return DataZ(**{k: getattr(d, k) for k in d.__dataclass_fields__}, zf=2 * np.pi * np.asarray(zetas))


class LSEu(LSEAttention):
    """Proposed law with tau(u), u = dt / T_d (delay relative to the decay time of the signature)."""
    def tau(self, th, d):
        if self.mode != "dt":
            return super().tau(th, d)
        r = self._unpack(th)[3]
        return TAU_MIN + (1 - TAU_MIN) * expit(r[0] - r[1] * d.dt * self.fhat.predict(d.lnDc) * d.zf)


def mixed_bank(n, seed):
    rng = np.random.default_rng(seed)
    z = np.exp(rng.uniform(np.log(0.05), np.log(0.30), n))
    bl = [simulate_blast(rng, SiteParams(zeta=float(zz))) for zz in z]
    return packz(bl, z)


def s1b(n_seeds=10, n_train=150):
    pool, test = mixed_bank(4000, 11), mixed_bank(2000, 999)
    log("S1b banks")
    res = {k: [] for k in ("USBM_max", "LSE_const", "LSE_dt (x)", "LSE_dt (u)")}
    for sd in range(n_seeds):
        rng = np.random.default_rng(100 + sd)
        tr = pool.subset(rng.choice(len(pool), n_train, replace=False))
        fh = FreqLaw().fit(tr)
        M = {"USBM_max": USBM("max").fit(tr), "LSE_const": LSEAttention("const").fit(tr, fh, seed=sd),
             "LSE_dt (x)": LSEAttention("dt").fit(tr, fh, seed=sd), "LSE_dt (u)": LSEu("dt").fit(tr, fh, seed=sd)}
        for k, m in M.items():
            res[k].append(rmse(m.predict(test), test.y_true))
        log(f"S1b seed {sd}: " + "  ".join(f"{k} {v[-1]:.3f}" for k, v in res.items()))
    return {"median_RMSE_true": {k: round(float(np.median(v)), 3) for k, v in res.items()},
            "iqr": {k: [round(float(np.quantile(v, .25)), 3), round(float(np.quantile(v, .75)), 3)] for k, v in res.items()}}


# --------------------------------------------------------------------------- S2
def _band_noise(rng, n, fs, f):
    w = np.fft.rfft(rng.standard_normal(n)); fr = np.fft.rfftfreq(n, 1 / fs)
    w *= np.exp(-0.5 * ((fr - f) / (0.35 * f)) ** 2)
    y = np.fft.irfft(w, n); return y / np.sqrt(np.mean(y ** 2))


def coda_waveform(rng, t, f, zeta, phase, r, Tc):
    tt = np.clip(t, 0, None)
    pulse = np.where(t >= 0, np.exp(-zeta * 2 * np.pi * f * tt) * np.sin(2 * np.pi * f * tt + phase), 0.0)
    pulse /= np.max(np.abs(pulse))
    env = np.where(t >= 0, r * (1 - np.exp(-tt / 0.02)) * np.exp(-tt / Tc), 0.0)
    return pulse + env * _band_noise(rng, t.size, 1 / (t[1] - t[0]), f)


def simulate_blast_coda(rng, sp=SiteParams()):
    N = int(rng.integers(5, 41)); dt = rng.uniform(0.0, 0.120)
    Dc = float(np.exp(rng.uniform(np.log(80), np.log(1500))))
    W = np.clip(rng.lognormal(np.log(150), 0.5, size=N), 30, 800)
    r = rng.uniform(0.15, 0.35); Tc = float(np.exp(rng.uniform(np.log(0.2), np.log(1.0))))
    xg = (np.arange(N) - (N - 1) / 2) * sp.spacing
    th = rng.uniform(0, np.pi); D = np.hypot(Dc * np.cos(th) - xg, Dc * np.sin(th))
    s = np.log(sp.K) - sp.beta * np.log(D) + sp.alpha * sp.beta * np.log(W) + rng.normal(0, sp.sigma_group, N)
    f = sp.f0 * (D / 100.0) ** (-sp.gamma) * np.exp(rng.normal(0, sp.sigma_freq, N))
    ph = rng.normal(0, sp.sigma_phase, N)
    t_arr = np.arange(N) * dt + rng.normal(0, sp.timing_scatter, N) + D / sp.c; t_arr -= t_arr.min()
    t = np.arange(0, t_arr.max() + max(0.8, 5 * Tc), 1 / sp.fs)
    total = np.zeros(t.size)
    for i in range(N):
        y = coda_waveform(rng, t - t_arr[i], f[i], sp.zeta, ph[i], r, Tc)
        total += np.exp(s[i]) * y / np.max(np.abs(y))
    ppv_true = float(np.abs(total).max())
    spec = np.abs(np.fft.rfft(total)); fr = np.fft.rfftfreq(t.size, 1 / sp.fs)
    return Blast(D=D, W=W, dt=dt, Dc=Dc, s_true=s, ppv_true=ppv_true, ppv_obs=ppv_true * np.exp(rng.normal(0, sp.sigma_site)),
                 f_dom=float(fr[1:][np.argmax(spec[1:])])), r, Tc


def coda_durations(n=400, seed=5, sp=SiteParams()):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        r = rng.uniform(0.15, 0.35); Tc = float(np.exp(rng.uniform(np.log(0.2), np.log(1.0))))
        f = sp.f0 * (np.exp(rng.uniform(np.log(80), np.log(1500))) / 100.0) ** (-sp.gamma)
        t = np.arange(-0.2, 5 * Tc + 0.5, 1 / sp.fs)
        y = coda_waveform(rng, t, f, sp.zeta, rng.normal(0, sp.sigma_phase), r, Tc)
        e = np.cumsum(y ** 2); e /= e[-1]
        out.append(t[np.searchsorted(e, 0.95)] - t[np.searchsorted(e, 0.05)])
    return np.array(out)


def s2(n_seeds=10, n_train=150):
    dur = coda_durations()
    rng = np.random.default_rng(1); pool_b = [simulate_blast_coda(rng)[0] for _ in range(4000)]
    rng = np.random.default_rng(999); test_b = [simulate_blast_coda(rng)[0] for _ in range(2000)]
    pool, test = pack(pool_b), pack(test_b)
    log("S2 banks")
    res = {k: [] for k in MODELS + ["EqualDelay_dt"]}
    for sd in range(n_seeds):
        rng = np.random.default_rng(100 + sd)
        tr = pool.subset(rng.choice(len(pool), n_train, replace=False))
        M = fit_all(tr, seed=sd, which=MODELS); M.update(fit_new(tr, sd, which=["EqualDelay_dt"]))
        for k, m in M.items():
            res[k].append(rmse(m.predict(test), test.y_true))
        log(f"S2 seed {sd}: " + "  ".join(f"{k} {v[-1]:.3f}" for k, v in res.items()))
    sp = SiteParams(); x = x_true(test, sp); t = emp_tau(test_b)
    edges = np.arange(0, 3.01, 0.2)
    rows = [dict(x_mid=0.5 * (a + b), tau_med=float(np.median(t[(x >= a) & (x < b)])),
                 n=int(((x >= a) & (x < b)).sum())) for a, b in zip(edges[:-1], edges[1:]) if ((x >= a) & (x < b)).sum() > 10]
    pd.DataFrame(rows).to_csv("coda_tau.csv", index=False)
    N = test.mask.sum(1)
    return {"signature_duration_5_95_s": [round(float(q), 2) for q in np.quantile(dur, [.05, .25, .5, .75, .95])],
            "median_RMSE_true": {k: round(float(np.median(v)), 3) for k, v in res.items()},
            "iqr": {k: [round(float(np.quantile(v, .25)), 3), round(float(np.quantile(v, .75)), 3)] for k, v in res.items()},
            "tau_emp_median": round(float(np.median(t)), 3),
            "tau_emp_median_by_x": {f"{r['x_mid']:.1f}": round(r["tau_med"], 3) for r in rows},
            "tau_emp_median_x_lt_1_vs_gt_1": [round(float(np.median(t[x < 1])), 3), round(float(np.median(t[x >= 1])), 3)],
            "tau_emp_median_N_le_15_vs_gt_15": [round(float(np.median(t[N <= 15])), 3), round(float(np.median(t[N > 15])), 3)],
            # median delay in cycles with the frequency law fitted on the pool, as in E8 (experiments_baselines.py)
            "x_median_freqlaw": round(float(np.median(test.dt * FreqLaw().fit(pool).predict(test.lnDc))), 2)}


# --------------------------------------------------------------------------- S3
def s3():
    """Operational delay over duration, u_op = dt / T_5-95 (5-95% energy duration of a single signature),
    for the baseline generator (three dampings) and the generator with a long coda."""
    sp = SiteParams(); rng = np.random.default_rng(31)

    def dur(y, fs):
        e = np.cumsum(y ** 2); e /= e[-1]
        return (np.searchsorted(e, 0.95) - np.searchsorted(e, 0.05)) / fs

    k = {}
    for z in (0.06, 0.12, 0.25):                    # T_5-95 * f depends only on zeta (and phase)
        t = np.arange(0, 60, 1 / 200.0)             # time in cycles (f = 1), 200 samples per cycle
        k[z] = float(np.mean([dur(np.exp(-z * 2 * np.pi * t) * np.sin(2 * np.pi * t + rng.normal(0, sp.sigma_phase)), 200.0)
                              for _ in range(200)]))
    C = pd.read_csv("control_collapse.csv"); C = C[C["var"] == "x"].copy()
    C["u_op"] = C.v_mid / C.zeta.map(k)
    rows = [dict(source=f"zeta={z}", u_mid=r.u_op, tau_med=r.tau_med) for z in k for r in C[C.zeta == z].itertuples()]
    fits = json.load(open("results_control_coda.json"))["S1a"]["per_zeta"]
    sig_op = {f"zeta={z}": {"a": fits[f"zeta={z}|x"]["a"], "b": round(fits[f"zeta={z}|x"]["b"] * k[z], 3)} for z in k}
    g = np.linspace(0.02, 1.5, 100)
    curves = np.array([expit(v["a"] - v["b"] * g) for v in sig_op.values()])
    # long coda: regenerate the test bank of S2 with its coda parameters
    rng2 = np.random.default_rng(999); bl, T = [], []
    rngd = np.random.default_rng(32)
    for _ in range(2000):
        b, r, Tc = simulate_blast_coda(rng2)
        f = sp.f0 * (b.Dc / 100.0) ** (-sp.gamma)
        t = np.arange(-0.05, 5 * Tc + 0.5, 1 / sp.fs)
        T.append(dur(coda_waveform(rngd, t, f, sp.zeta, 0.0, r, Tc), sp.fs)); bl.append(b)
    T = np.array(T); u = np.array([b.dt for b in bl]) / T; t_emp = emp_tau(bl)
    edges = np.quantile(u, np.linspace(0, 1, 21))
    for a, b_ in zip(edges[:-1], edges[1:]):
        m = (u >= a) & (u <= b_)
        rows.append(dict(source="long coda", u_mid=float(np.median(u[m])), tau_med=float(np.median(t_emp[m]))))
    pd.DataFrame(rows).to_csv("control_duration.csv", index=False)
    lo = (u >= 0.03) & (u <= 0.13)
    return {"k_zeta_T595_times_f": {str(z): round(v, 3) for z, v in k.items()},
            "sigmoid_in_u_op": sig_op,
            "mean_sd_between_zeta_curves_u_op_0.02_1.5": round(float(curves.std(0).mean()), 4),
            "baseline_tau_at_u_op_0.03_0.13": {f"zeta={z}": [round(float(expit(v["a"] - v["b"] * uu)), 2) for uu in (0.03, 0.13)]
                                               for z, v in zip(k, sig_op.values())},
            "long_coda_T595_s_quantiles": [round(float(q), 2) for q in np.quantile(T, [.05, .5, .95])],
            "long_coda_median_tau_u_op_0.03_0.13": round(float(np.median(t_emp[lo])), 3), "long_coda_n_in_range": int(lo.sum())}


if __name__ == "__main__":
    import os, sys
    parts = sys.argv[1:] or ["S2", "S1a", "S1b", "S3"]    # e.g. python experiments_control_coda.py S1b
    if os.path.exists("results_control_coda.json"):
        OUT.update(json.load(open("results_control_coda.json")))
    for part, fn in (("S2", s2), ("S1a", s1a), ("S1b", s1b), ("S3", s3)):
        if part in parts:
            OUT[part] = fn(); log(f"{part} done")
            json.dump(OUT, open("results_control_coda.json", "w"), indent=1, default=float)
    json.dump(OUT, open("results_control_coda.json", "w"), indent=1, default=float)
    log("saved results_control_coda.json")
