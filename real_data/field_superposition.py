"""Field analyses: signature-hole superposition as a competitor, statistical superposition, robustness.

1. Signature-hole superposition as a competitor in the pilot: the recorded signature hole (event 2)
   superposed N times at the nominal 25 ms, (a) identical copies, (b) with a 2-ms scatter of the
   arrival times, (c) statistical superposition (Blair 1999): log-normal amplitude scatter sigma_a
   between holes plus the 2-ms scatter. Predictions for the pilot pairs and metrics.
2. Site curve tau(x): the same superpositions for N = 15 with the delay swept from 0 to 120 ms.
3. Between-hole scatter of the single holes (event 1): residuals of the site law split into hole,
   station and within-station parts.
4. Larger blasts (events 5 and 6) out of sample:
   a. uncertainty of the site law: cluster bootstrap over the ten holes of event 1 (and, as a
      variant, also over the four pilot blasts), with the temperature and the bias refitted on the
      pilot in each replicate;
   b. attenuation exponent fitted only on the records at 200 m or more;
   c. effective number of overlapping delays, N_ef = min(N, T / dt), for T = 1, 2 and 5 s;
   d. alternative model: statistical maximum of N independent holes, ln PPV = s + sigma * m_N,
      with m_N the expected maximum of N standard normal variables and sigma fitted on the pilot.

Reads field_pilot_pairs.csv (from field_pilot.py), real_results.json and extra_blasts.csv.
Usage (from code/real_data/): python field_superposition.py <Waveform-Simulation-PPV-main>
Writes field_superposition_results.json, field_superposition_sweep.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.signal import fftconvolve

REPO = sys.argv[1] if len(sys.argv) > 1 else 'Waveform-Simulation-PPV-main'
SEG = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_signature')
DT = 0.025
T = pd.read_csv('field_pilot_pairs.csv'); X = pd.read_csv('extra_blasts.csv')
LAW = json.load(open('real_results.json'))['law']
m30 = (T.D >= 30).values
idx = {(e['rec'], e['blast']): e for e in json.load(open(os.path.join(SEG, 'index.json')))}
OUT = {}
rng = np.random.default_rng(2026)


def comps(rec, blast):
    d = np.genfromtxt(os.path.join(SEG, f'{rec}_{blast}.csv'), delimiter=',', names=True)
    fs = idx[(rec, blast)]['fs_hz']
    return [d[c] - np.mean(d[c][:int(0.3 * fs)]) for c in ('Tran_mmps', 'Vert_mmps', 'Long_mmps')], fs


def metrics(e):
    e = np.asarray(e)
    return dict(EF=round(float(np.exp(np.median(np.abs(e)))), 2), RMSE=round(float(np.sqrt(np.mean(e ** 2))), 2),
                bias=round(float(e.mean()), 2))


def sup_ppv(C, fs, times, amps):
    """Peak of the superposition of the three components shifted to `times` and scaled by `amps`."""
    k = np.round(np.asarray(times) * fs).astype(int); k -= k.min()
    h = np.zeros(k.max() + 1); np.add.at(h, k, amps)
    return max(np.abs(fftconvolve(c, h)).max() for c in C)


def tau_sup(C, fs, p1, N, dt, sigma_a=0.0, jitter=0.0, R=1):
    """Mean of ln(PPV_N / PPV_1) / ln N over R realizations."""
    base = np.arange(N) * dt
    if sigma_a == 0 and jitter == 0:
        return np.log(sup_ppv(C, fs, base, np.ones(N)) / p1) / np.log(N)
    v = [np.log(sup_ppv(C, fs, base + rng.normal(0, jitter, N), np.exp(rng.normal(0, sigma_a, N))) / p1)
         for _ in range(R)]
    return float(np.mean(v)) / np.log(N)


# ------------------------------------------------------------------ 3. between-hole scatter (event 1)
xl = pd.read_excel(os.path.join(REPO, '1.Data', 'inputs', 'blast_data.xlsx'))
xl['ppv'] = xl[['vt', 'vv', 'vl']].max(axis=1)
A = xl[(xl.Local.str.startswith('Area_A')) & (xl['Nº de furos'] == 1) & (xl.Local != 'Area_A_Signature')].copy()
A['lnS'] = np.log(A['Distância'] / A['Q/retardo'] ** 0.5); A['y'] = np.log(A.ppv)
A['r'] = A.y - (LAW['lnK'] - LAW['beta'] * A.lnS)
hole = A.groupby('Local').r.transform('mean'); stat = A.groupby('REC').r.transform('mean')
inter = A.r - hole - stat + A.r.mean()
nh, ns = A.Local.nunique(), A.REC.nunique()
within = A.r - stat
SIG1 = float(np.sqrt((within ** 2).sum() / (len(A) - ns - 2)))
OUT['event1_scatter'] = {'hole_spacing_m': 4, 'n_holes': nh, 'n_stations': ns,
                         'residual_sd': round(float(A.r.std(ddof=2)), 3),
                         'within_station_sd (between holes at a station)': round(SIG1, 3),
                         'hole_effect_sd': round(float(A.groupby('Local').r.mean().std()), 3),
                         'station_effect_sd': round(float(A.groupby('REC').r.mean().std()), 3),
                         'hole_x_station_sd': round(float(np.sqrt((inter ** 2).sum() / ((nh - 1) * (ns - 1)))), 3)}

# ------------------------------------------------------------------ 1. superposition as a competitor (pilot)
stations = sorted(T.rec.unique())
SIG = {}
for r in stations:
    C, fs = comps(r, 'Signature'); SIG[r] = (C, fs, max(np.abs(c).max() for c in C))
SIGMAS = (0.0, 0.2, 0.4, 0.6, 0.8, round(SIG1, 2))
tab = []
for r in stations:
    C, fs, p1 = SIG[r]
    for N in (6, 15):
        row = dict(rec=r, N=N, exact=tau_sup(C, fs, p1, N, DT))
        for sa in SIGMAS:
            row[f'stat_{sa}'] = tau_sup(C, fs, p1, N, DT, sigma_a=sa, jitter=0.002, R=300)
        tab.append(row)
S = pd.DataFrame(tab)
OUT['superposition_25ms'] = {c: round(float(S[c].mean()), 3) for c in S.columns if c not in ('rec', 'N')}
OUT['superposition_25ms']['note'] = 'mean over stations and N of tau = mean ln(PPV_N/PPV_1)/ln N; stat_s = amplitude scatter s + 2 ms'
P = T[m30].copy()
P = P.merge(S, on=['rec', 'N'], how='left')
res = {'n_pairs': int(len(P)), 'observed_tau_mean': round(float(P.tau.mean()), 3)}
for c in ['exact'] + [f'stat_{sa}' for sa in SIGMAS]:
    res[c] = metrics(P.ref + P[c] * P.lnN - P.y)
# sigma_a that reproduces the observed mean tau (interpolated)
sig_grid = np.array(SIGMAS[:5]); tau_grid = np.array([S[f'stat_{sa}'].mean() for sa in SIGMAS[:5]])
res['sigma_a_matching_observed_tau'] = round(float(np.interp(P.tau.mean(), tau_grid, sig_grid)), 2) \
    if tau_grid.min() <= P.tau.mean() <= tau_grid.max() else None
OUT['pilot_superposition_competitor'] = res

# ------------------------------------------------------------------ 2. site curve tau(dt), N = 15
s_star = res['sigma_a_matching_observed_tau'] or SIG1
rows = []
f_sig = T.groupby('rec').f_sig.first()
for r in stations:
    C, fs, p1 = SIG[r]
    for dt in np.arange(0.0, 0.1201, 0.0025):
        rows.append(dict(rec=r, dt_ms=round(dt * 1e3, 1), x=dt * f_sig[r],
                         tau_exact=tau_sup(C, fs, p1, 15, dt),
                         tau_stat=tau_sup(C, fs, p1, 15, dt, sigma_a=s_star, jitter=0.002, R=80)))
SW = pd.DataFrame(rows); SW.to_csv('field_superposition_sweep.csv', index=False)
OUT['tau_sweep'] = {'sigma_a_used': s_star,
                    'pilot_x_range': [round(float(T.x[m30].min()), 2), round(float(T.x[m30].max()), 2)],
                    'median_over_stations_by_dt': SW.groupby('dt_ms')[['tau_exact', 'tau_stat']].median().round(3).iloc[::4].to_dict()}

# ------------------------------------------------------------------ 4. larger blasts
y_p, lnN_p, D_p = T.y.values, T.lnN.values, T.D.values
yx, lnNx = np.log(X.ppv_mm_s.values), np.log(X.N_holes.values)
ev = X.event.values


def fit_law(a):
    M = np.column_stack([np.ones(len(a)), a.lnS.values])
    c, mb = np.linalg.lstsq(M, a.y.values, rcond=None)[0]
    return c, -mb


def evaluate(lnK, beta, pilot_mask=m30, lnN_x=lnNx):
    law_p = lnK - beta * np.log(D_p / 153.0 ** 0.5)
    rp = (y_p - law_p)[pilot_mask]; lp = lnN_p[pilot_mask]
    tau = np.sum(rp * lp) / np.sum(lp ** 2); c = rp.mean()
    s = lnK - beta * np.log(X.D_m.values) + 0.5 * beta * np.log(X.W_delay_kg.values)
    return tau, c, {'attention': s + tau * lnN_x - yx, 'constant bias': s + c - yx, 'W per delay': s - yx}


def summary(E):
    return {k: {e: metrics(v[ev == e]) for e in np.unique(ev)} | {'all': metrics(v)} for k, v in E.items()}


tau0, c0, E0 = evaluate(LAW['lnK'], LAW['beta'])
OUT['larger_reference'] = {'tau': round(tau0, 3), 'c': round(c0, 3), 'metrics': summary(E0)}

# a. bootstrap
holes = A.Local.unique(); blasts = T.blast.unique()
boot = {'site law': [], 'site law + pilot blasts': []}
for variant in boot:
    for _ in range(2000):
        hs = rng.choice(holes, len(holes), replace=True)
        Ab = pd.concat([A[A.Local == h] for h in hs])
        lnK, beta = fit_law(Ab)
        mask = m30.copy()
        if variant != 'site law':
            bs = rng.choice(blasts, len(blasts), replace=True)
            w = np.array([np.sum(bs == b) for b in T.blast])         # blast weights as repetition
            mask = m30 & (w > 0)
            # repeat rows by weight
            rep = np.repeat(np.arange(len(T)), w)
            rep = rep[m30[rep]]
            law_p = lnK - beta * np.log(D_p / 153.0 ** 0.5)
            rp = (y_p - law_p)[rep]; lp = lnN_p[rep]
            tau = np.sum(rp * lp) / np.sum(lp ** 2); c = rp.mean()
            s = lnK - beta * np.log(X.D_m.values) + 0.5 * beta * np.log(X.W_delay_kg.values)
            E = {'attention': s + tau * lnNx - yx, 'constant bias': s + c - yx}
        else:
            tau, c, E = evaluate(lnK, beta)
        rec_ = dict(lnK=lnK, beta=beta, tau=tau, c=c)
        for e in np.unique(ev):
            for k in ('attention', 'constant bias'):
                rec_[f'{e}|{k}|bias'] = E[k][ev == e].mean()
                rec_[f'{e}|{k}|EF'] = np.exp(np.median(np.abs(E[k][ev == e])))
        boot[variant].append(rec_)
OUT['bootstrap'] = {}
for variant, L in boot.items():
    B = pd.DataFrame(L); q = lambda v: [round(float(np.quantile(v, .05)), 2), round(float(np.quantile(v, .95)), 2)]
    o = {'n': len(B), 'beta_90': q(B.beta), 'tau_90': q(B.tau), 'c_90': q(B.c)}
    for e in np.unique(ev):
        for k in ('attention', 'constant bias'):
            o[f'{e} {k} bias 90%'] = q(B[f'{e}|{k}|bias'])
            o[f'{e} {k} EF 90%'] = q(B[f'{e}|{k}|EF'])
        o[f'{e} P(EF attention < EF bias)'] = round(float(np.mean(B[f'{e}|attention|EF'] < B[f'{e}|constant bias|EF'])), 3)
        o[f'{e} P(|bias attention| < |bias constant|)'] = round(float(np.mean(np.abs(B[f'{e}|attention|bias']) < np.abs(B[f'{e}|constant bias|bias']))), 3)
    OUT['bootstrap'][variant] = o

# b. beta from records at 200 m or more
Af = A[A['Distância'] >= 200]
lnK_f, beta_f = fit_law(Af)
tau_f, c_f, E_f = evaluate(lnK_f, beta_f)
OUT['beta_far_records'] = {'n': int(len(Af)), 'lnK': round(lnK_f, 2), 'beta': round(beta_f, 2), 'tau': round(tau_f, 3),
                           'c': round(c_f, 3), 'metrics': summary(E_f)}

# c. effective number of delays
OUT['N_effective'] = {}
for Tdur in (1.0, 2.0, 5.0):
    Nef = np.minimum(X.N_holes.values, Tdur / DT)
    _, _, E_n = evaluate(LAW['lnK'], LAW['beta'], lnN_x=np.log(Nef))
    s = LAW['lnK'] - LAW['beta'] * np.log(X.D_m.values) + 0.5 * LAW['beta'] * np.log(X.W_delay_kg.values)
    OUT['N_effective'][f'T = {Tdur:g} s'] = {'N_ef': sorted(set(Nef.astype(int).tolist())),
                                             'attention': {e: metrics(E_n['attention'][ev == e]) for e in np.unique(ev)},
                                             'implied tau': {e: [round(float(v.min()), 2), round(float(v.max()), 2)]
                                                             for e, v in pd.Series((yx - s) / np.log(Nef)).groupby(ev)}}

# d. statistical maximum of N independent holes
zz = rng.standard_normal((4000, 1000))
mN = lambda N: 0.0 if N == 1 else float(np.mean(np.max(zz[:, :int(N)], axis=1)))
m_p = np.array([mN(n) for n in T.N]); m_x = np.array([mN(n) for n in X.N_holes])
law_p = LAW['lnK'] - LAW['beta'] * np.log(D_p / 153.0 ** 0.5)
rp = (y_p - law_p)[m30]
sig_hat = float(np.sum(rp * m_p[m30]) / np.sum(m_p[m30] ** 2))
s = LAW['lnK'] - LAW['beta'] * np.log(X.D_m.values) + 0.5 * LAW['beta'] * np.log(X.W_delay_kg.values)
E_m = s + sig_hat * m_x - yx
# pilot, LOBO, both references
lobo = {}
for refname in ('law', 'ref'):
    p = np.empty(len(T))
    for b in blasts:
        tr = (T.blast != b).values & m30; te = (T.blast == b).values
        r_ = y_p[tr] - T[refname].values[tr]
        p[te] = T[refname].values[te] + np.sum(r_ * m_p[tr]) / np.sum(m_p[tr] ** 2) * m_p[te]
    lobo[refname] = metrics((p - y_p)[m30])
OUT['statistical_maximum'] = {'m_N': {int(n): round(mN(n), 3) for n in (6, 15, 185, 991)},
                              'sigma_fitted_on_pilot': round(sig_hat, 3), 'sigma_event1_within_station': round(SIG1, 3),
                              'pilot_LOBO_site_law': lobo['law'], 'pilot_LOBO_signature': lobo['ref'],
                              'larger': {e: metrics(E_m[ev == e]) for e in np.unique(ev)} | {'all': metrics(E_m)}}

json.dump(OUT, open('field_superposition_results.json', 'w'), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
