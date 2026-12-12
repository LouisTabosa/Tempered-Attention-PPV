"""Field analyses of the pilot: signature-hole superposition, temperature against delay, sensitivity, larger blasts.

1. Superposition of the recorded signature hole at each station with the nominal inter-hole
   delay of the mine (25 ms; 17 and 42 ms as sensitivity), with and without a 2-ms jitter that
   stands for the travel-time differences across the pattern -> temperature implied by
   superposition, tau_sup = ln(PPV_N / PPV_1) / ln N.
2. Temperature against the delay in cycles, x = 0.025 s * f_c, and an exact permutation test
   of the Spearman correlation that permutes the station frequencies (the pairs share stations).
3. Sensitivity to the charge exponent alpha of the site law (0.3 to 0.7) and to the PPV
   definition (peak vector sum instead of the largest component).
4. Out-of-sample check with two larger blasts (events 5 and 6 of the article: 185 and 991 holes,
   one hole per delay; extra_blasts.csv): site law and tau or constant bias fitted on the pilot
   blasts (events 3 and 4 = Tests 2, 1, 3, 4 of Area A in the data package), no refit.

Reads pilot_eval.csv and real_results.json (from real_data_test.py) and extra_blasts.csv.
Usage (from code/real_data/): python field_pilot.py <Waveform-Simulation-PPV-main>
Writes field_pilot_results.json, field_pilot_pairs.csv, field_pilot_larger.csv and field_pilot_superposition.csv.
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr

REPO = sys.argv[1] if len(sys.argv) > 1 else 'Waveform-Simulation-PPV-main'
SEG = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_signature')
DT_NOM = 0.025
T = pd.read_csv('pilot_eval.csv'); R = json.load(open('real_results.json'))
X = pd.read_csv('extra_blasts.csv')
m30 = (T.D >= 30).values
idx = {(e['rec'], e['blast']): e for e in json.load(open(os.path.join(SEG, 'index.json')))}
OUT = {}


def comps(rec, blast):
    d = np.genfromtxt(os.path.join(SEG, f'{rec}_{blast}.csv'), delimiter=',', names=True)
    fs = idx[(rec, blast)]['fs_hz']
    return [d[c] - np.mean(d[c][:int(0.3 * fs)]) for c in ('Tran_mmps', 'Vert_mmps', 'Long_mmps')], fs


def metrics(e):
    e = np.asarray(e)
    return dict(EF=round(float(np.exp(np.median(np.abs(e)))), 2), RMSE=round(float(np.sqrt(np.mean(e ** 2))), 2),
                bias=round(float(e.mean()), 2))


def lobo(y, base, lnN, blast, kind, mask):
    p = np.empty(len(y))
    for b in np.unique(blast):
        tr = (blast != b) & mask; te = blast == b
        r = y[tr] - base[tr]
        p[te] = base[te] + (r.mean() if kind == 'bias' else np.sum(r * lnN[tr]) / np.sum(lnN[tr] ** 2) * lnN[te])
    return p


# ------------------------------------------------------------------ 1. superposition of the signature hole
stations = sorted(T.rec.unique())
rng = np.random.default_rng(0)
sup = []
for rec in stations:
    C, fs = comps(rec, 'Signature'); p1 = max(np.abs(c).max() for c in C)
    for N in (6, 15):
        for dt in (0.017, 0.025, 0.042):
            def ppv_sum(shifts):
                L = len(C[0]) + int(max(shifts)) + 1
                return max(np.abs(sum(np.pad(c, (s, L - len(c) - s)) for s in shifts)).max() for c in C)
            base = [int(round(i * dt * fs)) for i in range(N)]
            t0 = np.log(ppv_sum(base) / p1) / np.log(N)
            jit = []
            for _ in range(200):
                sh = np.array(base) + np.round(rng.normal(0, 0.002, N) * fs).astype(int)
                jit.append(np.log(ppv_sum(list(sh - sh.min())) / p1) / np.log(N))
            sup.append(dict(rec=rec, N=N, dt_ms=round(dt * 1e3), tau_sup=t0, tau_sup_jitter=float(np.median(jit))))
S = pd.DataFrame(sup)
OUT['superposition'] = {
    'by_dt_N_mean': {f'{dt} ms, N={N}': {'exact': round(g.tau_sup.mean(), 3), 'jitter 2 ms': round(g.tau_sup_jitter.mean(), 3),
                                         'station range': [round(g.tau_sup.min(), 2), round(g.tau_sup.max(), 2)]}
                     for (dt, N), g in S.groupby(['dt_ms', 'N'])},
    'per_station_25ms_N15': S[(S.dt_ms == 25) & (S.N == 15)].set_index('rec').tau_sup.round(3).to_dict()}
obs_tau_station = T[m30 & (T.N == 15)].groupby('rec').tau.mean()
OUT['superposition']['observed_tau_station_N15'] = obs_tau_station.round(3).to_dict()

# ------------------------------------------------------------------ 2. tau against x, station-permutation test
T['x'] = DT_NOM * T.f_sig
rho_obs = spearmanr(T.tau[m30], T.x[m30]).correlation
fst = T.groupby('rec').f_sig.first()
perm_rho = []
for perm in itertools.permutations(fst.values):
    mp = dict(zip(fst.index, perm))
    perm_rho.append(spearmanr(T.tau[m30], T.rec[m30].map(mp)).correlation)
perm_rho = np.array(perm_rho)
OUT['tau_vs_x'] = {'x_range': [round(T.x[m30].min(), 2), round(T.x[m30].max(), 2)],
                   'spearman': round(rho_obs, 3),
                   'p_station_permutation_two_sided': round(float(np.mean(np.abs(perm_rho) >= abs(rho_obs) - 1e-12)), 3),
                   'n_permutations': len(perm_rho)}

# ------------------------------------------------------------------ 3a. alpha sensitivity (site law refitted on the single holes)
xl = pd.read_excel(os.path.join(REPO, '1.Data', 'inputs', 'blast_data.xlsx'))
xl['ppv'] = xl[['vt', 'vv', 'vl']].max(axis=1)
A = xl[(xl.Local.str.startswith('Area_A')) & (xl['Nº de furos'] == 1) & (xl.Local != 'Area_A_Signature')]
y = T.y.values; lnN = T.lnN.values; bl = T.blast.values
alpha_tab = {}
for alpha in (0.3, 0.4, 0.5, 0.6, 0.7):
    Xa = np.column_stack([np.ones(len(A)), np.log(A['Distância'] / A['Q/retardo'] ** alpha)])
    lnK, mb = np.linalg.lstsq(Xa, np.log(A.ppv), rcond=None)[0]; beta = -mb
    law = lnK - beta * np.log(T.D.values / 153.0 ** alpha)
    tau_g = np.sum((y - law)[m30] * lnN[m30]) / np.sum(lnN[m30] ** 2)
    res = {'lnK': round(lnK, 2), 'beta': round(beta, 2), 'tau_global_site_law': round(tau_g, 3)}
    for k, p in [('W per delay', law), ('constant bias (LOBO)', lobo(y, law, lnN, bl, 'bias', m30)),
                 ('attention (LOBO)', lobo(y, law, lnN, bl, 'tau', m30))]:
        res[k] = metrics((p - y)[m30])
    s_x = lnK - beta * np.log(X.D_m) + alpha * beta * np.log(X.W_delay_kg)
    tau_imp = (np.log(X.ppv_mm_s) - s_x) / np.log(X.N_holes)
    res['extra_blasts_implied_tau'] = {b: [round(float(v.min()), 2), round(float(v.max()), 2)] for b, v in tau_imp.groupby(X.event)}
    c_a = float((y - law)[m30].mean())          # pilot constant bias and tau at this alpha, applied without refit
    yx = np.log(X.ppv_mm_s)
    preds = [('W per delay', s_x), ('constant bias (pilot)', s_x + c_a), ('attention, tau from pilot', s_x + tau_g * np.log(X.N_holes))]
    res['extra_blasts_out_of_sample'] = {k: metrics(p - yx) for k, p in preds}
    for b in X.event.unique():
        mb = (X.event == b).values
        res['extra_blasts_out_of_sample'][b] = {k: metrics((p - yx)[mb]) for k, p in preds}
    alpha_tab[alpha] = res
OUT['alpha_sensitivity'] = alpha_tab

# ------------------------------------------------------------------ 3b. peak vector sum instead of the largest component
beta = R['law']['beta']
pvs = {}
for rec, b in list(zip(T.rec, T.blast)) + [(r, 'Signature') for r in stations]:
    C, _ = comps(rec, b); pvs[(rec, b)] = np.sqrt(sum(c ** 2 for c in C)).max()
T['y_pvs'] = [np.log(pvs[(r, b)]) for r, b in zip(T.rec, T.blast)]
sig_pvs = {r: (np.log(pvs[(r, 'Signature')]), idx[(r, 'Signature')]['xlsx_geo']['dist_m']) for r in stations}
T['ref_pvs'] = [sig_pvs[r][0] - beta * np.log(d / sig_pvs[r][1]) for r, d in zip(T.rec, T.D)]
yp = T.y_pvs.values; rp = T.ref_pvs.values
OUT['pvs_signature_reference'] = {
    'tau_global': round(float(np.sum((yp - rp)[m30] * lnN[m30]) / np.sum(lnN[m30] ** 2)), 3),
    'W per delay': metrics((rp - yp)[m30]),
    'constant bias (LOBO)': metrics((lobo(yp, rp, lnN, bl, 'bias', m30) - yp)[m30]),
    'attention (LOBO)': metrics((lobo(yp, rp, lnN, bl, 'tau', m30) - yp)[m30])}

# ------------------------------------------------------------------ 4. larger blasts, out of sample (site law, alpha = 0.5)
lnK, beta = R['law']['lnK'], R['law']['beta']; ab = 0.5 * beta
r_site = (y - T.law.values)[m30]
tau_site = float(np.sum(r_site * lnN[m30]) / np.sum(lnN[m30] ** 2)); c_site = float(r_site.mean())
X['s'] = lnK - beta * np.log(X.D_m) + ab * np.log(X.W_delay_kg)
X['y'] = np.log(X.ppv_mm_s); X['lnN'] = np.log(X.N_holes)
P = {'W per delay': X.s, 'total W': X.s + ab * X.lnN, 'constant bias (pilot)': X.s + c_site,
     'attention, tau from pilot': X.s + tau_site * X.lnN}
OUT['extra_blasts'] = {'tau_site_pilot': round(tau_site, 3), 'c_site_pilot': round(c_site, 3),
                       'all (n=%d)' % len(X): {k: metrics(p - X.y) for k, p in P.items()}}
for b, g in X.groupby('event'):
    OUT['extra_blasts'][f'{b} (n={len(g)})'] = {k: metrics((p - X.y)[g.index]) for k, p in P.items()}
X['tau_implied'] = (X.y - X.s) / X.lnN
for k, p in P.items():
    X['pred_' + k.split(',')[0].replace(' ', '_')] = p
OUT['extra_blasts']['implied_tau'] = X.set_index('station').tau_implied.round(3).to_dict()
T['tau_site'] = (T.y - T.law) / T.lnN
OUT['pilot_implied_tau_site_law'] = {'median': round(float(T.tau_site[m30].median()), 3),
                                    'IQR': [round(float(q), 3) for q in T.tau_site[m30].quantile([.25, .75])]}

json.dump(OUT, open('field_pilot_results.json', 'w'), indent=1, default=float)
T.to_csv('field_pilot_pairs.csv', index=False); X.to_csv('field_pilot_larger.csv', index=False)
S.to_csv('field_pilot_superposition.csv', index=False)
print(json.dumps(OUT, indent=1, default=float))
