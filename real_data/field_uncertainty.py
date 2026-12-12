"""Field analyses: hole effects, site law with two slopes, uncertainty of the pilot, Eq. (8), larger blasts.

1. Between-hole scatter of the single holes (event 1): hole effects net of station effects, robust
   estimates, and relation to hole depth and charge.
2. Site law with a change of slope (bilinear in ln scaled distance, hinge profiled) against the power law.
3. Pilot recomputed with the bilinear law: the site-law reference and the distance correction of the
   signature-hole reference use the local slope; pilot errors by model and by blast, and the pilot temperature.
4. Uncertainty of the pilot temperature inherited from the signature hole: its hole effect is common
   to all stations, so a deviation delta shifts tau by delta * sum(ln N) / sum(ln N^2).
5. Random-energy-model reading: exact expectation of tau0 * ln sum exp(sigma z_i / tau0) for N = 6, 15,
   185 and 991 (Monte Carlo), with the asymptotes and the regime ratio sigma / tau0 against sqrt(2 ln N);
   identical-signature superposition at 25 ms for N = 185 and 991 at the pilot stations.
6. Larger blasts (events 5 and 6) with both site laws: temperature, bias and scatter fitted on the
   pilot; cluster bootstrap over the holes of event 1 (bilinear law refitted in each replicate);
   effective number of delays; charge exponent; reference of the single holes at the same distance.

Reads field_pilot_pairs.csv, pilot_table.csv, real_results.json, extra_blasts.csv and field_coda_results.json
(run field_coda.py first). Item 7: Eq. (8) of the article as a predictor (pilot by LOBO and larger blasts).
Usage (from code/real_data/): python field_uncertainty.py <Waveform-Simulation-PPV-main>
Writes field_uncertainty_results.json, field_uncertainty_pilot.csv and field_uncertainty_larger.csv (ln of the predicted PPV of events 5
and 6 with the power-law site law).
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.signal import fftconvolve
from scipy.special import logsumexp

REPO = sys.argv[1] if len(sys.argv) > 1 else 'Waveform-Simulation-PPV-main'
SEG = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_signature')
DT, W_P = 0.025, 153.0
T = pd.read_csv('field_pilot_pairs.csv'); X = pd.read_csv('extra_blasts.csv'); J = pd.read_csv('pilot_table.csv')
SIGT = J[J.blast == 'Signature'].set_index('rec')
LAW = json.load(open('real_results.json'))['law']
m30 = (T.D >= 30).values
rng = np.random.default_rng(2027)
OUT = {}


def metrics(e):
    e = np.asarray(e)
    return dict(EF=round(float(np.exp(np.median(np.abs(e)))), 2), RMSE=round(float(np.sqrt(np.mean(e ** 2))), 2),
                bias=round(float(e.mean()), 2))


# ------------------------------------------------------------------ data of event 1
xl = pd.read_excel(os.path.join(REPO, '1.Data', 'inputs', 'blast_data.xlsx'))
xl['ppv'] = xl[['vt', 'vv', 'vl']].max(axis=1)
A = xl[(xl.Local.str.startswith('Area_A')) & (xl['Nº de furos'] == 1) & (xl.Local != 'Area_A_Signature')].copy()
A['y'] = np.log(A.ppv); A['lnS'] = np.log(A['Distância'] / A['Q/retardo'] ** 0.5)
A['hole'] = A.Local.str.extract(r'Hole_(\d+)')[0].astype(int).values


# ------------------------------------------------------------------ 2. site laws
class PowerLaw:
    def __init__(self, a=A):
        M = np.column_stack([np.ones(len(a)), a.lnS.values])
        self.c = np.linalg.lstsq(M, a.y.values, rcond=None)[0]; self.rss = float(np.sum((a.y.values - M @ self.c) ** 2))
        self.k = 2

    def __call__(self, D, W):
        return self.c[0] + self.c[1] * (np.log(D) - 0.5 * np.log(W))


class Bilinear:
    GRID = np.exp(np.linspace(np.log(12), np.log(60), 120))

    def __init__(self, a=A, grid=None):
        best = None
        for h in (self.GRID if grid is None else grid):
            M = np.column_stack([np.ones(len(a)), a.lnS.values, np.maximum(0, a.lnS.values - np.log(h))])
            c = np.linalg.lstsq(M, a.y.values, rcond=None)[0]; rss = float(np.sum((a.y.values - M @ c) ** 2))
            if best is None or rss < best[0]:
                best = (rss, h, c)
        self.rss, self.h, self.c = best; self.k = 4

    def __call__(self, D, W):
        s = np.log(D) - 0.5 * np.log(W)
        return self.c[0] + self.c[1] * s + self.c[2] * np.maximum(0, s - np.log(self.h))

    @property
    def betas(self):
        return -self.c[1], -(self.c[1] + self.c[2])


PL, BL = PowerLaw(), Bilinear()
n = len(A)
aic = lambda L: n * np.log(L.rss / n) + 2 * L.k
H = pd.get_dummies(A.Local).values.astype(float)
Mfe = np.column_stack([H, A.lnS.values, np.maximum(0, A.lnS.values - np.log(BL.h))])
cfe = np.linalg.lstsq(Mfe, A.y.values, rcond=None)[0]
OUT['site_laws'] = {
    'power': {'lnK': round(PL.c[0], 3), 'beta': round(-PL.c[1], 3), 'AIC': round(aic(PL), 1), 'resid_sd': round(np.sqrt(PL.rss / (n - 2)), 3)},
    'bilinear': {'lnK': round(BL.c[0], 3), 'beta_near': round(BL.betas[0], 3), 'beta_far': round(BL.betas[1], 3),
                 'hinge_scaled_distance': round(BL.h, 2), 'hinge_D_at_72kg_m': round(BL.h * 72 ** 0.5, 0),
                 'hinge_D_at_153kg_m': round(BL.h * 153 ** 0.5, 0), 'AIC': round(aic(BL), 1),
                 'resid_sd': round(np.sqrt(BL.rss / (n - 4)), 3),
                 'with_hole_fixed_effects': {'beta_near': round(-cfe[-2], 3), 'beta_far': round(-(cfe[-2] + cfe[-1]), 3)}},
    'event1_station_distances_m': sorted(A.groupby('REC')['Distância'].median().round(0).tolist())}

# ------------------------------------------------------------------ 1. hole effects of event 1
A['r'] = A.y - PL(A['Distância'].values, A['Q/retardo'].values)
A['rs'] = A.r - A.REC.map(A.groupby('REC').r.mean())
he = A.groupby('hole').agg(effect=('rs', 'mean'), depth_m=('H', 'first'), charge_kg=('Q/retardo', 'first'))
e = he.effect.values
OUT['event1_hole_effects'] = {
    'table': he.round(2).reset_index().to_dict('records'),
    'sd': round(float(e.std(ddof=1)), 3),
    'sd_robust_MAD': round(float(1.4826 * np.median(np.abs(e - np.median(e)))), 3),
    'sd_without_holes_4_5': round(float(he.drop([4, 5]).effect.std(ddof=1)), 3),
    'corr_depth': round(float(np.corrcoef(he.depth_m, he.effect)[0, 1]), 2),
    'corr_depth_without_hole_5': round(float(np.corrcoef(he.drop(5).depth_m, he.drop(5).effect)[0, 1]), 2),
    'hole_x_station_sd': 0.33}

# ------------------------------------------------------------------ superposition of the recorded signature
idx = {(e_['rec'], e_['blast']): e_ for e_ in json.load(open(os.path.join(SEG, 'index.json')))}


def comps(rec, blast):
    d = np.genfromtxt(os.path.join(SEG, f'{rec}_{blast}.csv'), delimiter=',', names=True)
    fs = idx[(rec, blast)]['fs_hz']
    return [d[c] - np.mean(d[c][:int(0.3 * fs)]) for c in ('Tran_mmps', 'Vert_mmps', 'Long_mmps')], fs


def sup_ppv(C, fs, times, amps):
    k = np.round(np.asarray(times) * fs).astype(int); k -= k.min()
    h = np.zeros(k.max() + 1); np.add.at(h, k, amps)
    return max(np.abs(fftconvolve(c, h)).max() for c in C)


stations = sorted(T.rec.unique())
SUP = []
for r in stations:
    C, fs = comps(r, 'Signature'); p1 = max(np.abs(c).max() for c in C)
    for N in (6, 15, 185, 991):
        base = np.arange(N) * DT
        ex = np.log(sup_ppv(C, fs, base, np.ones(N)) / p1) / np.log(N)
        R = 200 if N <= 15 else 30
        jit = np.mean([np.log(sup_ppv(C, fs, base + rng.normal(0, 0.002, N), np.ones(N)) / p1) for _ in range(R)]) / np.log(N)
        SUP.append(dict(rec=r, N=N, tau_exact=ex, tau_jitter=jit))
SUP = pd.DataFrame(SUP)
OUT['identical_superposition_25ms'] = {int(N): {'exact_mean': round(float(g.tau_exact.mean()), 3),
                                                'jitter2ms_mean': round(float(g.tau_jitter.mean()), 3),
                                                'jitter2ms_range': [round(float(g.tau_jitter.min()), 3), round(float(g.tau_jitter.max()), 3)]}
                                       for N, g in SUP.groupby('N')}

# ------------------------------------------------------------------ 3. pilot with both laws
T['lnp_sig'] = np.log(T.rec.map(SIGT.ppv)); T['D_sig'] = T.rec.map(SIGT.D)
for name, L in (('power', PL), ('bilinear', BL)):
    T[f'law_{name}'] = L(T.D.values, W_P)
    T[f'ref_{name}'] = T.lnp_sig + L(T.D.values, W_P) - L(T.D_sig.values, W_P)
    T[f'tot_{name}'] = L(T.D.values, W_P * T.N.values) - L(T.D.values, W_P) + T[f'ref_{name}']   # total W, signature
    T[f'totlaw_{name}'] = L(T.D.values, W_P * T.N.values)
assert np.allclose(T.ref_power, T.ref) and np.allclose(T.law_power, T.law)
T = T.merge(SUP[SUP.N <= 15], on=['rec', 'N'], how='left')
y, lnN, blasts = T.y.values, T.lnN.values, T.blast.values
zz = rng.standard_normal((4000, 1000))
mN = {N: (0.0 if N == 1 else float(np.mean(np.max(zz[:, :N], axis=1)))) for N in (1, 6, 15, 185, 991)}
T['mN'] = T.N.map(mN)

# Eq. (8) of the article as a predictor: overlap part tau0 from the superposition of identical copies of the
# signature hole with 2-ms scatter (per station for the pilot, mean over stations for other N, interpolated
# in ln N) and scatter sigma fitted on the pilot so that the expected excess matches its mean excess.
# Uses its own random generator so that the other results are unchanged.
rng8 = np.random.default_rng(808)
SG8 = np.linspace(0, 1.2, 61)
T0N = SUP.groupby('N').tau_jitter.mean()
CODA = json.load(open('field_coda_results.json'))['tau_mean_over_stations']['cut +1 cycles']
TDN = pd.Series({int(k): v for k, v in CODA.items()}).sort_index()


def interp_lnN(Sr, N):
    return float(np.interp(np.log(N), np.log(Sr.index.values.astype(float)), Sr.values))


_Z, _G = {}, {}


def excess_grid(N, t0):
    key = (int(round(N)), round(float(t0), 5))
    if key not in _G:
        n_ = key[0]
        if n_ not in _Z:
            _Z[n_] = rng8.standard_normal((3000 if n_ <= 200 else 1200, n_))
        z = _Z[n_]
        _G[key] = np.array([t0 * np.log(n_) if v == 0 else float((t0 * logsumexp(v * z / t0, axis=1)).mean()) for v in SG8])
    return _G[key]


def sigma8(mask, base):
    G = np.mean([excess_grid(n_, t_) for n_, t_ in zip(T.N.values[mask], T.tau_jitter.values[mask])], axis=0)
    return float(np.interp(np.mean(T.y.values[mask] - base[mask]), G, SG8))


def excess8(sig, N, t0=None):
    return float(np.interp(sig, SG8, excess_grid(N, interp_lnN(T0N, N) if t0 is None else t0)))


def lobo8(base):
    p = np.empty(len(T)); bl_ = T.blast.values
    for b in np.unique(bl_):
        tr = (bl_ != b) & m30; te = bl_ == b
        sg_ = sigma8(tr, base)
        p[te] = base[te] + np.array([excess8(sg_, n_, t_) for n_, t_ in zip(T.N.values[te], T.tau_jitter.values[te])])
    return p


def lobo(base, feat):
    p = np.empty(len(T))
    for b in np.unique(blasts):
        tr = (blasts != b) & m30; te = blasts == b
        r_ = y[tr] - base[tr]
        p[te] = base[te] + (np.sum(r_ * feat[tr]) / np.sum(feat[tr] ** 2) if feat is not None else r_.mean()) * (feat[te] if feat is not None else 1)
    return p


PIL = {}
for name in ('power', 'bilinear'):
    rows = {}
    for refname, base, tot in (('site law', T[f'law_{name}'].values, T[f'totlaw_{name}'].values),
                               ('signature hole', T[f'ref_{name}'].values, T[f'tot_{name}'].values)):
        P = {'W per delay': base, 'total W': tot, 'constant bias (LOBO)': lobo(base, None),
             'attention (LOBO)': lobo(base, lnN), 'statistical maximum (LOBO)': lobo(base, T.mN.values),
             'Eq. (8) (LOBO)': lobo8(base)}
        if refname == 'signature hole':
            P['superposition 25 ms'] = base + T.tau_exact.values * lnN
            P['superposition 25 ms, 2-ms scatter'] = base + T.tau_jitter.values * lnN
        for k, p in P.items():
            rows[f'{refname} | {k}'] = metrics((p - y)[m30])
        rr = (y - base)[m30]; ll = lnN[m30]
        rows[f'{refname} | tau (all four blasts)'] = round(float(np.sum(rr * ll) / np.sum(ll ** 2)), 3)
        rows[f'{refname} | bias (all four blasts)'] = round(float(rr.mean()), 3)
        it = rr / ll
        rows[f'{refname} | implied tau median, q25, q75, min, max'] = [round(float(v), 2) for v in
                                                                         (np.median(it), np.quantile(it, .25), np.quantile(it, .75), it.min(), it.max())]
        # per blast (signature reference only)
        if refname == 'signature hole':
            pb = {}
            for b in sorted(np.unique(blasts)):
                mm = (blasts == b) & m30
                pb[b] = {k: [round(float((P[k] - y)[mm].mean()), 2), round(float(np.sqrt(np.mean((P[k] - y)[mm] ** 2))), 2)]
                         for k in ('W per delay', 'constant bias (LOBO)', 'attention (LOBO)')}
            rows['signature hole | per blast (mean error, RMSE)'] = pb
    PIL[name] = rows
OUT['pilot'] = PIL
T.to_csv('field_uncertainty_pilot.csv', index=False)

# local attenuation from the pilot itself: ln PPV = a_blast + c_station - beta ln D (signature and tests)
Jp = J[J.rec.isin(stations)].copy(); Jp['y'] = np.log(Jp.ppv); Jp['lnD'] = np.log(Jp.D)
OUT['pilot_local_slope'] = {}
for lab, d in (('pairs at 30 m or more and signature', Jp[Jp.D >= 30]), ('all pairs and signature', Jp)):
    Mx = np.column_stack([pd.get_dummies(d.blast).values.astype(float), pd.get_dummies(d.rec).values.astype(float)[:, 1:], d.lnD.values])
    cc = np.linalg.lstsq(Mx, d.y.values, rcond=None)[0]; res = d.y.values - Mx @ cc; dof = len(d) - Mx.shape[1]
    se = float(np.sqrt(res @ res / dof * np.linalg.inv(Mx.T @ Mx)[-1, -1]))
    OUT['pilot_local_slope'][lab] = {'n': int(len(d)), 'beta': round(float(-cc[-1]), 2), 'se': round(se, 2)}
sg_ = Jp[Jp.blast == 'Signature']
OUT['pilot_local_slope']['signature hole alone'] = {'n': int(len(sg_)), 'beta': round(float(-np.polyfit(sg_.lnD, sg_.y, 1)[0]), 2)}
lnS_sig = np.log(SIGT.loc[stations, 'D'].values / W_P ** 0.5); ysig = np.log(SIGT.loc[stations, 'ppv'].values)
OUT['signature_hole_vs_site_law'] = {k: round(float(np.mean(L(SIGT.loc[stations, 'D'].values, W_P) - ysig)), 2) for k, L in (('power', PL), ('bilinear', BL))}
OUT['signature_hole_vs_site_law']['note'] = 'mean of predicted minus observed ln PPV of the signature hole at the five stations'

# ------------------------------------------------------------------ 4. uncertainty inherited from the signature hole
ll = lnN[m30]; st = T.rec.values[m30]
k_common = float(np.sum(ll) / np.sum(ll ** 2))
k_station = float(np.sqrt(sum(np.sum(ll[st == s]) ** 2 for s in np.unique(st))) / np.sum(ll ** 2))
unc = {'shift_per_unit_delta': round(k_common, 3)}
for sh in (0.33, 0.46, 0.55, 0.76):
    unc[f'sd_tau | hole effect {sh}'] = round(float(np.sqrt((sh * k_common) ** 2 + (0.33 * k_station) ** 2)), 3)
unc['tau_shift_range_event1_hole_effects'] = [round(float(-v * k_common), 2) for v in (e.max(), e.min())]
OUT['signature_uncertainty'] = unc

# ------------------------------------------------------------------ 5. random-energy-model reading
rem = {}
for N in (6, 15, 185, 991):
    Z = rng.standard_normal((4000 if N < 500 else 1500, N))
    for t0 in (0.09, 0.13):
        for sg in (0.32, 0.46, 0.76):
            lse = t0 * logsumexp(sg * Z / t0, axis=1)
            hot = t0 * np.log(N) + sg ** 2 / (2 * t0); frozen = sg * np.sqrt(2 * np.log(N))
            rem[f'N={N}|tau0={t0}|sigma={sg}'] = {
                'tau_eff': round(float(lse.mean() / np.log(N)), 3),
                'regime': 'hot' if sg / t0 < np.sqrt(2 * np.log(N)) else 'frozen',
                'sigma_over_tau0': round(sg / t0, 2), 'sqrt_2lnN': round(float(np.sqrt(2 * np.log(N))), 2),
                'asymptote': round(float((hot if sg / t0 < np.sqrt(2 * np.log(N)) else frozen) / np.log(N)), 3)}
OUT['REM'] = rem
# sigma that makes the REM reproduce the pilot (signature reference, both laws), tau0 = identical superposition with 2-ms scatter
tau0_p = T.tau_jitter.values[m30]


def rem_tau(sg, t0, N, R=3000):
    Z = rng.standard_normal((R, N)); return float((t0 * logsumexp(sg * Z / t0, axis=1)).mean())


def calib_sigma(target_excess):
    grid = np.linspace(0.0, 1.0, 51)
    v = [np.mean([rem_tau(g, t0, int(N_), 600) for t0, N_ in zip(tau0_p, T.N.values[m30])]) for g in grid]
    return float(np.interp(target_excess, v, grid))


OUT['REM_calibration'] = {}
for name in ('power', 'bilinear'):
    target = float(np.mean((y - T[f'ref_{name}'].values)[m30]))
    sg = calib_sigma(target)
    t0_big = {N: float(SUP[SUP.N == N].tau_jitter.mean()) for N in (185, 991)}
    OUT['REM_calibration'][name] = {'mean_excess_pilot': round(target, 3), 'sigma': round(sg, 3),
                                    'predicted_tau_eff': {N: round(rem_tau(sg, t0_big[N], N, 800) / np.log(N), 3) for N in (185, 991)}}

# ------------------------------------------------------------------ 6. larger blasts
yx, lnNx = np.log(X.ppv_mm_s.values), np.log(X.N_holes.values)
ev = X.event.values
mNx = np.array([mN[int(N_)] for N_ in X.N_holes])


def larger(L, lnN_x=lnNx, base_pilot=None):
    bp = L(T.D.values, W_P) if base_pilot is None else base_pilot
    rr = (y - bp)[m30]; l_ = lnN[m30]; mm = T.mN.values[m30]
    tau = np.sum(rr * l_) / np.sum(l_ ** 2); c = rr.mean(); sg = np.sum(rr * mm) / np.sum(mm ** 2)
    s = L(X.D_m.values, X.W_delay_kg.values)
    E = {'W per delay': s - yx, 'constant bias': s + c - yx, 'statistical maximum': s + sg * mNx - yx,
         'attention': s + tau * lnN_x - yx}
    larger.sg8 = sigma8(m30, bp)
    Nx = np.exp(lnN_x)
    E['Eq. (8)'] = s + np.array([excess8(larger.sg8, n_) for n_ in Nx]) - yx
    E['superposition, identical copies'] = s + np.array([interp_lnN(T0N, n_) for n_ in Nx]) * lnN_x - yx
    E['superposition, independent codas'] = s + np.array([interp_lnN(TDN, n_) for n_ in Nx]) * lnN_x - yx
    return tau, c, sg, E, s


def summ(E):
    return {k: {e_: metrics(v[ev == e_]) for e_ in np.unique(ev)} | {'all': metrics(v)} for k, v in E.items()}


LB = {}
for name, L in (('power', PL), ('bilinear', BL)):
    tau, c, sg, E, s = larger(L)
    LB[name] = {'tau': round(tau, 3), 'c': round(c, 3), 'sigma': round(sg, 3), 'sigma_eq8': round(larger.sg8, 3), 'metrics': summ(E),
                'implied_tau': {e_: [round(float(v), 2) for v in ((yx - s) / lnNx)[ev == e_]] for e_ in np.unique(ev)}}
    for Tdur in (1.0, 2.0, 5.0):
        Nef = np.minimum(X.N_holes.values, Tdur / DT)
        En = larger(L, np.log(Nef))[3]; Ea = En['attention']
        Es = s + sg * np.array([float(np.mean(np.max(zz[:, :int(round(v))], axis=1))) for v in Nef]) - yx
        LB[name][f'N_ef T={Tdur:g} s'] = {e_: {'attention': metrics(Ea[ev == e_]), 'statistical maximum': metrics(Es[ev == e_]),
                                               'Eq. (8)': metrics(En['Eq. (8)'][ev == e_])}
                                          for e_ in np.unique(ev)}
    if name == 'power':
        pd.DataFrame({'event': ev, 'D_m': X.D_m, 'ppv_mm_s': X.ppv_mm_s, 's': s, **{f'pred_{k}': E[k] + yx for k in E}}).to_csv(
            'field_uncertainty_larger.csv', index=False)
OUT['larger'] = LB
# effective temperature of Eq. (8) against N, site law as reference (dotted curve of the larger-blast figure)
NN8 = np.unique(np.round(np.geomspace(4, 1500, 40)).astype(int))
sg8_site = LB['power']['sigma_eq8']
pd.DataFrame({'N': NN8, 'tau_eff': [excess8(sg8_site, n_) / np.log(n_) for n_ in NN8]}).to_csv('field_uncertainty_eq8.csv', index=False)
sg8_sig = sigma8(m30, T['ref_power'].values)
OUT['eq8_predictor'] = {'overlap_tau_by_N': {int(k): round(float(v), 3) for k, v in T0N.items()},
                        'sigma_site_law': round(sg8_site, 3), 'sigma_signature_hole': round(sg8_sig, 3),
                        'tau_eff_site_law': {n_: round(excess8(sg8_site, n_) / np.log(n_), 3) for n_ in (6, 15, 185, 991)},
                        'tau_eff_signature_hole': {n_: round(excess8(sg8_sig, n_) / np.log(n_), 3) for n_ in (6, 15, 185, 991)}}

# charge exponent: site law refitted with alpha fixed between 0.3 and 0.7


class PowerLawAlpha(PowerLaw):
    def __init__(self, alpha, a=A):
        ls = np.log(a['Distância'].values) - alpha * np.log(a['Q/retardo'].values)
        M = np.column_stack([np.ones(len(a)), ls]); self.c = np.linalg.lstsq(M, a.y.values, rcond=None)[0]; self.alpha = alpha

    def __call__(self, D, W):
        return self.c[0] + self.c[1] * (np.log(D) - self.alpha * np.log(W))


OUT['charge_exponent'] = {}
for al in (0.3, 0.4, 0.5, 0.6, 0.7):
    tau, c, sg, E, _ = larger(PowerLawAlpha(al))
    OUT['charge_exponent'][f'alpha={al}'] = {'tau': round(tau, 3), 'c': round(c, 3), 'sigma': round(sg, 3),
                                             'EF': {k: {e_: metrics(E[k][ev == e_])['EF'] for e_ in np.unique(ev)} for k in E}}

# bootstrap over the holes of event 1 with the bilinear law refitted (coarse hinge grid)
holes = A.hole.unique(); grid = np.exp(np.linspace(np.log(12), np.log(60), 40))
B = []
for _ in range(1000):
    hs = rng.choice(holes, len(holes), replace=True)
    Ab = pd.concat([A[A.hole == h] for h in hs])
    for name, L in (('power', PowerLaw(Ab)), ('bilinear', Bilinear(Ab, grid))):
        tau, c, sg, E, _ = larger(L)
        rec_ = dict(law=name, tau=tau, beta=-L.c[1])
        for e_ in np.unique(ev):
            for k in ('attention', 'constant bias', 'statistical maximum', 'Eq. (8)'):
                rec_[f'{e_}|{k}'] = np.exp(np.median(np.abs(E[k][ev == e_])))
        B.append(rec_)
B = pd.DataFrame(B)
OUT['bootstrap'] = {}
for name, g in B.groupby('law'):
    o = {'tau_90': [round(float(np.quantile(g.tau, q)), 2) for q in (.05, .95)],
         'beta_90': [round(float(np.quantile(g.beta, q)), 2) for q in (.05, .95)]}
    for e_ in np.unique(ev):
        o[f'{e_} P(attention < constant bias)'] = round(float(np.mean(g[f'{e_}|attention'] < g[f'{e_}|constant bias'])), 2)
        o[f'{e_} P(attention < statistical maximum)'] = round(float(np.mean(g[f'{e_}|attention'] < g[f'{e_}|statistical maximum'])), 2)
        o[f'{e_} EF attention / constant bias / stat max (median)'] = [round(float(g[f'{e_}|{k}'].median()), 2)
                                                                       for k in ('attention', 'constant bias', 'statistical maximum')]
        o[f'{e_} EF Eq. (8) (median)'] = round(float(g[f'{e_}|Eq. (8)'].median()), 2)
        o[f'{e_} P(attention < Eq. (8))'] = round(float(np.mean(g[f'{e_}|attention'] < g[f'{e_}|Eq. (8)'])), 2)
        o[f'{e_} P(Eq. (8) < constant bias)'] = round(float(np.mean(g[f'{e_}|Eq. (8)'] < g[f'{e_}|constant bias'])), 2)
    OUT['bootstrap'][name] = o

# single holes of event 1 at the same distance as the records of event 5 (and 6), scaled to the charge
ab = 0.5 * LAW['beta']
A['y1'] = A.y - ab * np.log(A['Q/retardo'])
g = A.groupby('REC').agg(lnD=('Distância', lambda d: np.log(d).mean()), y1=('y1', 'mean')).sort_values('lnD')


def ref1(D, beta_out):
    lD = np.log(D)
    return np.interp(lD, g.lnD.values, g.y1.values) if lD <= g.lnD.values[-1] else g.y1.values[-1] - beta_out * (lD - g.lnD.values[-1])


SD_ = {}
for name in ('power', 'bilinear'):
    rr = (y - T[f'ref_{name}'].values)[m30]; l_ = lnN[m30]; mm = T.mN.values[m30]
    tau_s, c_s, sg_s = np.sum(rr * l_) / np.sum(l_ ** 2), rr.mean(), np.sum(rr * mm) / np.sum(mm ** 2)
    sg8_s = sigma8(m30, T[f'ref_{name}'].values)
    for beta_out in (BL.betas[1], LAW['beta']):
        ref = np.array([ref1(d, beta_out) + ab * np.log(w) for d, w in zip(X.D_m, X.W_delay_kg)])
        exc = yx - ref
        o = {'pilot_signature_tau_c_sigma': [round(tau_s, 3), round(c_s, 3), round(sg_s, 3)], 'sigma_eq8': round(sg8_s, 3)}
        for e_ in np.unique(ev):
            mm_ = ev == e_; lN = lnNx[mm_][0]
            o[e_] = {'excess': [round(float(v), 2) for v in exc[mm_]], 'implied_tau': [round(float(v), 2) for v in exc[mm_] / lN],
                     'attention': metrics(tau_s * lN - exc[mm_]), 'constant bias': metrics(c_s - exc[mm_]),
                     'statistical maximum': metrics(sg_s * mNx[mm_] - exc[mm_]), 'W per delay': metrics(-exc[mm_]),
                     'Eq. (8)': metrics(excess8(sg8_s, np.exp(lN)) - exc[mm_])}
        SD_[f'pilot {name} | beta beyond 562 m = {beta_out:.2f}'] = o
OUT['same_distance_reference'] = SD_

json.dump(OUT, open('field_uncertainty_results.json', 'w'), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
