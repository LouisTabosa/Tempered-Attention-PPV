"""Superposition of the recorded signature hole with a decorrelated coda.

The superposition of identical copies of the signature hole keeps the codas of all holes perfectly
coherent. Here each copy keeps the recorded main pulse but receives its own coda: after the cut time
(peak of the record plus one or two cycles at the centroid frequency of the station), the record is
divided by its envelope (moving RMS over 50 ms), its Fourier phases are randomized (the same random
phases for the three components of a copy), and the result is multiplied back by the envelope, with a
10-ms crossfade at the cut. No amplitude scatter between holes is added (sigma_a = 0).

1. Temperature of the superposition, tau = mean ln(PPV_N / PPV_1) / ln N, for N = 6, 15, 185 and 991 at
   25 ms with a 2-ms scatter of the arrival times, at each pilot station.
2. Pilot pairs predicted with the signature hole as reference and this temperature.
3. Delay sweep for N = 15 (2.5 to 120 ms).
4. 5-95% energy duration of the signature hole at each station and the delay over this duration,
   u = dt / T_5-95, of the pilot pairs.
5. Partially coherent codas: the coherence between the codas of two holes decays with their separation as
   for a diffuse field (sin(kd)/(kd) in 3-D, J0(kd) in 2-D), for holes in one row or in a compact block.
6. Scatter sigma of Eq. (8) that reproduces the pilot for each overlap part of 1 and 5.
7. Exact decomposition of the peak of 15 identical copies: which holes form the peak.

Reads field_pilot_pairs.csv. Usage (from code/real_data/): python field_coda.py <Waveform-Simulation-PPV-main>
Writes field_coda_results.json and field_coda_sweep.csv.
"""
import os, sys, json
import numpy as np, pandas as pd

REPO = sys.argv[1] if len(sys.argv) > 1 else 'Waveform-Simulation-PPV-main'
SEG = os.path.join(REPO, '1.Data', 'RESULTS', 'segments_signature')
DT = 0.025
T = pd.read_csv('field_pilot_pairs.csv'); m30 = (T.D >= 30).values
idx = {(e['rec'], e['blast']): e for e in json.load(open(os.path.join(SEG, 'index.json')))}
rng = np.random.default_rng(404)
stations = sorted(T.rec.unique()); fsig = T.groupby('rec').f_sig.first()
OUT = {}


def comps(rec, blast):
    d = np.genfromtxt(os.path.join(SEG, f'{rec}_{blast}.csv'), delimiter=',', names=True)
    fs = idx[(rec, blast)]['fs_hz']
    return np.array([d[c] - np.mean(d[c][:int(0.3 * fs)]) for c in ('Tran_mmps', 'Vert_mmps', 'Long_mmps')]), fs


def duration(C, fs):
    e = np.cumsum((C ** 2).sum(0)); e /= e[-1]
    return (np.searchsorted(e, 0.95) - np.searchsorted(e, 0.05)) / fs


class Decorrelator:
    def __init__(self, C, fs, f_c, n_cycles):
        self.C, self.fs = C, fs
        k_pk = int(np.argmax(np.abs(C).max(0)))
        self.cut = min(C.shape[1] - 10, k_pk + int(round(n_cycles / f_c * fs)))
        coda = C[:, self.cut:]
        win = max(3, int(0.05 * fs))
        ker = np.ones(win) / win
        self.env = np.array([np.sqrt(np.convolve(c ** 2, ker, mode='same')) + 1e-9 for c in coda])
        w = coda / self.env
        self.amp = np.abs(np.fft.rfft(w, axis=1)); self.rms = np.sqrt(np.mean(w ** 2, axis=1))
        self.n = coda.shape[1]; nx = int(0.01 * fs)
        self.ramp = np.clip(np.arange(self.n) / max(nx, 1), 0, 1)

    def copy(self):
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, self.amp.shape[1]))
        w = np.fft.irfft(self.amp * ph, self.n, axis=1)
        w *= (self.rms / np.sqrt(np.mean(w ** 2, axis=1)))[:, None]
        new = self.C.copy()
        orig = self.C[:, self.cut:]
        new[:, self.cut:] = (1 - self.ramp) * orig + self.ramp * (self.env * w)
        return new


def sup_peak(copies, times, fs):
    k = np.round(np.asarray(times) * fs).astype(int); k -= k.min()
    L = copies[0].shape[1]
    out = np.zeros((3, k.max() + L))
    for c, kk in zip(copies, k):
        out[:, kk:kk + L] += c
    return np.abs(out).max()


def tau_dec(dec, p1, N, dt, R, jitter=0.002, identical=False):
    v = []
    for _ in range(R):
        cps = [dec.C] * N if identical else [dec.copy() for _ in range(N)]
        v.append(np.log(sup_peak(cps, np.arange(N) * dt + rng.normal(0, jitter, N), dec.fs) / p1))
    return float(np.mean(v)) / np.log(N)


rows, dur = [], {}
DEC = {}
for r in stations:
    C, fs = comps(r, 'Signature'); p1 = np.abs(C).max(); dur[r] = duration(C, fs)
    for ncyc in (1, 2):
        dec = Decorrelator(C, fs, fsig[r], ncyc); DEC[(r, ncyc)] = (dec, p1)
        for N, R in ((6, 100), (15, 100), (185, 8), (991, 4)):
            rows.append(dict(rec=r, n_cycles=ncyc, N=N, tau_decorrelated=tau_dec(dec, p1, N, DT, R)))
    for N, R in ((6, 100), (15, 100), (185, 8), (991, 4)):
        rows.append(dict(rec=r, n_cycles=0, N=N, tau_decorrelated=tau_dec(DEC[(r, 1)][0], p1, N, DT, R, identical=True)))
    print(r, 'done', flush=True)
S = pd.DataFrame(rows)
OUT['signature_duration_5_95_s'] = {r: round(float(v), 2) for r, v in dur.items()}
OUT['tau_mean_over_stations'] = {f'cut +{c} cycles' if c else 'identical copies (2-ms scatter)':
                                 {int(N): round(float(g.tau_decorrelated.mean()), 3) for N, g in gc.groupby('N')}
                                 for c, gc in S.groupby('n_cycles')}
OUT['tau_range_over_stations'] = {f'cut +{c} cycles' if c else 'identical copies (2-ms scatter)':
                                  {int(N): [round(float(g.tau_decorrelated.min()), 3), round(float(g.tau_decorrelated.max()), 3)]
                                   for N, g in gc.groupby('N')} for c, gc in S.groupby('n_cycles')}

# 2. pilot pairs as predictor
P = T[m30].copy()
for c in (1, 2):
    tt = S[(S.n_cycles == c) & (S.N <= 15)].rename(columns={'tau_decorrelated': f'tau_c{c}'})[['rec', 'N', f'tau_c{c}']]
    P = P.merge(tt, on=['rec', 'N'], how='left')
    e = (P.ref + P[f'tau_c{c}'] * P.lnN - P.y).values
    OUT[f'pilot_predictor_cut_{c}'] = dict(EF=round(float(np.exp(np.median(np.abs(e)))), 2),
                                           RMSE=round(float(np.sqrt(np.mean(e ** 2))), 2), bias=round(float(e.mean()), 2))
OUT['pilot_observed_tau_mean'] = round(float(P.tau.mean()), 3)

# 3. sweep, N = 15, cut at +1 cycle
sw = []
for r in stations:
    dec, p1 = DEC[(r, 1)]
    for dt in np.arange(0.0025, 0.1201, 0.005):
        sw.append(dict(rec=r, dt_ms=round(dt * 1e3, 1), x=dt * fsig[r], tau_dec=tau_dec(dec, p1, 15, dt, 20)))
SW = pd.DataFrame(sw); SW.to_csv('field_coda_sweep.csv', index=False)
OUT['sweep_median_by_dt'] = SW.groupby('dt_ms').tau_dec.median().round(3).iloc[::3].to_dict()

# 4. delay over duration for the pilot pairs
P['u_op'] = DT / P.rec.map(dur)
OUT['pilot_u_op_range'] = [round(float(P.u_op.min()), 3), round(float(P.u_op.max()), 3)]
P[['rec', 'blast', 'N', 'x', 'u_op', 'tau']].to_csv('field_coda_pilot_u.csv', index=False)

# 5. partially coherent codas: coherence between the codas of holes i and j decays with their separation d_ij
#    as for a diffuse field, R(f) = sin(k d)/(k d) (isotropic scattering in 3-D) or J0(k d) (2-D, surface waves),
#    k = 2 pi f / v. Holes in one row 2.95 m apart, or in a compact block (rows 2.56 m apart); no free parameter.
from scipy.special import j0
rngp = np.random.default_rng(505)
SPACING, BURDEN, VS = 2.95, 2.56, 1866.0


def layout(N, kind):
    if kind == 'row':
        return np.column_stack([np.arange(N) * SPACING, np.zeros(N)])
    nr = {6: 2, 15: 3}[N]; nc = N // nr
    return np.array([(c * SPACING, r * BURDEN) for r in range(nr) for c in range(nc)])


def coherent_codas(dec, N, sqrtR):
    # sqrtR: (nf, N, N) square root of the coherence matrix at each frequency, or 'same' / 'independent'
    nf = dec.amp.shape[1]
    z = (rngp.standard_normal((nf, N)) + 1j * rngp.standard_normal((nf, N))) / np.sqrt(2)
    if isinstance(sqrtR, str):
        Y = np.repeat(z[:, :1], N, axis=1) if sqrtR == 'same' else z
    else:
        Y = np.einsum('fij,fj->fi', sqrtR, z)
    out = []
    for i in range(N):
        w = np.fft.irfft(dec.amp * Y[:, i][None, :], dec.n, axis=1)
        w *= (dec.rms / np.sqrt(np.mean(w ** 2, axis=1)))[:, None]
        new = dec.C.copy(); orig = dec.C[:, dec.cut:]
        new[:, dec.cut:] = (1 - dec.ramp) * orig + dec.ramp * (dec.env * w)
        out.append(new)
    return out


def sqrt_coherence(dec, xy, kernel, v):
    f = np.fft.rfftfreq(dec.n, 1 / dec.fs)
    d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    kd = 2 * np.pi * f[:, None, None] * d[None] / v
    R = np.sinc(kd / np.pi) if kernel == 'sinc' else j0(kd)
    lam, V = np.linalg.eigh(R)
    return np.einsum('fij,fj->fij', V, np.sqrt(np.clip(lam, 0, None)))


PC = []
for r in stations:
    dec, p1 = DEC[(r, 1)]
    for N in (6, 15):
        variants = {'coherent (same random coda)': 'same', 'independent (random codas)': 'independent'}
        for kind in ('row', 'block'):
            variants[f'sinc, {kind}'] = sqrt_coherence(dec, layout(N, kind), 'sinc', VS)
            variants[f'J0, {kind}'] = sqrt_coherence(dec, layout(N, kind), 'J0', 0.92 * VS)
        for name, sq in variants.items():
            v = []
            for _ in range(100):
                cps = coherent_codas(dec, N, sq)
                v.append(np.log(sup_peak(cps, np.arange(N) * DT + rngp.normal(0, 0.002, N), dec.fs) / p1))
            PC.append(dict(rec=r, N=N, variant=name, tau=float(np.mean(v)) / np.log(N)))
    print(r, 'partial coherence done', flush=True)
PC = pd.DataFrame(PC)
OUT['partial_coherence'] = {name: {int(N): [round(float(g.tau.mean()), 3), round(float(g.tau.min()), 3), round(float(g.tau.max()), 3)]
                                   for N, g in gv.groupby('N')} for name, gv in PC.groupby('variant')}
P2 = T[m30].copy()
for name, gv in PC.groupby('variant'):
    P2 = P2.drop(columns=['tau_pc'], errors='ignore').merge(gv[['rec', 'N', 'tau']].rename(columns={'tau': 'tau_pc'}), on=['rec', 'N'], how='left')
    e = (P2.ref + P2.tau_pc * P2.lnN - P2.y).values
    OUT['partial_coherence'][name]['pilot_predictor'] = dict(EF=round(float(np.exp(np.median(np.abs(e)))), 2),
                                                             RMSE=round(float(np.sqrt(np.mean(e ** 2))), 2), bias=round(float(e.mean()), 2))
# 6. scatter sigma between holes that reproduces the mean excess of the pilot (signature hole as reference) with
#    Eq. (8) of the article, for each overlap part tau0: the identical copies of the recorded record (as a check of the
#    calibration in field_uncertainty.py) and the random codas of part 5, per station and N. Own random generator.
from scipy.special import logsumexp
rng6 = np.random.default_rng(606)
Z6 = {n: rng6.standard_normal((3000, n)) for n in (6, 15)}
SG6 = np.linspace(0, 1.2, 121)
_G6 = {}


def excess6(n, t0):
    key = (n, round(float(t0), 6))
    if key not in _G6:
        _G6[key] = np.array([t0 * np.log(n) if v == 0 else float((t0 * logsumexp(v * Z6[n] / t0, axis=1)).mean()) for v in SG6])
    return _G6[key]


P6 = T[m30][['rec', 'N', 'y', 'ref']].copy()
target6 = float((P6.y - P6.ref).mean())
ref6 = {'identical copies (2-ms scatter)': S[S.n_cycles == 0][['rec', 'N', 'tau_decorrelated']].rename(columns={'tau_decorrelated': 'tau'})}
ref6.update({name: gv[['rec', 'N', 'tau']] for name, gv in PC.groupby('variant')})
OUT['sigma_eq8_by_overlap'] = {'mean_excess_pilot': round(target6, 3)}
for name, gv in ref6.items():
    Q = P6.merge(gv, on=['rec', 'N'], how='left')
    G = np.mean([excess6(int(n), t) for n, t in zip(Q.N, Q.tau)], axis=0)
    OUT['sigma_eq8_by_overlap'][name] = {'mean_tau0': round(float(Q.tau.mean()), 3),
                                         'sigma': round(float(np.interp(target6, G, SG6)), 3) if target6 > G[0] else None}

# 7. which holes form the peak: exact decomposition of the peak (as in E6) of 15 identical copies at 25 ms in one row,
#    c_i = u_i(t*) sign(u(t*)) / |u(t*)| on the component of the peak, and the contribution-weighted separation from
#    the hole that contributes most.
dec7 = []
for r in stations:
    C, fs = comps(r, 'Signature'); N = 15
    k = np.round(np.arange(N) * DT * fs).astype(int); L = C.shape[1]
    out = np.zeros((3, k.max() + L))
    for kk in k:
        out[:, kk:kk + L] += C
    comp, tstar = np.unravel_index(np.argmax(np.abs(out)), out.shape)
    u = np.array([C[comp, tstar - kk] if 0 <= tstar - kk < L else 0.0 for kk in k])
    c = u * np.sign(out[comp, tstar]) / abs(out[comp, tstar])
    j = int(np.argmax(c)); d = np.abs(np.arange(N) - j) * SPACING
    w = np.clip(c, 0, None)
    dec7.append(dict(rec=r, f_c_Hz=round(float(fsig[r]), 1), S_wavelength_m=round(float(VS / fsig[r])),
                     share_within_9m=round(float(w[d <= 9].sum() / w.sum()), 2),
                     weighted_separation_m=round(float((w * d).sum() / w.sum()), 1), largest_share=round(float(c.max()), 2)))
OUT['peak_decomposition_15_identical'] = {e['rec']: {k: v for k, v in e.items() if k != 'rec'} for e in dec7}

json.dump(OUT, open('field_coda_results.json', 'w'), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
