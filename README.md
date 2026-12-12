# A tempered log-sum-exp law for PPV in multi-delay blasts

Code and data for the article *A tempered log-sum-exp law for peak particle velocity in multi-delay blasts* (L. D. G. Tabosa, J. J. S. de Figueiredo and S. S. Martins, submitted to Bulletin of Engineering Geology and the Environment).

Scaled-distance laws of the USBM type predict the peak particle velocity (PPV) from the distance and the maximum charge per delay. For a blast with $N$ delays, the proposed law aggregates the per-delay USBM predictions with a tempered log-sum-exp,

$$\ln \mathrm{PPV} = \tau \ln \sum_{i=1}^{N} \exp(s_i/\tau), \qquad s_i = \ln K - \beta \ln D_i + \alpha\beta \ln W_i,$$

where $\tau \to 0$ recovers the USBM law with maximum charge per delay, $\tau = 0.5$ the root-sum-square of the per-delay peaks, and $\tau = 1$ their in-phase sum. The temperature may depend on the delay measured in cycles of the wave, $\tau(x) = \tau_{\min} + (1-\tau_{\min})\,\sigma(a - b\,x)$ with $x = \Delta t\,\hat f_d$. With scattered per-delay amplitudes, a fitted temperature combines the overlap of the waves and the scatter between delays (Eq. 8 of the article).

## Contents

Synthetic experiments (repository root):

| File | Content | Writes |
|---|---|---|
| `ppv_attention.py` | Synthetic generator (superposition of signature-hole waveforms), models (USBM laws, gradient boosting, generic attention, proposed law) and metrics | |
| `experiments.py` | Experiments E1 to E7 | |
| `run_all.py` | Runs E1 to E7 | `results.json` |
| `experiments_baselines.py` | Additional baselines for E2, distribution of the delay in cycles and size of destructive interference, sensitivity to the generator (E8) | `results_baselines.json` |
| `experiments_floor.py` | Floor of the synthetic test (best prediction given the per-delay geometry) | `results_floor.json` |
| `experiments_control_coda.py` | Control variable of the temperature (delay in cycles, over the decay time, and over the 5-95% energy duration) and a generator whose signatures have a long coda | `results_control_coda.json`, `control_collapse.csv`, `coda_tau.csv`, `control_duration.csv` |

Field data (`real_data/`):

| File | Content | Writes |
|---|---|---|
| `real_data_test.py` | Table of the pilot records, site law of the single holes (event 1), equal-delay form of the law and its errors | `pilot_table.csv`, `pilot_eval.csv`, `real_results.json` |
| `recalibrated_usbm.py` | USBM law recalibrated with a constant bias, overall and by blast | `recalibrated_results.json` |
| `duration_check.py` | 5-95% energy duration of the 15-hole blasts against the signature hole | (printed) |
| `field_pilot.py` | Superposition of the recorded signature hole, temperature against the delay in cycles with a station-permutation test, sensitivity to the charge exponent and to the peak vector sum, larger blasts predicted without refitting | `field_pilot_results.json`, `field_pilot_pairs.csv`, `field_pilot_larger.csv`, `field_pilot_superposition.csv` |
| `field_superposition.py` | Signature-hole superposition as a competitor, statistical superposition with amplitude scatter between holes, delay sweep, scatter of the single holes, robustness of the larger blasts | `field_superposition_results.json`, `field_superposition_sweep.csv` |
| `field_coda.py` | Superposition of the signature hole with independent and partially coherent codas, delay over the 5-95% energy duration, scatter of Eq. (8) for each overlap part, and exact decomposition of the peak | `field_coda_results.json`, `field_coda_sweep.csv`, `field_coda_pilot_u.csv` |
| `field_uncertainty.py` | Hole effects, site law with two slopes, uncertainty of the pilot temperature, Eq. (8) as a predictor, robustness of the larger blasts (bootstrap, charge exponent, single holes at the same distance) | `field_uncertainty_results.json`, `field_uncertainty_pilot.csv`, `field_uncertainty_larger.csv`, `field_uncertainty_eq8.csv` |
| `extra_blasts.csv` | Input data of events 5 and 6 (see below) | |

The result files in the repository are those used in the article.

## Requirements

Python 3.10 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Reproducing the results

Synthetic experiments, from the repository root:

```
python run_all.py                    # E1 to E7, about 16 min on 2 cores
python experiments_baselines.py      # about 10 min; checks E2 against results.json
python experiments_floor.py          # about 20 min
python experiments_control_coda.py   # about 5 min; parts can be run separately: S2 S1a S1b S3
```

`run_all.py` also writes quick-look figures to `fig/`, which is not tracked.

Field data. The records of events 1 to 4 come from the reproduction package [Waveform-Simulation-PPV](https://github.com/LouisTabosa/Waveform-Simulation-PPV) (field data under CC-BY-4.0). Download or clone it and pass its root folder:

```
cd real_data
python real_data_test.py <path to Waveform-Simulation-PPV>
python recalibrated_usbm.py
python field_pilot.py <path to Waveform-Simulation-PPV>
python field_superposition.py <path to Waveform-Simulation-PPV>
python field_coda.py <path to Waveform-Simulation-PPV>
python field_uncertainty.py <path to Waveform-Simulation-PPV>   # reads field_coda_results.json
python duration_check.py <path to Waveform-Simulation-PPV>
```

The scripts must be run in this order, because each reads the outputs of the previous ones (about 3 min in all).

All random draws use fixed seeds, so the scripts reproduce the result files; with other versions of the numerical libraries, floating-point values may differ in the last digits (about 1e-15), without changing any reported result.

## Field events

| Event in the article | Blast | Source |
|---|---|---|
| 1 | Ten single holes of Area A (site law) | Waveform-Simulation-PPV, `Area_A_Test2_Hole_1` to `_10` |
| 2 | Signature hole (153 kg) | Waveform-Simulation-PPV, `Area_A_Signature` |
| 3 | 6 holes, 153 kg per delay | Waveform-Simulation-PPV, `Area_A_Test_2` |
| 4a, 4b, 4c | 15 holes, 153 kg per delay | Waveform-Simulation-PPV, `Area_A_Test_1`, `_3`, `_4` |
| 5 | 185 holes | `real_data/extra_blasts.csv`, `Event_5` |
| 6 | 991 holes | `real_data/extra_blasts.csv`, `Event_6` |

All blasts were initiated with electronic detonators, one hole per delay, with a nominal inter-hole delay of 25 ms. The firing plan is not available: the data give one reference point per blast, the number of holes, and the burden and spacing (2.56 × 2.95 m), but not the firing time or the position of each hole, so the field analyses use the equal-delay form of the law, $\ln \mathrm{PPV} = s + \tau \ln N$. Events 2 to 4 were recorded at the same stations; the two stations beyond 250 m are excluded, because the arrival of each blast could not be separated from the coda of the previous one.

`real_data/extra_blasts.csv` gives, for each station of events 5 and 6, the number of holes, the charge per delay and in total, the hole diameter, burden and spacing, the blasted material, the distance, the peak values (largest component and vector sum) and the frequency of the peak component. Coordinates and identifiers are omitted; the original monitoring records are not public.

## License and citation

- Code: MIT (see `LICENSE`).
- Field data of events 1 to 4: CC-BY-4.0, distributed with Waveform-Simulation-PPV.
- If you use this code, please cite the article (see `CITATION.cff`).
