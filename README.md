# Geomagnetic Storm Forecasting: Multi-Horizon dBH/dt Prediction

Forecasting the rate of change of the horizontal geomagnetic field (**dBHt**, nT/min) 5, 15, 30 and 60 minutes ahead, as a proxy for **geomagnetically induced current (GIC)** risk to power-grid transformers.

Capstone research project, B.S. Analytics and Data Science, University of New Hampshire.
**Author:** Djarudi Umukunzi · **Advisor:** Prof. Jeremiah Johnson · **Status:** Completed

---

## Motivation

Rapid changes in Earth's magnetic field during geomagnetic storms induce currents in long conductors such as power lines and pipelines. The March 1989 storm caused the Hydro-Québec blackout. Forecasting dBH/dt with enough lead time gives grid operators time to take protective action.

This project benchmarks **35 statistical, machine-learning, deep-learning and physics-informed models** on 21 independent storm years. It asks two questions:

1. Which models forecast dBHt most reliably across very different storms?
2. Can any of them detect extreme events (|dBHt| ≥ 90 nT/min) before they happen?

---

## Data

| Item | Detail |
|---|---|
| Source | [SuperMAG](https://supermag.jhuapl.edu/), a global network of ground magnetometers |
| Station | **OTT, Ottawa, Canada** |
| Cadence | 1 minute |
| Period | 1995–2017 |
| Target | `dBHt`: rate of change of the horizontal field (nT/min) |
| Drivers | Solar wind and IMF (`BX_GSE`, `BY_GSM`, `BZ_GSM`, `flow_speed`, `proton_density`, `Pressure`) and indices (`SYM_H`, `AE_INDEX`) |
| Engineered features (24) | dBHt lags, 30-min rolling mean/std, first differences (gradients), magnetic local time (`sinMLT`, `cosMLT`) |
| Event label | `90_cross`: the series crosses \|dBHt\| ≥ 90 nT/min |
| File | `classification_columns.feather` |

Solar-wind gaps are filled by linear interpolation and flagged per row (`drivers_interpolated`), so skill is reported separately for measured and interpolated rows.

---

## Methodology

### Experimental design
- **One notebook per evaluation year** (1995–2017). Each year's largest storm is detected automatically from observed dBHt.
- **Training:** 1995–2003 (excluding the evaluation year). Years 2004–2017 are pure future tests, 1–14 years beyond the training data.
- **Leakage control:** the evaluation year plus a 60-minute purge buffer never enters training. Scalers are fitted on training rows only.
- **Track A, storm evaluation:** storm onset → main phase → 48-hour recovery.
- **Track B, quiet diagnostics:** quiet months of the same year, used to check bias and false alarms.

### Model phases
| Phase | Models |
|---|---|
| Baseline | Persistence |
| 1 / 1B | Linear, Ridge, ElasticNet, plus extreme-weighted versions |
| 2 | Random Forest, XGBoost, LightGBM, CatBoost |
| 3 | SimpleLSTM, StackedLSTM, BiLSTM, GRU, CNNLSTM, AttentionLSTM, TCN |
| 3B | Oversampled (XS / XS-S) versions with a 4× under-peak penalty |
| 3C | TCNv2, TCNv2-SymH, PINN-TCNv2 (Burton ring-current ODE), PINN-TCNv2-strong |
| 4 | TransformerEncoder, TemporalAttentionNet, PatchTST, InformerLite |
| 5 | JEPA-TCN (self-supervised pretraining) and frozen-probe version |
| 6 | 90_cross classifiers: Logistic, XGBoost, LightGBM, TCN (BCE and hinge loss) |
| 7 | ProbTCN: probabilistic TCN with calibrated intervals and exceedance probabilities |

### Metrics
- **Skill** = 1 − RMSE(model) / RMSE(persistence), at the same horizon on the same rows
- **Event detection at 90 nT/min:** POD, FAR, CSI, HSS, TSS, frequency bias
- **Peak ratio** (predicted vs observed maximum), peak timing lag, RMSE by severity band
- **Calibration:** interval coverage and CRPS (ProbTCN)
- **Distribution shift:** PSI and KS for every feature (storm vs training, quiet vs training)

---

## Key Findings (21 evaluation years)

1. **Deep models beat linear models, but only narrowly.** The best linear model trails the overall best by 0.3–9.4% in mean RMSE, usually 2–6%.
2. **No single model dominates.** Of 84 best-RMSE slots (21 years × 4 horizons): attention/transformer family 17, ProbTCN 16, GRU 13, TCN 9, BiLSTM 7, CNNLSTM 7, others 15.
3. **Regressors don't anticipate extremes.** All of them underpredict peaks (peak ratio about 0.1–0.5) and peak 5–70 minutes late.
4. **A dedicated classifier does.** The TCN classifiers were the best detector in 19 of 21 years. TCN-clf-hinge reached HSS 0.52–0.65 in real storms (2005, 2015, 2017) with no quiet-day false alarms.
5. **Peak-boosting backfires.** Extreme-weighted, oversampled and boosted-tree models had negative skill in most years and an upward bias in every quiet period.
6. **Robustness to gaps matters.** In 2017, with 50% of storm rows interpolated, only ProbTCN, GRU and TCN performed well on both measured and interpolated inputs.
7. **The physics constants weren't learned from the data.** The Burton parameters learned by the strong PINN tracked the number of training epochs rather than the storm.
8. **Data caveats:** the dBHt distribution changes after 2012 (median about 0.6 vs 0.9 nT/min), and the onset rule left the peak unscored in four sub-threshold years.

All runs are logged to Weights & Biases (project *Solar Storm Prediction model*).

---

## Repository Structure

```
├── notebooks/
│   ├── storm_1995.ipynb … storm_2017.ipynb   # one notebook per evaluation year
├── results/
│   ├── track_a/                              # per-phase storm leaderboards (CSV)
│   ├── track_b/                              # quiet-period diagnostics
│   └── classification/                       # 90_cross classifier results
├── models/
│   ├── ml/                                   # fitted scalers, classical models
│   └── dl/multi_horizon/                     # deep-learning checkpoints
└── README.md
```

Each notebook runs the same cells: load data → features → leakage-safe split → scaling → persistence → Phases 1–7 → Track B → final leaderboard.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas pyarrow scikit-learn xgboost lightgbm catboost torch wandb matplotlib
```

1. Download 1-minute OTT magnetometer data from [SuperMAG](https://supermag.jhuapl.edu/) and the matching OMNI solar-wind data, then build `classification_columns.feather`.
2. Set `STORM_YEAR` in the run-configuration cell.
3. Run the notebook top to bottom (a GPU is recommended; development used a Tesla T4 on Colab).

---

## Future Work

### 1. Multi-station generalization
Repeat the benchmark on other SuperMAG stations at different magnetic latitudes, to see whether the model rankings hold outside Ottawa:

| Code | Station | Why |
|---|---|---|
| **GTF** | Grafton, New Hampshire | New England grid; mid-latitude near OTT |
| **BSL** | Bay St. Louis, Mississippi | Low-latitude, southern U.S. grid |
| **FRN** | Fresno, California | Western U.S. grid; different local-time and longitude coverage |

### 2. Model selection
Narrow the 35-model benchmark to a focused set of 9 based on cross-year consistency:

| Role | Models |
|---|---|
| Primary forecasters | ProbTCN, GRU, TCN, TransformerEncoder, BiLSTM, CNNLSTM |
| Extreme-event detector | TCN-clf-hinge |
| Linear reference | Ridge (plus Persistence as the baseline) |
| Physics research track | PINN-TCNv2-strong, with training made independent of epoch count |

To be dropped: weighted linear models, tree ensembles, oversampled variants, JEPA, TCNv2 variants, and the logistic, XGBoost and LightGBM classifiers.

### 3. Pipeline improvements
- Constrain storm onset to at least 60 minutes before the peak, so every peak is scored.
- Use the interpolation flag as a model input or loss mask.
- Investigate and document the post-2012 dBHt distribution change.
- Recalibrate ProbTCN intervals, especially at extremes.
- Report forecasting (ProbTCN or GRU) and detection (TCN-clf-hinge) together as an operational pair.

---

## Acknowledgements

- **Data:** magnetometer data from [SuperMAG](https://supermag.jhuapl.edu/). Users of this work should follow SuperMAG's data-use and acknowledgement policy, including acknowledging the individual station operators. Solar-wind data from NASA OMNI.
- **Advisor:** Prof. Jeremiah Johnson, University of New Hampshire.
- **AI-assisted development:** [Claude](https://claude.ai) (Anthropic) was used as a coding AI tool throughout the project: writing and debugging notebook code, designing the evaluation pipeline, and drafting the per-cell result interpretations and documentation. All code was run and all results were checked by the author.
- **Experiment tracking:** [Weights & Biases](https://wandb.ai).

---
## License

This project's code is released under the [MIT License](LICENSE).
The magnetometer data belongs to SuperMAG and the solar-wind data to NASA OMNI. It is not covered by this license; follow each provider's data-use terms.

