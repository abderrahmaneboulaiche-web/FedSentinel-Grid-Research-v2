# FedSentinel-Grid Research v2 (`FULL_MODE` Executed)

[![Open Executed Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abderrahmaneboulaiche-web/FedSentinel-Grid-Research-v2/blob/main/FedSentinel_Grid_Research_v2_executed.ipynb)

Centralized & Federated electricity-consumption anomaly and theft detection benchmark across **SGCC**, **UCI ElectricityLoadDiagrams20112014**, and **London Smart Meter**, upgraded and executed end-to-end in **`FULL_MODE`** (all 3 approved seeds `[42, 123, 2026]`, **625 completed runs**, **28 sections**, **0 runtime errors / 0 numerical divergences**, NVIDIA L4 + T4 GPUs).

---

## Key Upgrades Applied Before Execution
1. **Model & Feature Engineering**
   - **`MambaClassifier` (SGCC supervised):** Upgraded from 3 to **4 channels** (`[Z/3, mask, log1p_level, temporal_diff]`), 2-layer conv stem, **multi-scale `mean / max / std` pooling**, and a 2-layer regularized MLP head.
   - **Handcrafted SGCC Features (`RandomForest` / `FedRF`):** Expanded from 9 basic stats to **27 domain-specific theft features** (quantiles, IQR, PAR, `missing_rate`, `zero_rate`, longest zero/NA streak, `>=7-day` outage blocks, half/quarter ratios, sharpest month-to-month drop, weekend/weekday ratio, log-diff volatility).
   - **Numerical Stability:** `GaussianLatentEBM` switched from fragile `inv` to regularized `torch.linalg.pinv`; `LatentNCEEBM` fixed `std(unbiased=False)` + logit clamping `[-30, 30]`.
2. **Exact Acceleration & Federated Calibration**
   - Replaced sequential SSM scan in `MambaBlock` with an **exact $O(\log L)$ Hillis-Steele parallel prefix scan** (verified `max_abs_err < 1e-5` vs. sequential recurrence).
   - Added **GPU-staged centralized training** + **GPU-resident local SGD** across all 11 federated algorithms (exact same SGD & control-variate math, zero per-step PCIe bottleneck) + TF32 Tensor Cores.
   - Calibrated FL learning rates (`local_lr=0.02`, `clf_local_lr=0.015`, `FedAdam/FedYogi server_lr=0.005`, `FedAdagrad=0.02`, `dyn_alpha=0.05`) + automated `lr_probe("TCNAE")`.
   - Verified **14 / 14 mathematical unit tests** (`SCAFFOLD` error `9.44e-16` vs `FedAvg` drift `0.288`; `FedDyn` error `1.27e-15`).

---

## Headline `FULL_MODE` Results (Mean ± Std across Seeds `[42, 123, 2026]`)

### 1. Real Customer Labels — SGCC (`label_type = real_customer`, test positive rate `8.54%`)
> Unsupervised anomaly detectors alone (`DenseAE`, `TCNAE`, `LSTMAE`, `MambaAE`, `TransformerAE`, `IsolationForest`) all score near the random prevalence baseline (`PR-AUC 0.069–0.082`, `ROC-AUC 0.398–0.477`), proving empirically that **supervised models are essential for real customer-level SGCC theft detection**.

| Setting | Partition | Algorithm | Model | Accuracy | PR-AUC | ROC-AUC | F1 | FPR | Comm (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **Centralized** | Pooled | Centralized | **MambaClassifier (4-ch)** | **0.8939 ± 0.0079** | **0.3381 ± 0.0393** | 0.7628 ± 0.0188 | **0.3834 ± 0.0261** | **0.0588** | 0.00 |
| Centralized | Pooled | Centralized | **RandomForest (27-feat)** | 0.8858 ± 0.0193 | 0.3251 ± 0.0279 | 0.7672 ± 0.0126 | 0.3578 ± 0.0113 | 0.0661 | 0.00 |
| **Federated** | IID | **FedRF Ensemble** | **RandomForest (27-feat)** | 0.8326 ± 0.0371 | **0.3066 ± 0.0408** | **0.7681 ± 0.0202** | **0.3429 ± 0.0204** | 0.1376 | **2.92** *(1 rnd)* |
| Federated | NonIID | **FedRF Ensemble** | RandomForest (27-feat) | 0.8386 ± 0.0205 | 0.2465 ± 0.0221 | 0.7169 ± 0.0050 | 0.2799 ± 0.0133 | 0.1172 | **2.86** *(1 rnd)* |
| Federated | IID | FedAvg | MambaClassifier | 0.8249 ± 0.0481 | 0.2297 ± 0.0552 | 0.6895 ± 0.0281 | 0.2501 ± 0.0549 | 0.1315 | 31.59 |
| Federated | IID | SCAFFOLD | MambaClassifier | 0.8242 ± 0.0469 | 0.2289 ± 0.0550 | 0.6886 ± 0.0287 | 0.2628 ± 0.0382 | 0.1338 | 63.19 |
| Federated | NonIID | **SCAFFOLD** | MambaClassifier | 0.8193 ± 0.0450 | 0.2187 ± 0.0614 | 0.6787 ± 0.0423 | 0.2531 ± 0.0414 | 0.1385 | 63.19 |
| Federated | NonIID | FedAvg | MambaClassifier | 0.8007 ± 0.0265 | 0.2018 ± 0.0619 | 0.6537 ± 0.0538 | 0.2215 ± 0.0453 | 0.1566 | 31.59 |
| Centralized | Pooled | Best Unsupervised (`IsolationForest`) | IsolationForest | — | 0.082 ± 0.003 | 0.477 ± 0.002 | 0.164 ± 0.003 | 0.901 | 0.00 |

### 2. Synthetic Injected Anomaly Stress-Tests (`label_type = synthetic_injected`)

| Dataset | Setting | Partition | Algorithm | Model | Accuracy | PR-AUC | ROC-AUC | F1 | Test MSE |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **UCI** | Centralized | Pooled | Centralized | **LSTMAE** | 0.8856 ± 0.0021 | **0.7236 ± 0.0109** | **0.8656 ± 0.0023** | **0.6940 ± 0.0059** | 0.0454 |
| UCI | Centralized | Pooled | Centralized | DenseAE | 0.8780 ± 0.0021 | 0.7183 ± 0.0068 | 0.8653 ± 0.0022 | 0.6852 ± 0.0050 | 0.0166 |
| UCI | Centralized | Pooled | Centralized | GaussianLatentEBM | **0.8902 ± 0.0025** | 0.7007 ± 0.0090 | 0.8539 ± 0.0030 | 0.6928 ± 0.0034 | 0.0168 |
| UCI | Federated | IID | FedISE (`mean`) | IsolationForest | 0.8015 ± 0.0134 | 0.4933 ± 0.0111 | 0.7771 ± 0.0070 | 0.5140 ± 0.0099 | — |
| **London** | Federated-extra | IID | **FedDF** *(1 seed)* | **TCNAE** | 0.7095 | **0.5197** | **0.7361** | **0.4690** | 0.1824 |
| London | Centralized | Pooled | Centralized | **TCNAttention** | **0.7241 ± 0.0045** | 0.4855 ± 0.0057 | 0.7203 ± 0.0024 | 0.4606 ± 0.0041 | 0.0687 |
| London | Federated | NonIID | **FedProx** | **TCNAE** | 0.7068 ± 0.0140 | 0.4520 ± 0.0108 | 0.7257 ± 0.0037 | 0.4557 ± 0.0099 | 0.2342 |
| **SGCC** | Federated-extra | IID | **FedDyn** *(1 seed)* | **DenseAE** | **0.8209** | **0.4456** | **0.7552** | 0.5529 | 0.4778 |
| SGCC | Centralized | Pooled | Centralized | **GaussianLatentEBM** | 0.8052 ± 0.0049 | 0.4442 ± 0.0099 | 0.7523 ± 0.0040 | 0.5462 ± 0.0089 | 0.1807 |
| SGCC | Federated | NonIID | **FedAvg** | **DenseAE** | 0.8093 ± 0.0046 | 0.4326 ± 0.0130 | 0.7515 ± 0.0046 | **0.5536 ± 0.0043** | 0.7329 |

### 3. Additional Benchmarks Summary
- **Personalization (NonIID):** `Ditto` and `FedBN` (local LayerNorm) consistently outperform both `Global_FedAvg` and `Local_only` on mean and worst-client PR-AUC (e.g., London `TCNAE`: `FedBN = 0.5008`, `Ditto = 0.5001` vs `Global_FedAvg = 0.4838`, `Local_only = 0.4735`). `FedProto` achieves `0.2448` PR-AUC on SGCC real labels with negligible prototype communication.
- **Byzantine Robustness (1 sign-flip attacker, scale `5x`):** Plain `mean` degrades (`PR-AUC 0.4270 -> 0.4010`, `MSE 0.764 -> 1.176`), while `krum` (`0.4271`), `trimmed_mean` (`0.4268`), and `median` (`0.4267`) fully neutralize the attack.
- **Differential Privacy (`DenseAE`, SGCC):** `sigma=0 -> PR=0.4270` (`eps=inf`); `sigma=0.5 -> PR=0.4014` (`eps=90.13`); `sigma=1.0 -> PR=0.3634` (`eps=30.13`); `sigma=2.0 -> PR=0.3685` (`eps=12.30`, `delta=1e-5`).
- **FedEBM (`GaussianLatentEBM` vs `LatentNCEEBM`):** `GaussianLatentEBM` outperforms true `LatentNCEEBM` in both pure energy (`auto`: `0.367` vs `0.265` SGCC PR-AUC) and `joint` / `recon` modes (`0.432` vs `0.408`).
- **Research Agent Verification:** `6 / 6` injected rule checks passed (`negative_value`, `impossible_spike`, `short_gap`, `sudden_drop_zero_run`, `flatline`, `sustained_drop`), cleanly separating dirty (`severity=high`, `agreement=1.0`, `5.11x` threshold) vs control (`severity=low`, `global_flag=false`).

---

## Visual Highlights

| PR-AUC Comparison | Federated Convergence Curves |
|---|---|
| ![PR-AUC Comparison](results/figures/01_pr_auc_comparison.png) | ![Convergence Curves](results/figures/06_convergence.png) |

| IID vs Non-IID Sensitivity | Communication Cost by Algorithm |
|---|---|
| ![IID vs Non-IID](results/figures/08_iid_vs_noniid.png) | ![Communication Cost](results/figures/09_communication_cost.png) |

---

## Repository Structure
| File / Folder | Description |
|---|---|
| `FedSentinel_Grid_Research_v2_executed.ipynb` | **Fully executed `FULL_MODE` notebook** (67 cells, real outputs, tables, embedded figures) |
| `FedSentinel_Grid_Research_v2.ipynb` | Clean source notebook (`FULL_MODE` default, parallel SSM scan, GPU-resident FL SGD) |
| `FedSentinel_Grid_Research_v2_A100_resume.ipynb` | A100/L4 TF32-enabled notebook variant |
| `results/metrics/` | All **27 CSV/JSON tables** (`master_results.csv`, `real_label_mean_std.csv`, `synthetic_mean_std.csv`, `bootstrap_ci.csv`, `selection_*.csv`, `cross_validation.csv`, `cross_dataset.csv`, `personalization.csv`, `robustness.csv`, `privacy_dp.csv`, `ablation.csv`, `communication_summary.csv`, `lr_probe.csv`, `unit_tests_algorithms.json`) |
| `results/figures/` | All **10 publication-ready PNG plots** (`01_pr_auc_comparison.png` … `10_training_time.png`) |
| `results/checkpoints/central/` | All **84 trained centralized `.pt` models** across SGCC, UCI, London, UCI_d, London_d × 3 seeds |
| `results/checkpoints/fed/` | **26 winning & representative federated `.pt` checkpoints** (every winner in `best_models.json`, `selection_*.csv`, and top model per dataset/architecture) |
| `results/best_models.json` | Best centralized & federated model registry with validation-selected thresholds |
| `results/agent/` | Research agent demo report (`demo_report.json`) & human review queue (`human_review_queue.jsonl`) |
| `report/generated_results.md` | Auto-generated `FULL_MODE` selection tables |
| `AUDIT_REPORT.md` & `RESEARCH_REPORT.md` | Original v1 audit & full methodology documentation |

## Loading Saved Checkpoints
```python
import torch

# Centralized model (PyTorch state_dict)
state = torch.load("results/checkpoints/central/central_SGCC_MambaClassifier_s123.pt", map_location="cpu")

# Federated model (flat parameter vector `w_best` + round history `hist`)
fed_ckpt = torch.load("results/checkpoints/fed/fed_London_NonIID_FedProx_TCNAE_s42.pt", map_location="cpu", weights_only=False)
w_best = fed_ckpt["best_w"]
```

## Methodological Principles
- Model and threshold selection strictly use validation metrics (`val_pr_auc` / `val_f1`); test sets are never used for selection.
- `real_customer` (SGCC customer-level `FLAG`) and `synthetic_injected` (UCI / London / SGCC window injections) are strictly separated in every table and plot.
- Anomaly detection flags statistical deviations for human inspection — it does not by itself prove electricity theft.
- Federated learning alone does not guarantee formal privacy; differential privacy (`privacy_dp.csv`) is evaluated explicitly via an RDP accountant.
