# Pre-registration: round 3 (every hospital, a union augmentation, external data)

- **Written:** 28 Nov 2026, about 19:15, before any round-3 run started and before any PatchCamelyon prediction was computed.
- **Committed:** to `omarzyd/esm-runs` together with the code that runs it. The commit time is the timestamp.
- **Changes:** nothing in this file changes after the first round-3 result. Corrections, if any, get added at the end with a time.

## 1. What we already know (this is what the round is designed from)

**W2 passed all four pre-registered tests** (`results/analysis/W2_RESULTS.md`). On test hospital 2, averaged weights (SWA) give:

| Arm | Hospital 2, SWA (10 seeds) |
|---|---|
| CMA-MAE | 95.18 ± 0.25 |
| random13 | 95.21 ± 0.20 |
| targeted (Gao port) | 91.98 ± 0.77 |
| ERM (5 seeds) | 71.02 ± 3.60 |

**The same W2 models on hospital 1** (the validation hospital; the prepared 10,000-patch subset). SWA uses no checkpoint selection, so hospital 1 is a second unseen hospital for this readout:

| Arm | Hospital 1, SWA | Mean per-epoch accuracy, epochs 5–9 |
|---|---|---|
| CMA-MAE | 92.08 ± 0.53 | 88.42 |
| random13 | 91.98 ± 0.59 | 88.46 |
| targeted | 93.42 ± 0.21 | 89.59 |
| ERM | 80.22 ± 1.06 | 80.28 |

- **The ranking flips on hospital 1.** Targeted stain jitter beats the genome by 1.3 points (paired, p = 2e-5). So the genome's lead is specific to hospital 2 so far.
- **The validation hospital alone supports averaging.** For every augmented arm, SWA beats the mean epoch by 3.5–4 points on hospital 1. No test data is needed to justify it.

**Hospital 2 is close to its ceiling for this model family** (diagnostics that use test labels; analysis only):
- The best possible decision threshold gives 95.5 for the genome arms. An ensemble of 10 SWA models gives 95.5.
- 2.4% of patches are wrong on all 10 seeds, and 92% of those are tumour patches. Most of them are also missed by the targeted arm.
- For the targeted arm, the best threshold gives 94.9 against 92.0 at 0.5. Its loss on hospital 2 is a calibration shift (bias), as W2's H4 said.

**So the open questions are the other hospitals, not another decimal on hospital 2.**

## 2. Design (fixed)

Training recipe: `CFG["W3"]` and `CFG["L"]` equal the W2 recipe. Readouts: R0 (validation-selected checkpoint) and **R1 (SWA over epochs 5–9, primary)**. The test-time-augmentation readout is dropped, because it did not help in W2.

### A. Leave-one-hospital-out (the frozen W2 method on every hospital)

| Test hospital | Training hospitals | Validation hospital (for R0 only) | Runs |
|---|---|---|---|
| 2 | 0, 3, 4 | 1 | W2 (done, 10 seeds) |
| 1 | 0, 3, 4 | none needed for R1 | W2 models (done, 10 seeds, 10k subset, R1 only) |
| 3 | 0, 1, 2 | 4 (10k subset) | `L3`, seeds 20–22 |
| 4 | 0, 1, 2 | 3 (10k subset) | the same `L3` runs (second readout) |
| 0 | 2, 3, 4 | 1 (prepared 10k subset) | `L0`, seeds 20–22 |

- Training uses every prepared patch of the training hospitals. The test set is every prepared patch of the test hospital. Realism bounds come from that run's training hospitals only.
- Arms: CMA-MAE, random13, targeted, r13gao (below); ERM with seeds 20–21, lowest priority.

### B. Union arm `r13gao`

- **What it is.** The random13 pool, built exactly as before. In training, each augmented view uses one of two families, chosen with probability 1/2: a genome from the pool, or Gao's stain jitter (σ = 0.1). 25% of views stay clean, as in random13. Nothing is tuned.
- **Why.** Each family wins on one hospital (§1), and they fail in different ways (calibration bias for stain jitter, none of the scanner genes; weaker stain range for the genome).
- **How it is judged.** On the validation hospital, which the WILDS rules allow for method choice. The test hospital does not enter the choice.
- **Runs.** `W3-r13gao`, seeds 10–19 (the W2 seeds, so comparisons with W2 arms are paired by seed), plus the LOHO runs above.

### C. External check: PatchCamelyon (PCam) test split

- 32,768 patches from Camelyon16 slides, built by other authors with the same patch size and the same label rule (tumour in the central 32 × 32 pixels).
- Different patients and a different extraction pipeline. **Not** new scanners: Camelyon16 comes from two centres that also took part in Camelyon17.
- Every W2 SWA model (35 runs) and every `W3-r13gao` SWA model is evaluated as it is: no adaptation, threshold 0.5. Standard checkpoints are evaluated too, for all runs or for none.

### D. Averaging window (sensitivity only)

Every round-3 run also reads out SWA over epochs 3–9 and 7–9. These are reported next to the primary window (5–9) and are never used to pick a result.

## 3. Hypotheses and tests (α = 0.05)

| | Question | Test |
|---|---|---|
| **G1** | Does averaging help the genome on hospitals it was not developed on? | CMA-MAE, R1 − R0 > 0 over the 9 (hospital × seed) pairs of hospitals 0, 3, 4; one-sided paired t. Also per hospital. |
| **G2** | Genome against stain jitter on the new hospitals | CMA-MAE R1 − targeted R1 over the same 9 pairs; two-sided paired t. Per-hospital differences reported. |
| **U1 (selection)** | Is the union better than the genome alone on the validation hospital? | r13gao − random13, hospital 1 SWA accuracy, paired by seed (10–19), one-sided paired t. **If it passes, r13gao becomes the recommended method. If not, the genome alone stays.** |
| **U2** | The union on test hospital 2 | r13gao R1 against ContriMix 94.6 ± 1.2 (n = 10): Welch non-inferiority (δ = 1) and two-sided Welch difference. Paired against random13 and targeted (W2, same seeds). |
| **U3** | The union on hospitals 0, 3, 4 | r13gao R1 against random13 and against targeted over the 9 pairs; two-sided paired t; Holm over the two. |
| **E1** | Does the hospital-2 ranking hold on PCam? | CMA-MAE − targeted, SWA accuracy on PCam test, paired by seed; two-sided. Accuracy and AUC for every arm. |

**The real-world summary (descriptive, reported whatever it shows).** One table of method × the five hospitals at R1, with two numbers per method: the **mean over hospitals** and the **worst hospital**.

**Wording we commit to.**
- "Generalises across hospitals" is claimed for a method only if it has the best mean over the five hospitals **and** is within 1 point of the best method on every hospital. From §1, the genome alone already misses the second condition on hospital 1. Otherwise the paper lists where the method wins and where it loses.
- "Better than ContriMix" is claimed only if the two-sided Welch test gives p < 0.05. Otherwise the wording stays "matches, with a higher mean".

**Secondary (descriptive):** predicted and true tumour rate per hospital and arm; random13 against CMA-MAE on the new hospitals; ERM; R0 on PCam; the averaging windows (D).

## 4. Rules

1. Every round-3 run is reported; no seed is dropped. A run that fails for a technical reason is rerun with the same seed.
2. No setting changes after the first round-3 result.
3. Seeds are fixed above. If quota or time stops some runs, the analysis uses the complete seeds and says which. Stopping is never decided from results.
4. Hospital 1 numbers come from a 10,000-patch random subset, and the paper says so.
5. The limits already stated for W2 stay: ContriMix was not rerun, and it might gain from averaging too.
6. Weight averaging is not new for pathology (PathoWAve, arXiv 2406.15685, reports 94.36 with a ResNet-50 and no seed spread). The paper cites it and does not claim averaging as a contribution.

## Corrections

(none)
