# Hierarchical Speculative Decoding: MLSys experiment record

This document records the paper experiments and their status at the time of the study.
For a fresh checkout, use the [release instructions](../README.md).

Three-tier speculative decoding in a **single SGLang process**: a quantized DFlash block drafter (`INT4`, 16 tokens/pass) proposes candidate blocks to an on-GPU 4-bit target replica (`NVFP4A16` with an `INT8` draft-side `lm_head`), which filters and extends proposals across multiple inner rounds before the `BF16` target verifies the accumulated buffer in one wide forward pass. In the production one-server stack (`sglang_plugin/`), the hierarchy reuses `BF16`'s prompt prefill KV cache (`TINYML_HIER_SHARED_PREFILL=1`), triggers early verification via cumulative replica uncertainty (`TINYML_HIER_RISK_CAP`) for exact/tie-preserving decoding (`B = 1`), and supports stop-token-protected exact (`r3`) and lossy (`r4`, $\delta > 0$) batched verification across `BSZ = 1, 2, 4, 8`.

- **Chronological experiment ledger (77 entries):** [`experiments/LOG.md`](../experiments/LOG.md) (generated from [`tools/ledger.py`](../tools/ledger.py))
- **Compact paper CSV tables (`Qwen3-8B`, L40S):** [`experiments/tables/exp2_mlsys/`](../experiments/tables/exp2_mlsys/)
- **How to draw paper figures (sizes, colours per method, captions):** [`FIGURES.md`](FIGURES.md)
- **Cross-GPU hardware & correctness audit (`RTX A6000`, `L40S`, `L4`, `A100`, `H200`, `B200`):** [`experiments/engaging/handoff.md`](../experiments/engaging/handoff.md) · [`experiments/engaging/technical-report.md`](../experiments/engaging/technical-report.md) · [`experiments/engaging/validation.json`](../experiments/engaging/validation.json)

---

## 1. MLSys experiment coverage (`L40S` + `RTX A6000`)

“Remaining” identifies work outside the reported measurements, not steps required to reproduce them.

| Item | Paper Deliverable | Status | Completed Scope & Key Result | Remaining Scope |
| --- | --- | --- | --- | --- |
| **#1** | **4 Models on NVIDIA L40S** | **Complete (four models, batch size 1)** | Qwen3-4B, Qwen3-8B, Llama 3.1 8B and Gemma 4 12B evaluated on the same 464-prompt Standard panel with matched DFlash controls. The matched q276 follow-up covers the three transferred models. [Results and supporting experiments](../experiments/engaging/technical-report.md#four-model-evaluation-on-l40s) · [Paper table](../experiments/four-model-l40s/experiment-1-tuned-table.tex) · [Poster figures](../poster/exp1_four_models/) | The full 12-arm, eight-benchmark and batch-size sweep is available for Qwen3-8B through items #2, #5 and #7. |
| **#2** | **Lossy-spec speedup & acceptance length across math, code, chat, translation** | **DONE (`Qwen3-8B`, L40S)** | Evaluated across **8 benchmarks / 912 prompts** in 3 SHA-locked manifests (`standard_v1.jsonl` 464 held-out `[0% in q276]`; `untouched_v1.jsonl` 320 OOD `[0% in q276]`; `quantcal_eval128.jsonl` 128 `[100% in q276]`). Exact `hier_d0` reaches **`1.318×`** (`4.36×` BF16, $\tau_{\text{outer}}=17.27$) on Standard and **`1.333×`** (`4.11×` BF16, $\tau_{\text{outer}}=17.99$) on OOD; lossy `hier_d1` reaches **`1.676×`** (`5.97×` BF16, $\tau_{\text{outer}}=45.88$) and **`1.682×`** (`5.61×` BF16, $\tau_{\text{outer}}=43.67$). | Extend to remaining models in Item #1 and A6000 in Item #6. |
| **#3** | **Acceptance rate vs. lossy threshold $\delta$ fine curve** | **Remaining** | Coarse grid $\delta \in \{0, 10^{-4}, 0.5, 1.0\}$ completed end-to-end on GPU (`B = 1`) and $\delta \in \{0, 0.5, 1.0\}$ across `BSZ = 1..8` (plus offline trace replay across $\delta \in [0, 2.0]$ in Study 3). | Run fine GPU sweep points (e.g., $\delta \in \{0.1, 0.25, 2.0\}$) on the locked one-server stack (`hier` + matched `direct`). |
| **#4** | **Acceptance length & speedup across outer buffer sizes $K$** | **Remaining** | Production defaults validated at $K=48$ (`B=1`, $\delta \le 10^{-4}$), $K=64$ (`B=1`, $\delta \in \{0.5, 1.0\}$), and $K=48/64$ batched (`r3`/`r4`). Earlier two-server/prototype $K \in \{16..160\}$ sweeps in LOG 22 / Study 12. | Sweep $K \in \{16, 32, 48, 64, 96, 128\}$ on the final `W8`+`INT4`+shared-prefill one-server stack (with and without `early_risk`). |
| **#5a** | **Generative task quality + BF16 logit fidelity across $\delta$** | **DONE (`δ ∈ {0, 10⁻⁴, 0.5, 1.0}`)** | Exact numeric / isolated sandbox `pass@1` across **5 benchmarks** (`GSM8K`, `SVAMP`, `HumanEval`, `MBPP`, `BigCodeBench`) + teacher-forced BF16 NLL divergence (`≤0.25 nat` rate & mean/max $\Delta\text{NLL}$) across **all 8 benchmarks**. | *Optional follow-up:* push $\delta \ge 2.0$ to locate quality breakdown point, or add `lm_eval` CLI / LLM-as-judge on MT-Bench if desired. |
| **#5b** | **Speedup across batch sizes (`BSZ = 1, 2, 4, 8`)** | **DONE (`Qwen3-8B`, L40S)** | Completed on both **Standard (256 prompts)** and **Untouched OOD (192 prompts)** across $\delta \in \{0, 0.5, 1.0\}$ (`r3_hier` / `r4_hier` vs. matched `direct_w8_int8`, `bf16`, and `replica_dflash`). Exact wins through `BSZ = 4`; lossy ($\delta = 0.5, 1.0$) wins through `BSZ = 8` (`514–542 tok/s`). | Replicate on RTX A6000 (Item #6) if needed for multi-GPU batch comparison. |
| **#6** | **RTX A6000 evaluation** | **Remaining** | Baseline & partial component runs on A6000 (`1.13×` plain exact, `1.21×–1.30×` `W8`/`INT4` exact, `1.33×–1.44×` relaxed; see [`experiments/engaging/handoff.md`](../experiments/engaging/handoff.md)). | Run unified `exp2_runner.py` stack (`W8` replica + `INT4` drafter + shared prefill, 12-arm `table1` + `batch`) on **RTX A6000**. |
| **#7** | **Complete Baselines** | **DONE (`Qwen3-8B`, L40S)** | All **12 matched arms** measured on identical GPU allocations: `BF16 AR`, `Stock BF16 DFlash`, `Tuned W8/INT8 DFlash`, `DFlash + Lossy (δ=0.5, 1.0)`, **both** definitions of *"quantizing the verifier"* (`Unchecked 4-bit + DFlash` **and** exact `QuantSpec γ=8` 4-bit AR $\rightarrow$ BF16), and `Ours` ($\delta \in \{0, 10^{-4}, 0.5, 1.0\}$). | Mirror key baseline subset on additional models (Item #1) and A6000 (Item #6). |
| **#8** | **Middle-drafter (replica) quantization sweep** | **Remaining** | `NVFP4A16` (Marlin weight-only 4-bit + `W8` `lm_head`) established as primary L40S replica; `NVFP4` W4A4 tested on B200 (`LOG 8, 42`). | Sweep middle-model precision across **`NVFP4A16`, `INT4` (`W4A16`), `INT8`, and `FP8`** on L40S (`Qwen3-8B`) comparing round latency, BF16 agreement, and end-to-end tok/s. |

---

## 2. Key Findings & Corrected Takeaways (What Changed vs. Early Prototypes)

Earlier prototype runs in this repository used a two-server HTTP harness, a 32-prompt calibration set, or unquantized BF16 draft projections. Several caveats from those early runs **no longer hold** once the full one-server stack (`W8` replica `lm_head` + `INT4` DFlash layers + shared `BF16` prefill + cumulative-risk early stopping) is enabled:

1. **Natural language (`Chat` & `Translation`) is a clean win, not a loss.**
   - *Legacy caveat:* Two-server HTTP runs without shared prefill or risk-capped stopping (`LOG 16, 39`) measured `0.59×–0.72×` on Chat and `0.97×` on Translation at $\delta = 0$.
   - *Full-stack result:* Exact `hier_d0` beats Tuned W8/INT8 DFlash (`direct_d0`) on **every single benchmark across both suites**, including **`1.229×` on MT-Bench Chat-80** (`1.326×` vs. Stock BF16 DFlash, `3.09×` BF16), **`1.200×` on OOD Spec-Bench Chat-32**, and **`1.565×` on OOD Translation-32** (`3.15×` BF16). Under lossy verification ($\delta = 1.0$), **MT-Bench Chat-80 jumps to `1.676×` over `direct_d1`** (`4.53×` BF16) and **OOD Chat-32 to `1.678×`** (`4.59×` BF16).
2. **Batch scaling (`BSZ = 1..8`) stays ahead through `BSZ = 4` exact and `BSZ = 8` lossy.**
   - *Legacy caveat:* Prior A6000 batching with an unquantized BF16 drafter dropped below parity at `BSZ = 4` (`0.968×`), and batching on L40S was previously unmeasured.
   - *Full-stack result:* With the `INT4` drafter and `W8` replica projection on L40S, **exact `r3_hier` ($\delta = 0$) beats matched `direct_w8_int8` through `BSZ = 4`** (`1.091×, 1.042×, 1.052×` on Standard; `1.097×, 1.042×, 1.030×` on OOD), crossing below parity only at `BSZ = 8` (`0.955×` Standard, `0.872×` OOD) as 8-lane wide verification approaches compute saturation. With stop-token-protected relaxed batched verification (`sglang_plugin/tinyml_sglang/batched.py`), **lossy `r4_hier` ($\delta = 0.5, 1.0$) stays ahead across all `BSZ = 1..8`** (`1.208× → 1.212× → 1.193× → 1.041×` on Standard at $\delta = 1.0$, reaching **`514.1 tok/s`** on Standard and **`542.1 tok/s`** on OOD). Inner and outer acceptance lengths ($\tau_{\text{inner}} \approx 3.8\text{–}4.0$, $\tau_{\text{outer}} \approx 10.0$ for exact `r3` and `14.4–15.4` for lossy `r4`) are empirically **invariant across `BSZ = 1..8`**.
3. **Calibration overfitting (`q276`) is `<0.1%` within-domain.**
   - *Legacy caveat:* Quantizing GPTQ on 32 sequences (`LOG 47`) inflated in-calibration speedup (`1.31×` vs. `1.09×` held-out).
   - *Full-stack result:* With the 276-prompt `q276` replica, `hier_d0 / direct_d0` on math is **`1.503×`** inside `q276` (`quantcal_eval128` GSM8K) vs. **`1.504×`** on held-out GSM8K (`standard_v1`, `[0% in q276]`) vs. **`1.502×`** on untouched OOD SVAMP (`untouched_v1`, `[0% in q276]`) — zero calibration overfitting (`<0.1%` spread). Overall `quantcal_eval128` is higher (`1.487×` vs. `1.318×` on `standard_v1`) solely because `quantcal_eval128` is 84% math and 0% chat, whereas `standard_v1` mixes GSM8K, HumanEval, MBPP, and MT-Bench Chat.
4. **Lossy hierarchical decoding Pareto-dominates lossy Direct DFlash on BOTH speed and BF16 fidelity.**
   - At matched $\delta = 1.0$, `hier_d1` is **`1.676×` faster** than `direct_d1` on Standard (`276.8` vs. `168.2 tok/s`, `5.968×` BF16) and **`1.682×` faster** on OOD (`262.4` vs. `153.4 tok/s`, `5.606×` BF16), **while staying closer to BF16 greedy logits**: **`80.6%` vs. `64.4%`** of prompts within `≤0.25 nat` on Standard (mean first-divergence $\Delta\text{NLL}$ `0.155` vs. `0.301` nats; max `1.50` vs. `2.25` nats) and **`73.4%` vs. `57.2%`** on OOD (mean $\Delta\text{NLL}$ `0.229` vs. `0.359` nats). Because the 8B 4-bit replica rejects noisy 1B-drafter tokens first, BF16's $\delta$-window only evaluates tokens already endorsed by an 8B model. Meanwhile, `Unchecked 4-bit + DFlash` (`replica_dflash`, `381.4 tok/s`) degrades to `62.7%` (`55.3%` OOD) within `≤0.25 nat` with tail divergences up to `9.75` nats.
5. **Shared BF16 prefill cuts Time-To-First-Token (TTFT) by 42%–44%.**
   - Copying BF16's prompt KV/hidden state into the replica/drafter (`TINYML_HIER_SHARED_PREFILL=1`) drops mean TTFT to **`31.6 ms`** on Standard (`33.4 ms` OOD) vs. **`56.3 ms`** (`57.9 ms` OOD) for Tuned Direct DFlash, **`58.5 ms`** for Stock DFlash, **`50.8 ms`** for plain BF16, and **`134.4 ms`** (`138.7 ms` OOD) for `QuantSpec γ=8`.
6. **Exp #1 — Zero-logit-loss BF16 ties ($\delta = 10^{-4}$) + cumulative-risk early verify confirmed on GPU.**
   - Tested on 255 held-out GSM8K + HumanEval prompts (`evalL_exp1_d0`, `evalL_exp1_ties`, `evalL_exp1_ties_risk`) using the plain 32-prompt checkpoint (`K=48`, before `W8`/`INT4`/shared-prefill): exact `1.109×` (`[1.070, 1.148]`) $\rightarrow$ ties kept **`1.184×`** (`[1.146, 1.224]`) $\rightarrow$ ties + risk cap **`1.243×`** (`[1.215, 1.272]`), slashing wasted draft tokens **`4.1×`** (`11.4 → 2.8` tok/cycle) while producing **`256/256` bit-identical outputs** to `evalL_exp1_ties` (`LOG 74`).

---

## 3. Consolidated Paper Results (`Qwen3-8B` · NVIDIA L40S & Hardware Regime)

Machine-readable CSVs for Tables 3.1–3.4 are tracked in [`experiments/tables/exp2_mlsys/`](../experiments/tables/exp2_mlsys/) and regenerated from raw run folders by `python -m tools.plot_exp2_mlsys`. Every speedup is paired against the `BF16` and matched `Direct` runs executed on the **same physical GPU** with 2,000-sample stratified bootstrap 95% confidence intervals, and every traced hierarchical run (`hier_d0`, `hier_ties`, `hier_d05`, `hier_d1`) matched its uninstrumented timed run bit-for-bit (`464/464` Standard, `320/320` OOD, `128/128` CalCheck).

### 3.1 Standard Held-Out Suite (`standard_v1.jsonl`, 464 prompts, `[0% in q276]`, `B = 1`)

128 GSM8K + 128 HumanEval + 128 MBPP + 80 MT-Bench Chat (`sha256: e68e4977...`, verified 0% ID and normalized-text overlap with `q276`).

| Arm | Method | tok/s | vs BF16 (95% CI) | vs Matched Direct (95% CI) | GSM8K × | HumanEval × | MBPP × | Chat × | $\tau_{\text{outer}}$ / $\tau$ | TTFT (ms) | GSM8K Acc | HumanEval Acc | MBPP Acc | ≤0.25 nat (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16` | BF16 AR | 46.4 | 1.000× | — | 1.00× | 1.00× | 1.00× | 1.00× | — | 50.8 | 93.0% | 77.3% | 72.7% | 100.0% |
| `direct_stock_d0` | Stock DFlash (BF16, $\delta=0$) | 142.1 | 3.074× [2.911, 3.271] | — | 4.07× | 4.29× | 3.61× | 2.33× | 4.34 | 58.5 | 91.4% | 77.3% | 71.9% | 99.4% |
| `quantspec_g8` | QuantSpec (`STANDALONE` $\gamma=8$) | 78.1 | 1.690× [1.653, 1.727] | — | 1.85× | 1.57× | 1.43× | 1.65× | 7.68 | 134.4 | 91.4% | 77.3% | 71.9% | 99.6% |
| `direct_d0` | Tuned DFlash (W8/INT8, $\delta=0$) | 153.1 | 3.313× [3.138, 3.523] | — | 4.39× | 4.59× | 3.88× | 2.52× | 4.34 | 56.3 | 91.4% | 77.3% | 71.9% | 99.6% |
| `direct_ties` | Tuned DFlash ($\delta=10^{-4}$) | 154.3 | 3.381× [3.193, 3.604] | — | 4.44× | 4.64× | 3.91× | 2.59× | 4.38 | 56.2 | 92.2% | 75.8% | 72.7% | 99.6% |
| `direct_d05` | DFlash + Lossy ($\delta=0.5$) | 163.9 | 3.506× [3.288, 3.737] | — | 4.63× | 4.83× | 3.92× | 2.69× | 4.67 | 56.1 | 94.5% | 75.8% | 72.7% | 80.2% |
| `direct_d1` | DFlash + Lossy ($\delta=1.0$) | 168.2 | 3.560× [3.338, 3.798] | — | 4.84× | 4.77× | 3.96× | 2.70× | 4.80 | 56.1 | 90.6% | 74.2% | 73.4% | 64.4% |
| `replica_dflash` | Unchecked 4-bit + DFlash | 381.4 | 7.977× [7.515, 8.489] | — | 10.75× | 11.06× | 9.49× | 6.00× | 4.37 | 26.6 | 91.4% | 78.1% | 73.4% | 62.7% |
| `hier_d0` | **Ours (Hier, $\delta=0$)** | **201.2** | **4.364×** [4.069, 4.707] | **1.318×** [1.282, 1.353] | **6.60×** | **5.99×** | **5.64×** | **3.09×** | **17.27** | **31.6** | **93.0%** | **75.8%** | **71.1%** | **99.6%** |
| `hier_ties` | **Ours (Hier, $\delta=10^{-4}$)** | **206.7** | **4.460×** [4.148, 4.815] | **1.319×** [1.284, 1.356] | **6.63×** | **6.08×** | **5.72×** | **3.19×** | **17.66** | **31.6** | **92.2%** | **74.2%** | **71.1%** | **99.1%** |
| `hier_d05` | **Ours (Hier, $\delta=0.5$)** | **232.4** | **4.993×** [4.526, 5.511] | **1.424×** [1.351, 1.504] | **8.36×** | **6.99×** | **6.10×** | **3.41×** | **40.51** | **31.7** | **91.4%** | **71.9%** | **72.7%** | **86.4%** |
| `hier_d1` | **Ours (Hier, $\delta=1.0$)** | **276.8** | **5.968×** [5.601, 6.371] | **1.676×** [1.624, 1.726] | **8.44×** | **7.33×** | **6.30×** | **4.53×** | **45.88** | **31.7** | **91.4%** | **72.7%** | **72.7%** | **80.6%** |

**Per-benchmark `Ours / Matched Direct` speedup & BF16 teacher-forced divergence on `standard_v1`:**
- `hier_d0 / direct_d0`: **1.504×** GSM8K · **1.304×** HumanEval · **1.453×** MBPP · **1.229×** MT-Bench Chat (`1.420×` overall vs. `direct_stock_d0`, `2.583×` vs. `quantspec_g8`).
- `hier_d05 / direct_d05`: **1.803×** GSM8K · **1.447×** HumanEval · **1.558×** MBPP · **1.271×** MT-Bench Chat.
- `hier_d1 / direct_d1`: **1.745×** GSM8K · **1.538×** HumanEval · **1.593×** MBPP · **1.676×** MT-Bench Chat.
- Teacher-forced first-divergence $\Delta\text{NLL}$ (mean across all 464 prompts / max): `hier_d0` `0.019 / 0.50` nats (`direct_d0` `0.016 / 0.50`) · `hier_d05` **`0.106 / 1.00`** vs. `direct_d05` `0.144 / 0.75` · `hier_d1` **`0.155 / 1.50`** vs. `direct_d1` `0.301 / 2.25` · `replica_dflash` `0.710 / 9.75` nats.

### 3.2 Untouched OOD Suite (`untouched_v1.jsonl`, 320 prompts, `[0% in q276]`, `B = 1`)

128 SVAMP + 128 pure-stdlib BigCodeBench (`v0.1.4` Complete split) + 32 unseen Spec-Bench Chat + 32 unseen Spec-Bench Translation (`sha256: 99fc0dd0...`, 0% overlap with all prior splits).

| Arm | Method | tok/s | vs BF16 (95% CI) | vs Matched Direct (95% CI) | SVAMP × | BigCodeBench × | Chat × | Translation × | $\tau_{\text{outer}}$ / $\tau$ | TTFT (ms) | SVAMP Acc | BigCodeBench Acc | ≤0.25 nat (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16` | BF16 AR | 46.3 | 1.000× | — | 1.00× | 1.00× | 1.00× | 1.00× | — | 51.9 | 96.1% | 53.9% | 100.0% |
| `direct_stock_d0` | Stock DFlash (BF16, $\delta=0$) | 132.6 | 2.876× [2.700, 3.077] | — | 3.45× | 3.20× | 2.29× | 1.90× | 4.09 | 60.0 | 96.9% | 53.9% | 99.1% |
| `quantspec_g8` | QuantSpec (`STANDALONE` $\gamma=8$) | 75.4 | 1.637× [1.591, 1.688] | — | 1.67× | 1.60× | 1.68× | 1.13× | 7.55 | 138.7 | 96.9% | 53.9% | 98.8% |
| `direct_d0` | Tuned DFlash (W8/INT8, $\delta=0$) | 142.3 | 3.085× [2.895, 3.300] | — | 3.70× | 3.42× | 2.47× | 2.02× | 4.09 | 57.9 | 96.9% | 53.9% | 99.1% |
| `direct_ties` | Tuned DFlash ($\delta=10^{-4}$) | 144.0 | 3.131× [2.932, 3.357] | — | 3.74× | 3.43× | 2.54× | 2.01× | 4.14 | 58.0 | 97.7% | 54.7% | 98.4% |
| `direct_d05` | DFlash + Lossy ($\delta=0.5$) | 149.3 | 3.260× [3.062, 3.501] | — | 3.93× | 3.43× | 2.72× | 2.03× | 4.31 | 57.9 | 95.3% | 53.9% | 79.1% |
| `direct_d1` | DFlash + Lossy ($\delta=1.0$) | 153.4 | 3.333× [3.124, 3.579] | — | 4.09× | 3.53× | 2.74× | 2.02× | 4.42 | 58.0 | 96.1% | 53.9% | 57.2% |
| `replica_dflash` | Unchecked 4-bit + DFlash | 351.4 | 7.535× [7.032, 8.141] | — | 9.24× | 8.47× | 5.88× | 4.89× | 4.10 | 28.8 | 95.3% | 53.1% | 55.3% |
| `hier_d0` | **Ours (Hier, $\delta=0$)** | **196.2** | **4.113×** [3.800, 4.473] | **1.333×** [1.280, 1.385] | **5.56×** | **4.66×** | **2.96×** | **3.15×** | **17.99** | **33.4** | **96.1%** | **53.9%** | **99.1%** |
| `hier_ties` | **Ours (Hier, $\delta=10^{-4}$)** | **201.7** | **4.285×** [3.955, 4.665] | **1.369×** [1.315, 1.423] | **5.80×** | **4.84×** | **3.10×** | **3.24×** | **18.62** | **33.2** | **96.1%** | **54.7%** | **98.8%** |
| `hier_d05` | **Ours (Hier, $\delta=0.5$)** | **222.5** | **4.688×** [4.229, 5.236] | **1.438×** [1.351, 1.537] | **6.90×** | **5.23×** | **3.26×** | **3.45×** | **38.48** | **33.3** | **94.5%** | **57.0%** | **83.4%** |
| `hier_d1` | **Ours (Hier, $\delta=1.0$)** | **262.4** | **5.606×** [5.210, 6.061] | **1.682×** [1.621, 1.751] | **7.03×** | **5.81×** | **4.59×** | **3.56×** | **43.67** | **33.4** | **95.3%** | **56.2%** | **73.4%** |

**Per-benchmark `Ours / Matched Direct` speedup & BF16 divergence on `untouched_v1`:**
- `hier_d0 / direct_d0`: **1.502×** SVAMP · **1.364×** BigCodeBench · **1.200×** Spec-Bench Chat · **1.565×** Translation.
- `hier_ties / direct_ties`: **1.548×** SVAMP · **1.412×** BigCodeBench · **1.220×** Spec-Bench Chat · **1.611×** Translation.
- `hier_d05 / direct_d05`: **1.756×** SVAMP · **1.527×** BigCodeBench · **1.200×** Spec-Bench Chat · **1.705×** Translation.
- `hier_d1 / direct_d1`: **1.720×** SVAMP · **1.646×** BigCodeBench · **1.678×** Spec-Bench Chat · **1.760×** Translation.
- Teacher-forced first-divergence $\Delta\text{NLL}$ (mean across all 320 prompts / max): `hier_d0` `0.027 / 0.50` nats (`direct_d0` `0.023 / 0.50`) · `hier_d05` **`0.129 / 0.75`** vs. `direct_d05` `0.163 / 0.75` · `hier_d1` **`0.229 / 2.00`** vs. `direct_d1` `0.359 / 1.50` · `replica_dflash` `0.713 / 8.25` nats.

### 3.3 Calibration-Included Reference (`quantcal_eval128.jsonl`, 128 prompts, `[100% in q276]`, `B = 1`)

108 GSM8K + 20 HumanEval sampled deterministically from `quantcal.jsonl` (`sha256: 62e926ac...`) to audit within-calibration vs. held-out behavior.

| Arm | Method | tok/s | vs BF16 (95% CI) | vs Matched Direct (95% CI) | GSM8K × | HumanEval × | $\tau_{\text{outer}}$ / $\tau$ | TTFT (ms) | GSM8K Acc | HumanEval Acc | ≤0.25 nat (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16` | BF16 AR | 46.5 | 1.000× | — | 1.00× | 1.00× | — | 51.8 | 92.6% | 85.0% | 100.0% |
| `direct_d0` | Tuned DFlash (W8/INT8, $\delta=0$) | 201.4 | 4.229× [4.058, 4.403] | — | 4.21× | 4.61× | 5.78 | 56.7 | 92.6% | 85.0% | 99.2% |
| `direct_d05` | DFlash + Lossy ($\delta=0.5$) | 210.2 | 4.484× [4.309, 4.664] | — | 4.47× | 4.70× | 6.06 | 56.7 | 94.4% | 85.0% | 68.8% |
| `hier_d0` | **Ours (Hier, $\delta=0$)** | **289.8** | **6.289×** [6.059, 6.532] | **1.487×** [1.445, 1.534] | **6.33×** | **5.69×** | **24.14** | **39.8** | **92.6%** | **85.0%** | **97.7%** |
| `hier_ties` | **Ours (Hier, $\delta=10^{-4}$)** | **301.7** | **6.350×** [6.051, 6.655] | — | **6.39×** | **5.75×** | **25.00** | **39.5** | **91.7%** | **85.0%** | **99.2%** |
| `hier_d05` | **Ours (Hier, $\delta=0.5$)** | **366.5** | **7.825×** [7.488, 8.136] | **1.745×** [1.671, 1.810] | **8.01×** | **5.62×** | **49.98** | **39.6** | **91.7%** | **85.0%** | **92.2%** |

### 3.4 Batch-Size Scaling (`BSZ = 1, 2, 4, 8` · `Qwen3-8B` · NVIDIA L40S)

Homogeneous 8-prompt dataset blocks split into exact batches of `B = 1, 2, 4, 8` (`--max-running-requests B`). Batched hierarchy uses fixed inner rounds (`r3` with $K=48$ at $\delta=0$; `r4` with $K=64$ at $\delta \in \{0.5, 1.0\}$); `hier_full_*_b1` rows show the full single-request stack (`shared_prefill` + `early_risk`) on the exact same panel for reference.

#### Standard Batch Panel (`256` prompts: 64 GSM8K, 64 HumanEval, 64 MBPP, 64 MT-Bench Chat)

| Arm | B | tok/s | vs BF16@B (95% CI) | vs Matched Direct@B (95% CI) | $\tau_{\text{outer}}$ / $\tau_{\text{direct}}$ | $\tau_{\text{inner}}$ | Active Lanes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16_b1` | 1 | 46.5 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b1` | 1 | 144.7 | 3.114× [2.911, 3.370] | — | 4.06 | — | — |
| `r3_hier_w8_int4_d0_b1` | 1 | 157.9 | 3.398× [3.163, 3.692] | **1.091×** [1.073, 1.112] | 10.04 | 3.84 | 1.00 |
| `direct_w8_int8_d05_b1` | 1 | 153.7 | 3.308× [3.085, 3.593] | — | 4.40 | — | — |
| `r4_hier_w8_int4_d05_b1` | 1 | 183.9 | 3.957× [3.712, 4.278] | **1.196×** [1.168, 1.223] | 14.41 | 3.86 | 1.00 |
| `direct_w8_int8_d1_b1` | 1 | 158.0 | 3.400× [3.165, 3.707] | — | 4.50 | — | — |
| `r4_hier_w8_int4_d1_b1` | 1 | 190.9 | 4.108× [3.852, 4.429] | **1.208×** [1.176, 1.237] | 15.17 | 3.92 | 1.00 |
| `replica_dflash_w8_int4_b1` | 1 | 358.6 | 7.717× [7.224, 8.356] | — | 4.07 | — | — |
| `bf16_b2` | 2 | 67.5 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b2` | 2 | 211.4 | 3.131× [2.887, 3.443] | — | 4.07 | — | — |
| `r3_hier_w8_int4_d0_b2` | 2 | 220.3 | 3.263× [2.990, 3.628] | **1.042×** [1.015, 1.072] | 9.92 | 3.82 | 1.48 |
| `direct_w8_int8_d05_b2` | 2 | 219.7 | 3.254× [2.968, 3.615] | — | 4.31 | — | — |
| `r4_hier_w8_int4_d05_b2` | 2 | 262.7 | 3.890× [3.578, 4.283] | **1.195×** [1.165, 1.226] | 14.50 | 3.87 | 1.49 |
| `direct_w8_int8_d1_b2` | 2 | 230.4 | 3.413× [3.117, 3.775] | — | 4.48 | — | — |
| `r4_hier_w8_int4_d1_b2` | 2 | 279.2 | 4.135× [3.815, 4.543] | **1.212×** [1.168, 1.260] | 15.43 | 3.97 | 1.48 |
| `replica_dflash_w8_int4_b2` | 2 | 504.6 | 7.473× [6.863, 8.294] | — | 4.13 | — | — |
| `bf16_b4` | 4 | 103.6 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b4` | 4 | 288.9 | 2.788× [2.575, 3.032] | — | 4.03 | — | — |
| `r3_hier_w8_int4_d0_b4` | 4 | 303.7 | 2.932× [2.709, 3.211] | **1.052×** [1.017, 1.093] | 10.17 | 3.86 | 2.08 |
| `direct_w8_int8_d05_b4` | 4 | 298.2 | 2.878× [2.667, 3.133] | — | 4.29 | — | — |
| `r4_hier_w8_int4_d05_b4` | 4 | 346.0 | 3.340× [3.086, 3.628] | **1.161×** [1.118, 1.203] | 14.36 | 3.85 | 2.05 |
| `direct_w8_int8_d1_b4` | 4 | 312.5 | 3.017× [2.793, 3.284] | — | 4.48 | — | — |
| `r4_hier_w8_int4_d1_b4` | 4 | 372.9 | 3.600× [3.310, 3.921] | **1.193×** [1.164, 1.222] | 15.26 | 3.94 | 2.07 |
| `replica_dflash_w8_int4_b4` | 4 | 650.0 | 6.274× [5.784, 6.823] | — | 4.07 | — | — |
| `bf16_b8` | 8 | 160.3 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b8` | 8 | 441.2 | 2.752× [2.506, 3.062] | — | 4.08 | — | — |
| `r3_hier_w8_int4_d0_b8` | 8 | 421.5 | 2.629× [2.430, 2.869] | **0.955×** [0.927, 0.986] | 10.10 | 3.84 | 3.38 |
| `direct_w8_int8_d05_b8` | 8 | 462.3 | 2.883× [2.613, 3.184] | — | 4.29 | — | — |
| `r4_hier_w8_int4_d05_b8` | 8 | 481.6 | 3.004× [2.774, 3.286] | **1.042×** [1.013, 1.078] | 14.43 | 3.86 | 3.28 |
| `direct_w8_int8_d1_b8` | 8 | 493.8 | 3.080× [2.841, 3.375] | — | 4.47 | — | — |
| `r4_hier_w8_int4_d1_b8` | 8 | 514.1 | 3.207× [2.945, 3.527] | **1.041×** [1.010, 1.071] | 15.27 | 3.96 | 3.35 |
| `replica_dflash_w8_int4_b8` | 8 | 897.6 | 5.599× [5.143, 6.174] | — | 4.10 | — | — |
| `hier_full_d0_b1` | 1 | 184.9 | 3.979× [3.664, 4.372] | — | 16.09 | 3.74 | — |
| `hier_full_d05_b1` | 1 | 207.0 | 4.456× [3.973, 5.055] | — | 39.63 | 3.64 | — |
| `hier_full_d1_b1` | 1 | 261.4 | 5.625× [5.243, 6.097] | — | 46.79 | 3.93 | — |

#### Untouched OOD Batch Panel (`192` prompts: 64 SVAMP, 64 BigCodeBench, 32 Chat, 32 Translation)

| Arm | B | tok/s | vs BF16@B (95% CI) | vs Matched Direct@B (95% CI) | $\tau_{\text{outer}}$ / $\tau_{\text{direct}}$ | $\tau_{\text{inner}}$ | Active Lanes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bf16_b1` | 1 | 46.3 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b1` | 1 | 132.8 | 2.865× [2.644, 3.124] | — | 3.80 | — | — |
| `r3_hier_w8_int4_d0_b1` | 1 | 145.7 | 3.144× [2.897, 3.445] | **1.097×** [1.076, 1.121] | 9.54 | 3.66 | 1.00 |
| `direct_w8_int8_d05_b1` | 1 | 142.1 | 3.067× [2.836, 3.356] | — | 4.08 | — | — |
| `r4_hier_w8_int4_d05_b1` | 1 | 173.1 | 3.735× [3.454, 4.089] | **1.218×** [1.188, 1.251] | 13.65 | 3.64 | 1.00 |
| `direct_w8_int8_d1_b1` | 1 | 145.0 | 3.128× [2.898, 3.414] | — | 4.21 | — | — |
| `r4_hier_w8_int4_d1_b1` | 1 | 174.6 | 3.766× [3.496, 4.101] | **1.204×** [1.175, 1.233] | 14.03 | 3.63 | 1.00 |
| `replica_dflash_w8_int4_b1` | 1 | 332.2 | 7.167× [6.598, 7.886] | — | 3.90 | — | — |
| `bf16_b2` | 2 | 69.9 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b2` | 2 | 205.3 | 2.938× [2.664, 3.295] | — | 3.85 | — | — |
| `r3_hier_w8_int4_d0_b2` | 2 | 213.9 | 3.061× [2.750, 3.454] | **1.042×** [1.012, 1.071] | 9.41 | 3.60 | 1.55 |
| `direct_w8_int8_d05_b2` | 2 | 214.9 | 3.075× [2.737, 3.527] | — | 4.07 | — | — |
| `r4_hier_w8_int4_d05_b2` | 2 | 258.7 | 3.701× [3.322, 4.186] | **1.204×** [1.160, 1.244] | 13.54 | 3.60 | 1.60 |
| `direct_w8_int8_d1_b2` | 2 | 221.3 | 3.167× [2.840, 3.566] | — | 4.21 | — | — |
| `r4_hier_w8_int4_d1_b2` | 2 | 270.4 | 3.869× [3.445, 4.383] | **1.222×** [1.156, 1.287] | 14.39 | 3.70 | 1.57 |
| `replica_dflash_w8_int4_b2` | 2 | 487.3 | 6.973× [6.247, 7.868] | — | 3.89 | — | — |
| `bf16_b4` | 4 | 108.5 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b4` | 4 | 316.0 | 2.913× [2.512, 3.413] | — | 3.87 | — | — |
| `r3_hier_w8_int4_d0_b4` | 4 | 325.5 | 3.001× [2.590, 3.541] | **1.030×** [0.983, 1.098] | 9.57 | 3.66 | 2.50 |
| `direct_w8_int8_d05_b4` | 4 | 330.5 | 3.047× [2.569, 3.735] | — | 4.04 | — | — |
| `r4_hier_w8_int4_d05_b4` | 4 | 386.8 | 3.566× [3.058, 4.260] | **1.171×** [1.095, 1.245] | 13.56 | 3.62 | 2.61 |
| `direct_w8_int8_d1_b4` | 4 | 339.7 | 3.132× [2.666, 3.761] | — | 4.17 | — | — |
| `r4_hier_w8_int4_d1_b4` | 4 | 396.5 | 3.655× [3.119, 4.390] | **1.167×** [1.095, 1.237] | 14.21 | 3.68 | 2.52 |
| `replica_dflash_w8_int4_b4` | 4 | 701.0 | 6.462× [5.460, 7.817] | — | 3.80 | — | — |
| `bf16_b8` | 8 | 184.5 | 1.000× | — | — | — | — |
| `direct_w8_int8_d0_b8` | 8 | 490.9 | 2.661× [2.294, 3.089] | — | 3.75 | — | — |
| `r3_hier_w8_int4_d0_b8` | 8 | 428.2 | 2.321× [2.002, 2.762] | **0.872×** [0.842, 0.906] | 9.40 | 3.59 | 3.91 |
| `direct_w8_int8_d05_b8` | 8 | 492.6 | 2.670× [2.316, 3.218] | — | 4.08 | — | — |
| `r4_hier_w8_int4_d05_b8` | 8 | 497.5 | 2.696× [2.273, 3.221] | **1.010×** [0.953, 1.078] | 13.40 | 3.57 | 4.14 |
| `direct_w8_int8_d1_b8` | 8 | 536.1 | 2.905× [2.459, 3.438] | — | 4.25 | — | — |
| `r4_hier_w8_int4_d1_b8` | 8 | 542.1 | 2.938× [2.471, 3.478] | **1.011×** [0.982, 1.038] | 14.23 | 3.69 | 4.08 |
| `replica_dflash_w8_int4_b8` | 8 | 936.2 | 5.074× [4.239, 6.103] | — | 3.82 | — | — |
| `hier_full_d0_b1` | 1 | 173.2 | 3.736× [3.372, 4.166] | — | 15.79 | 3.63 | — |
| `hier_full_d05_b1` | 1 | 189.7 | 4.092× [3.618, 4.741] | — | 36.84 | 3.45 | — |
| `hier_full_d1_b1` | 1 | 244.5 | 5.277× [4.767, 5.894] | — | 43.84 | 3.75 | — |

### 3.5 Exp #1 Ablation — Zero-Logit-Loss BF16 Ties & Cumulative-Risk Early Verify

Measured on `evaluation.jsonl` (255 held-out GSM8K + HumanEval prompts after dropping the cold-start prompt) on L40S using the original 32-prompt `qwen3_8b` replica and unquantized BF16 DFlash (`K=48`, one job per rule) to isolate the algorithmic effect of tie-keeping and risk-capped stopping (`LOG 74`):

| Run | Acceptance & Stopping Rule | Direct (tok/s) | Hier (tok/s) | Hier vs Direct (95% CI) | GSM8K × | HumanEval × | Wasted Drafts / Cycle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `evalL_exp1_d0` | Exact ($\delta = 0$), fixed $K=48$ | 190.5 | 211.3 | **1.109×** [1.070, 1.148] | 1.128× | 1.044× | 11.4 |
| `evalL_exp1_ties` | Ties kept ($\delta = 10^{-4}$), fixed $K=48$ | 191.8 | 227.2 | **1.184×** [1.146, 1.224] | 1.227× | 1.051× | — |
| `evalL_exp1_ties_risk` | Ties ($\delta = 10^{-4}$) + Risk Cap (`margin=0.5, cap=0.5, min=8`) | 191.6 | 238.3 | **1.243×** [1.215, 1.272] | 1.284× | 1.115× | **2.8** (`4.1×` lower) |

- Every token emitted at $\delta = 10^{-4}$ achieves BF16's exact maximum logit (zero logit loss; only BF16 argmax ties are resolved in favor of the replica).
- `evalL_exp1_ties_risk` produced **`256/256` bit-identical token sequences** to `evalL_exp1_ties` while cutting discarded draft tokens per check from `11.4` to `2.8`.

### 3.6 Multi-GPU Hardware & Model Regime Summary (GDDR vs. HBM)

Cross-validated across Modal and cluster runs (`LOG 17, 50, 55, 73` and [`experiments/engaging/handoff.md`](../experiments/engaging/handoff.md)):

| GPU | Memory Type | Model | 4-bit Replica vs BF16 | Exact Hier vs DFlash | Lossy ($\delta=1.0$) vs DFlash | Regime Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **NVIDIA L40S (48 GB)** | GDDR6 (864 GB/s) | `Qwen3-8B` | **2.57×** | **1.32×–1.33×** (full stack) · `1.14×–1.16×` (plain) | **1.68×** (full stack) · `1.34×–1.41×` (plain) | **Primary target regime (memory-bound BF16)** |
| **RTX A6000 (48 GB)** | GDDR6 (768 GB/s) | `Qwen3-8B` | ~2.5× | **1.21×–1.30×** (`W8`/`INT4`) · `1.13×` (plain) | **1.44×** (`W8`) · `1.33×` (plain) | **Strong win (full 12-arm rerun in Item #6)** |
| **NVIDIA L4 (24 GB)** | GDDR6 (300 GB/s) | `Qwen3-4B` | **2.56×** | **1.21×** (batch-inv FlashInfer) | **1.45×** | **Wins when 4B fills a smaller GDDR card** |
| **NVIDIA A10G (24 GB)** | GDDR6 (600 GB/s) | `Qwen3-4B` | 2.43× | `0.94×` (32-seq replica, plain) | — | Needs `q276` replica + `W8`/`INT4` stack |
| **A100 SXM/PCIe (80 GB)** | HBM2e (2.0 TB/s) | `Qwen3-8B` | 1.98× | `0.87×–0.94×` | `1.03×–1.07×` | HBM bandwidth narrows replica advantage |
| **H100 / H200** | HBM3/3e (3.35–4.8 TB/s) | `Qwen3-8B` / `32B` | 1.30×–1.76× | `0.63×–0.83×` | `0.78×` (H200 8B) | Compute/overhead bound; direct DFlash wins |
| **NVIDIA B200 (180 GB)** | HBM3e (8.0 TB/s) | `Qwen3-8B` / `32B` | 1.00× (8B) | `0.52×–0.53×` (8B) · `0.78×` (32B) | `0.64×` (8B) · **1.02×** (32B parity) | 4-bit weight-only down-proj kernel bound (`LOG 42`) |

---

## 4. System Architecture & One-Server Engine (`sglang_plugin/`)

Three models execute inside **one SGLang server process** (`sglang_plugin/tinyml_sglang/`), eliminating inter-process HTTP serialization (`+33%` throughput over the legacy two-server loop in `sglang_engine/`):

1. **Block Drafter (`DFlash`, `INT4` W4A16 in hierarchy / `INT8` W8A16 in tuned direct):** Proposes a 16-token block in one forward pass conditioned on target hidden features.
2. **Middle Verifier / Replica (`NVFP4A16` + `W8` `lm_head`):** Checks the 16-token block in one pass (`~3.8–4.1` tokens accepted/round on mixed suites, `~5.5–5.8` on math), commits the matching greedy prefix plus one bonus token, and repeats until the outer buffer holds $K$ tokens, hits EOS/budget, or crosses the cumulative uncertainty cap.
3. **Outer Target Verifier (`BF16`):** Scores all $K$ buffered tokens in one wide forward pass (`verify`), commits the accepted prefix plus its own correction token at the first rejection (protecting all stop/EOS tokens from lossy forgiveness), rolls back KV caches past the rejection point, and resumes drafting.

### Key Engine Capabilities & Ablation Summary

| Component / Direction | Measured Outcome | Reference |
| --- | --- | --- |
| **One-server plugin vs. two-server HTTP** | `+33%` on B200; turned held-out L40S from `0.90×` (loss) into `1.09×–1.33×` (win) with zero overhead on stock DFlash | `LOG 14, 15, 30, 52` |
| **Draft-side quantization (`W8` replica `lm_head` + `INT4` DFlash)** | Lifts exact L40S speedup from `1.15×` to **`1.32×–1.33×`** vs. Tuned `W8`/`INT8` Direct (`1.42×` vs. Stock BF16 DFlash) | `LOG 73, 75` |
| **Shared BF16 prompt prefill (`TINYML_HIER_SHARED_PREFILL=1`)** | Cuts TTFT by **`42%–44%`** (`31.6 ms` vs. `56.3 ms` Direct) and adds `+9%–12%` end-to-end throughput on short/medium outputs | `LOG 75` |
| **Zero-logit-loss BF16 ties (`TINYML_HIER_DELTA=0.0001`)** | Forgives exact BF16 top-logit ties (`21%–24%` of rejections); `+6.8%` standalone (`1.109× → 1.184×`), `+1%–2.8%` on top of `early_risk` | `LOG 71, 74, 75` |
| **Cumulative-risk early verify (`MARGIN=0.5, RISK_CAP=0.5, MIN=8`)** | Cuts wasted draft tokens **`4.1×`** (`11.4 → 2.8` tok/cycle), lifting `evalL_exp1` to **`1.243×`** with `256/256` bit-identical outputs. *(Used only at $\delta \le 10^{-4}$; disabled at $\delta \ge 0.5$ where `80%–91%` of full buffers already survive.)* | `LOG 66, 73, 74` |
| **Stop-protected lossy verify ($\delta \in \{0.5, 1.0\}$)** | `1.424×–1.682×` over matched lossy Direct (`5.97×` BF16) while staying closer to BF16 greedy logits (`80.6%` vs. `64.4%` within `≤0.25 nat`) | `LOG 76` |
| **Fixed-round batched verify (`r3` exact / `r4` lossy, `BSZ = 1..8`)** | Exact `r3` wins through `BSZ = 4` (`1.03×–1.10×`); lossy `r4` wins across all `BSZ = 1..8` (`514–542 tok/s`), with invariant $\tau_{\text{inner}}, \tau_{\text{outer}}$ | `LOG 77` |
| **On-policy GPTQ (`q276`, 276 prompts) vs. RTN / 32-seq / 1k** | Mandatory over RTN (`0.97×`); `q276` eliminates calibration overfitting (`<0.1%` gap to held-out/OOD); `q1k` gives diminishing returns (`+0.02×`) | `LOG 47, 51, 64, 75` |
| **Directions ruled out (do not repeat)** | Post-rejection tail reuse (`12%–24%` match, Study 8), paid 2-way branching (`1.06×–1.20×` $\le$ risk cap, Study 13), BF16 prefill CUDA graph (`LOG 33`), mixed W4A4/W4A16 layer splits (`LOG 18, 48`), GPTQ dampening `0.05` (`LOG 61`) | `LOG 18, 33, 59, 61, 68` |

### One-Server Environment Reference

| Variable | Meaning |
| --- | --- |
| `TINYML_HIER_MODE` | `hier` (3-tier hierarchy), `draft-w8` (tuned direct W8 draft projection; automatically enables relaxed verify when `DELTA > 0`), `relaxed` (relaxed BF16 direct), `passthrough`, `off` |
| `TINYML_HIER_TARGET` / `TINYML_HIER_TARGET_REVISION` | HuggingFace repo (or local path) and pinned git commit revision of the `BF16` target verifier |
| `TINYML_HIER_BUFFER` | Outer verification buffer capacity $K$ (`48` for exact/ties/`r3`, `64` for lossy/`r4`) |
| `TINYML_HIER_DELTA` | Logit acceptance slack $\delta$ (`0` exact, `0.0001` ties, `0.5` / `1.0` lossy) |
| `TINYML_HIER_SHARED_PREFILL` | `1` reuses BF16 prompt KV/hidden states (`B = 1`); `0` runs separate prefills |
| `TINYML_HIER_CHECK_PREFILL_KV` | `1` asserts shared-prefill KV copy accuracy (enabled in smoke gates, `0` in timed runs) |
| `TINYML_HIER_MARGIN` / `TINYML_HIER_RISK_CAP` / `TINYML_HIER_RISK_MIN_TOKENS` | Cumulative-risk early verify parameters (`0.5` / `0.5` / `8` for `hier_d0` and `hier_ties`) |
| `TINYML_BATCHED_HIER_ROUNDS` | Fixed inner rounds per batched outer verify (`3` for exact `BSZ=1..8`, `4` for lossy `BSZ=1..8`) |
| `TINYML_HIER_PIPELINE` | `1` (default) overlaps round summary D2H copy with next round preparation |
| `TINYML_HIER_TRACE` | Writes one JSONL record per outer BF16 check (`trace.jsonl` / `cycles.jsonl`) for token-exact replay validation (`summarize_hier_trace`) |

---

## 5. Mechanistic & Trace Studies (Studies 1–15)

The 15 studies below (`tools/analyze.py`) were recorded on baseline `q276` traces (`Qwen3-8B` on L40S and `Qwen3-32B` on B200, before `W8`/`INT4`/shared-prefill) to diagnose buffer survival, rejection bursts, BF16 tie rates, replica confidence margins, and branching costs:
- **Hardware ceiling (Study 1):** GDDR memory-bound cards have a `1.4×–1.6×` unquantized-drafter ceiling (raised further by `INT4` drafting + shared prefill), whereas HBM cards sit near `1.0×–1.18×`.
- **Buffer survival & BF16 logit quantization (Studies 2–6, 11):** Even at `98.6%` per-token replica agreement, a single rejection discards the tail (`64.4%` of full 52-token buffers kept at $\delta=0$, rising to `70.6%` with ties kept, `87.5%` at $\delta=0.5$, `92.1%` at $\delta=1.0$). Crucially, **`20.7%–24.2%` of exact rejections are exact BF16 logit ties** (`gap = 0`), and `57.8%` of rejections occur on the `2.6%` of tokens where the replica's own top-two gap is `< 0.5`.
- **Why early stopping beats tree branching (Studies 8, 12–15):** Post-correction buffer tails diverge `76%–88%` of the time (Study 8), and a paid two-way fork per buffer (`1.06×–1.20×`, Study 13) is matched or beaten at zero memory/compute overhead by confidence-triggered early verification + tie-keeping (`1.25×` modelled in Study 12 $\rightarrow$ **`1.243×` measured on GPU** in `evalL_exp1_ties_risk`).

Rebuild the study block below with `python tools/analyze.py` when trace inputs change.

<!-- analysis:start (generated by tools/analyze.py; edit the script, not this block) -->

### Study 1. Time per token, and the most the hierarchy could gain

Exact check, two-server engine, calibration prompts, so every row is measured the same way. DFlash pays one BF16-checked round per few tokens. The hierarchy pays a cheaper replica-checked round, plus one BF16 pass per buffer. *Ceiling* is DFlash's time per token divided by the hierarchy's if BF16 never rejected a token; *measured* includes rejections. Where the ceiling is near 1 no engine work or better replica can make the exact hierarchy win.

| Setup | BF16 step | Round checked by BF16 | tokens kept | Round checked by replica | tokens kept | BF16 buffer check | tokens sent | Ceiling | Measured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L4 · Qwen3-4B | 33.3 ms | 48.8 ms | 5.5 | 27.4 ms | 5.4 | 62.8 ms | 49.2 | 1.4x | 0.97x |
| A10G · Qwen3-4B | 19.1 ms | 28.5 ms | 5.5 | 15.6 ms | 5.3 | 38.5 ms | 50.5 | 1.4x | 0.93x |
| L40S · Qwen3-8B | 19.1 ms | 27.9 ms | 5.9 | 14.8 ms | 5.6 | 34.8 ms | 52.1 | 1.43x | 1.09x |
| A100 · Qwen3-8B | 11.3 ms | 16.6 ms | 5.9 | 12.8 ms | 5.6 | 26.3 ms | 52.2 | 1.01x | 0.73x |
| H100 · Qwen3-8B | 6.5 ms | 9.1 ms | 5.9 | 6.8 ms | 5.7 | 15.1 ms | 52.1 | 1.04x | 0.77x |
| H200 · Qwen3-32B | 17.7 ms | 21.7 ms | 5.0 | 15.2 ms | 4.9 | 39.0 ms | 69.5 | 1.18x | 0.81x |
| B200 · Qwen3-32B | 10.7 ms | 13.8 ms | 5.1 | 10.3 ms | 5.1 | 27.0 ms | 73.1 | 1.13x | 0.78x |

Runs: `a100_8b`, `a10_4b_direct`, `a10_4b_hier`, `direct_32b_cal`, `h100_8b`, `h200_direct`, `h200_hier`, `hc4_a16_32b`, `l40s_8b`, `l4_4b_direct`, `l4_4b_hier2`.

### Study 2. How much of a buffer BF16 keeps

Two-server engine. *Sent* is the replica-approved tokens in one BF16 check; *kept* is the prefix BF16 accepts. One rejection discards everything after it, so a per-token agreement near 99% still loses a large share of each buffer.

| Setup | Check | Prompts | Buffer | Sent per check | Kept per check | Kept | Checks with a rejection | Tokens per rejection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B | Exact | 31 calibration | 64 | 52.1 | 38.8 | 74.5% | 34.3% | 113 |
| L40S · Qwen3-8B | Exact | 245 held-out | 64 | 55.0 | 33.4 | 60.7% | 53.1% | 63 |
| L40S · Qwen3-8B, natural language | Exact | 199 unseen | 64 | 17.6 | 9.6 | 54.2% | 67.8% | 14 |
| L40S · Qwen3-8B, natural language | Relaxed, delta 1.0 | 199 unseen | 64 | 33.6 | 24.5 | 73.0% | 40.7% | 60 |
| B200 · Qwen3-32B, weight-only replica | Exact | 255 held-out | 96 | 73.6 | 37.1 | 50.4% | 61.7% | 60 |
| B200 · Qwen3-32B, 4-bit-activation replica | Exact | 255 held-out | 64 | 54.0 | 25.2 | 46.7% | 67.0% | 38 |

Runs: `eval32_a16`, `eval32_hier`, `evalL_main2`, `l40s_8b`, `r40L_adapt`.

### Study 3. The same buffers under other acceptance thresholds

One-server engine, full buffers only. Each BF16 check records, for every buffer position, how far BF16's best logit is above its logit for the replica's token. The prefix kept under a threshold is everything before the first gap above it, so one run answers all thresholds for the buffers it sent. Rows marked *measured* are the threshold the run actually used; the others are replays. *0, ties kept* is the exact check that also keeps a token whose logit equals BF16's best (a gap of 0, which the exact engine rejects when BF16's argmax returned the other token of the tie).

| Run | Threshold (delta) | Buffer | Full buffers | Tokens kept | Kept | Buffers kept whole | Measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 0 (exact) | 51.9 | 928 | 33.4 | 64.4% | 44.3% | yes |
| L40S · Qwen3-8B, math and code, exact | 0, ties kept | 51.9 | 928 | 36.6 | 70.6% | 52.7% | replay |
| L40S · Qwen3-8B, math and code, exact | 0.25 | 51.9 | 928 | 42.0 | 80.9% | 69.4% | replay |
| L40S · Qwen3-8B, math and code, exact | 0.5 | 51.9 | 928 | 45.4 | 87.5% | 80.2% | replay |
| L40S · Qwen3-8B, math and code, exact | 1.0 | 51.9 | 928 | 47.8 | 92.1% | 87.5% | replay |
| L40S · Qwen3-8B, math and code, exact | 2.0 | 51.9 | 928 | 49.3 | 95.0% | 92.1% | replay |
| L40S · Qwen3-8B, math and code, relaxed delta 1.0 | 1.0 | 52.7 | 670 | 48.6 | 92.2% | 87.5% | yes |
| L40S · Qwen3-8B, math and code, relaxed delta 1.0 | 2.0 | 52.7 | 670 | 49.7 | 94.3% | 91.0% | replay |
| B200 · Qwen3-32B, math and code, exact | 0 (exact) | 51.5 | 938 | 31.5 | 61.1% | 40.1% | yes |
| B200 · Qwen3-32B, math and code, exact | 0, ties kept | 51.5 | 938 | 35.1 | 68.1% | 50.2% | replay |
| B200 · Qwen3-32B, math and code, exact | 0.25 | 51.5 | 938 | 43.2 | 83.8% | 73.6% | replay |
| B200 · Qwen3-32B, math and code, exact | 0.5 | 51.5 | 938 | 46.5 | 90.2% | 84.4% | replay |
| B200 · Qwen3-32B, math and code, exact | 1.0 | 51.5 | 938 | 48.7 | 94.5% | 90.7% | replay |
| B200 · Qwen3-32B, math and code, exact | 2.0 | 51.5 | 938 | 50.1 | 97.2% | 95.5% | replay |

Runs: `trace32b`, `traceL2_q276`, `traceL_q276_d1`.

### Study 4. Where in the buffer the first rejection falls

Exact check, full buffers. *Share* is of all first rejections; *per token* is the chance that a token in that range is the first one rejected, among buffers that reached it. A flat per-token rate means the replica does not drift as the buffer grows: a longer buffer is riskier only because it is longer.

| Run | Buffer positions | First rejections | Share | Per token |
| --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 1 to 8 | 172 | 33.3% | 2.56% |
| L40S · Qwen3-8B, math and code, exact | 9 to 16 | 102 | 19.7% | 1.8% |
| L40S · Qwen3-8B, math and code, exact | 17 to 32 | 144 | 27.9% | 1.55% |
| L40S · Qwen3-8B, math and code, exact | 33 to 48 | 85 | 16.4% | 1.14% |
| L40S · Qwen3-8B, math and code, exact | 49 to 64 | 14 | 2.7% | 0.58% |
| B200 · Qwen3-32B, math and code, exact | 1 to 8 | 203 | 36.1% | 3.06% |
| B200 · Qwen3-32B, math and code, exact | 9 to 16 | 112 | 19.9% | 2.05% |
| B200 · Qwen3-32B, math and code, exact | 17 to 32 | 138 | 24.6% | 1.57% |
| B200 · Qwen3-32B, math and code, exact | 33 to 48 | 85 | 15.1% | 1.2% |
| B200 · Qwen3-32B, math and code, exact | 49 to 64 | 24 | 4.3% | 1.12% |

Runs: `trace32b`, `traceL2_q276`.

### Study 5. Which tokens BF16 rejects, and whether it takes the replica's second choice

Exact check. Tokens are grouped by the replica's own top-two logit gap (how sure it was). *Second choice* is the share of rejections where BF16's token was the one the replica ranked second: those are the rejections a two-way branch at that token would survive. *Discarded* is the replica-approved tokens thrown away after each rejection.

| Run | Replica top-two gap | Share of tokens | Rejected by BF16 | Share of rejections | BF16 took the second choice | Discarded per rejection |
| --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | under 0.25 | 1.0% | 36.6% | 26.3% | 93.4% | 32.7 |
| L40S · Qwen3-8B, math and code, exact | 0.25 to 0.5 | 1.6% | 27.1% | 31.5% | 93.3% | 30.6 |
| L40S · Qwen3-8B, math and code, exact | 0.5 to 1 | 3.1% | 9.9% | 22.3% | 90.5% | 30.4 |
| L40S · Qwen3-8B, math and code, exact | 1 to 2 | 5.7% | 2.7% | 11.1% | 86.2% | 36.8 |
| L40S · Qwen3-8B, math and code, exact | 2 to 4 | 8.5% | 1.0% | 6.3% | 90.9% | 31.8 |
| L40S · Qwen3-8B, math and code, exact | 4 or more | 80.2% | 0.0% | 2.5% | 76.9% | 32.2 |
| B200 · Qwen3-32B, math and code, exact | under 0.25 | 1.3% | 34.9% | 29.9% | 95.2% | 32.4 |
| B200 · Qwen3-32B, math and code, exact | 0.25 to 0.5 | 2.2% | 24.5% | 34.5% | 92.3% | 32.0 |
| B200 · Qwen3-32B, math and code, exact | 0.5 to 1 | 4.1% | 8.4% | 22.6% | 92.1% | 33.8 |
| B200 · Qwen3-32B, math and code, exact | 1 to 2 | 6.9% | 2.0% | 8.9% | 84.0% | 31.7 |
| B200 · Qwen3-32B, math and code, exact | 2 to 4 | 9.7% | 0.4% | 2.8% | 93.8% | 33.1 |
| B200 · Qwen3-32B, math and code, exact | 4 or more | 75.8% | 0.0% | 1.2% | 57.1% | 28.7 |

Runs: `trace32b`, `traceL2_q276`.

### Study 6. How far off the replica's token was when BF16 rejected it

Exact check. The gap is BF16's best logit minus its logit for the replica's token. BF16 logits move in steps of 0.125 to 0.25 at these magnitudes. In the first row the gap is 0: the replica's token has exactly BF16's best logit and BF16's argmax returned another token with the same one. The second row is a difference of one or two steps. This is what a relaxed threshold forgives.

| Run | BF16 gap at the rejection | Share of rejections |
| --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 0: the two tokens tie | 20.7% |
| L40S · Qwen3-8B, math and code, exact | up to 0.25 | 33.2% |
| L40S · Qwen3-8B, math and code, exact | 0.25 to 0.5 | 17.7% |
| L40S · Qwen3-8B, math and code, exact | 0.5 to 1 | 12.7% |
| L40S · Qwen3-8B, math and code, exact | 1 to 2 | 6.7% |
| L40S · Qwen3-8B, math and code, exact | 2 to 4 | 6.1% |
| L40S · Qwen3-8B, math and code, exact | 4 or more | 2.9% |
| B200 · Qwen3-32B, math and code, exact | 0: the two tokens tie | 24.2% |
| B200 · Qwen3-32B, math and code, exact | up to 0.25 | 40.9% |
| B200 · Qwen3-32B, math and code, exact | 0.25 to 0.5 | 13.9% |
| B200 · Qwen3-32B, math and code, exact | 0.5 to 1 | 8.5% |
| B200 · Qwen3-32B, math and code, exact | 1 to 2 | 6.4% |
| B200 · Qwen3-32B, math and code, exact | 2 to 4 | 3.9% |
| B200 · Qwen3-32B, math and code, exact | 4 or more | 2.1% |

Runs: `trace32b`, `traceL2_q276`.

### Study 7. What one BF16 check is made of

One-server engine, all checks including the short last one of each request. A round drafts 16 tokens; the replica keeps a prefix and adds one of its own.

| Run | Replica rounds per check | Tokens per round | Rounds that kept no draft | Rounds that kept all 16 | Sent per check | Committed per check |
| --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 8.1 | 5.8 | 14.3% | 7.1% | 46.3 | 32.2 |
| L40S · Qwen3-8B, math and code, relaxed delta 1.0 | 7.6 | 5.9 | 13.5% | 7.7% | 45.1 | 42.2 |
| B200 · Qwen3-32B, math and code, exact | 9.4 | 4.9 | 17.8% | 2.8% | 45.9 | 30.7 |

Runs: `trace32b`, `traceL2_q276`, `traceL_q276_d1`.

### Study 8. After BF16 corrects a token, the rest of the old buffer is useless

For each prompt where BF16 alone and the replica alone first differ, the tokens after that point are compared position by position. If they often matched, a rejected buffer's tail could be re-checked instead of redrafted. They do not: once one token differs the continuation differs.

| Model and prompts | Prompts that diverge | Next token still equal | Next 5 equal | Mean tokens reusable |
| --- | --- | --- | --- | --- |
| Qwen3-8B, math and code | 17 | 23.5% | 17.6% | 4 |
| Qwen3-8B, natural language | 79 | 15.2% | 8.9% | 1.0 |
| Qwen3-32B, math and code | 23 | 13.0% | 13.0% | 1.7 |
| Qwen3-32B, natural language | 82 | 12.2% | 7.3% | 1.1 |

Runs: `mix8_a16`, `regime32_replica`, `regimeL_replica`, `replica_baselines_32b_cal`.

### Study 9. Per prompt: how often the hierarchy is the faster one

One-server engine, exact check, DFlash and the hierarchy in the same job on the same held-out prompts. *Ratio* is total tokens over total time; *faster on* counts prompts.

| Setup | Benchmark | Prompts | Mean answer tokens | Hierarchy vs DFlash | Faster on | Median prompt | Same output as DFlash |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, replica quantized on 32 sequences | GSM8K | 127 | 234 | 1.11x | 80.3% of prompts | 1.14x | 51.2% |
| L40S · Qwen3-8B, replica quantized on 32 sequences | HumanEval | 128 | 67 | 1.02x | 64.1% of prompts | 1.16x | 90.6% |
| L40S · Qwen3-8B, replica quantized on 276 prompts | GSM8K | 127 | 234 | 1.18x | 89.8% of prompts | 1.19x | 51.2% |
| L40S · Qwen3-8B, replica quantized on 276 prompts | HumanEval | 128 | 67 | 1.01x | 60.2% of prompts | 1.14x | 90.6% |

Runs: `evalL_pair`, `evalL_pair_q276`.

### Study 10. Speed against answer length

Same runs as Study 9, prompts grouped by the length of DFlash's answer.

| Setup | Answer tokens | Prompts | Hierarchy vs DFlash |
| --- | --- | --- | --- |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 0 to 63 | 86 | 1.07x |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 64 to 127 | 51 | 1.06x |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 128 to 255 | 70 | 1.12x |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 256 or more | 48 | 1.07x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 0 to 63 | 86 | 1.06x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 64 to 127 | 51 | 1.08x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 128 to 255 | 70 | 1.18x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 256 or more | 48 | 1.14x |

Runs: `evalL_pair`, `evalL_pair_q276`.

### Study 11. Buffers by prompt set

One-server engine, exact check, every BF16 check of the traced run. The last two columns split the rejections by how much BF16 preferred its own token: not at all (a tie, Study 6) and by at most 0.25. On GSM8K most rejections are of that kind; on HumanEval most are real disagreements, so code is where a more faithful replica has the most to give and where keeping ties gives the least.

| Run | Prompt set | Checks | Sent per check | Kept | Checks with a rejection | Tokens per rejection | Rejections that are ties | Rejections with a BF16 gap of 0.25 or less |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | GSM8K | 850 | 48.3 | 71.4% | 44.2% | 78 | 26.3% | 66.2% |
| L40S · Qwen3-8B, math and code, exact | HumanEval | 334 | 41.1 | 60.8% | 43.4% | 57 | 6.2% | 22.1% |
| B200 · Qwen3-32B, math and code, exact | GSM8K | 883 | 48.9 | 66.0% | 49.4% | 65 | 29.6% | 78.4% |
| B200 · Qwen3-32B, math and code, exact | HumanEval | 311 | 37.7 | 64.6% | 40.5% | 60 | 5.6% | 19.0% |

Runs: `trace32b`, `traceL2_q276`.

### Study 12. Other check schedules and branching, replayed on the same token streams

Exact check. A trace fixes what the replica drafts and where BF16 rejects, so any rule for *when* to check can be replayed on it (`simulate` in `tools/analyze.py`). Time is modelled as rounds times the measured time of a replica round plus checks times the measured time of a BF16 check (`COSTS`), and plus each request's two prompt passes, and compared with DFlash's measured time per token on the same prompts. The first row replays the schedule that was traced, a 64-token buffer; *buffer target 33* is the 48-token buffer of the headline L40S run and *buffer target 17* the 32-token buffer of the B200 run. Checked against measured speeds, the model is within 3%: L40S traced run 4.83 ms a token modelled and 4.81 measured, 48-token buffer 1.15x modelled and 1.14x measured; B200 traced run 3.87 ms and 3.95, 32-token buffer 0.75x and 0.78x. The branch rows assume the second branch costs nothing to draft: they are the most a two-way branch could give, not a forecast (Study 13 charges for it). *Ties kept* keeps a token whose logit equals BF16's best (`TINYML_HIER_DELTA=0.0001`).

| Run | Schedule | Sent per check | Committed per check | Discarded | Modelled time per token | Modelled vs DFlash |
| --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | As run: check at the buffer target | 47.5 | 32.2 | 32.1% | 4.83 ms | 1.1x |
| L40S · Qwen3-8B, math and code, exact | Buffer target 17 | 20.4 | 17.5 | 14.2% | 4.75 ms | 1.11x |
| L40S · Qwen3-8B, math and code, exact | Buffer target 33 | 33.8 | 25.9 | 23.5% | 4.61 ms | 1.15x |
| L40S · Qwen3-8B, math and code, exact | Buffer target 97 | 83.6 | 42.5 | 49.1% | 5.88 ms | 0.9x |
| L40S · Qwen3-8B, math and code, exact | Also check after a token with replica gap under 0.5 | 26.6 | 22.9 | 14.1% | 4.39 ms | 1.21x |
| L40S · Qwen3-8B, math and code, exact | The same, once the buffer holds 16 | 31.5 | 25.8 | 18.0% | 4.39 ms | 1.2x |
| L40S · Qwen3-8B, math and code, exact | The same with gap under 0.25, once the buffer holds 16 | 39.0 | 29.1 | 25.4% | 4.58 ms | 1.16x |
| L40S · Qwen3-8B, math and code, exact | Two-way branch at gap under 0.5, branch drafted for free | 46.5 | 38.1 | 18.1% | 4.06 ms | 1.3x |
| L40S · Qwen3-8B, math and code, exact | Two-way branch at gap under 1.0, branch drafted for free | 45.8 | 40.8 | 10.9% | 3.77 ms | 1.4x |
| L40S · Qwen3-8B, math and code, exact | Keep a token level with BF16's best (ties kept) | 47.1 | 34.5 | 26.9% | 4.51 ms | 1.17x |
| L40S · Qwen3-8B, math and code, exact | Ties kept, and check after a gap under 0.5 once the buffer holds 16 | 31.5 | 26.9 | 14.8% | 4.24 ms | 1.25x |
| L40S · Qwen3-8B, math and code, exact | No rejections at all (the ceiling) | 45.5 | 45.5 | 0.0% | 3.39 ms | 1.56x |
| B200 · Qwen3-32B, math and code, exact | As run: check at the buffer target | 47.0 | 30.7 | 34.7% | 3.87 ms | 0.69x |
| B200 · Qwen3-32B, math and code, exact | Buffer target 17 | 19.7 | 16.7 | 15.1% | 3.53 ms | 0.75x |
| B200 · Qwen3-32B, math and code, exact | Buffer target 33 | 33.3 | 24.7 | 25.8% | 3.6 ms | 0.74x |
| B200 · Qwen3-32B, math and code, exact | Buffer target 97 | 83.9 | 39.3 | 53.2% | 5.02 ms | 0.53x |
| B200 · Qwen3-32B, math and code, exact | Also check after a token with replica gap under 0.5 | 22.8 | 19.8 | 13.1% | 3.34 ms | 0.8x |
| B200 · Qwen3-32B, math and code, exact | The same, once the buffer holds 16 | 28.8 | 23.3 | 19.0% | 3.4 ms | 0.78x |
| B200 · Qwen3-32B, math and code, exact | The same with gap under 0.25, once the buffer holds 16 | 36.4 | 27.2 | 25.1% | 3.52 ms | 0.76x |
| B200 · Qwen3-32B, math and code, exact | Two-way branch at gap under 0.5, branch drafted for free | 45.6 | 37.7 | 17.4% | 3.11 ms | 0.86x |
| B200 · Qwen3-32B, math and code, exact | Two-way branch at gap under 1.0, branch drafted for free | 45.2 | 40.9 | 9.4% | 2.85 ms | 0.94x |
| B200 · Qwen3-32B, math and code, exact | Keep a token level with BF16's best (ties kept) | 46.4 | 33.3 | 28.4% | 3.55 ms | 0.75x |
| B200 · Qwen3-32B, math and code, exact | Ties kept, and check after a gap under 0.5 once the buffer holds 16 | 28.8 | 24.3 | 15.5% | 3.26 ms | 0.82x |
| B200 · Qwen3-32B, math and code, exact | No rejections at all (the ceiling) | 44.7 | 44.7 | 0.0% | 2.6 ms | 1.02x |

Runs: `trace32b`, `traceL2_q276`.

### Study 13. A two-way branch that has to be paid for

Exact check, same replay and cost model as Study 12, but for a branch an engine could run: one fork per buffer (`simulate_fork`). The first unsure token of a buffer starts a second sequence from the replica's second choice, drafted in the same rounds as the first; BF16 scores both, and the fork is *used* when BF16 rejects exactly that token and takes the second choice. Columns on the right are the modelled speed over DFlash when a round with two sequences costs 1.0, 1.2, 1.4 and 2.0 times a round with one (1.0 is free, 2.0 is drafting the branch in rounds of its own). Each extra position in the BF16 check is charged its measured cost. Compare with the same trace with no branch, and with the best check schedule of Study 12 that needs no branch. The cost of a two-sequence round is not measured: per-token costs put it near 1.2 to 1.4 on the L40S (see section 6).

| Run | Rule | Tokens drafted beside a second sequence | Forks used | Committed per check | No branch | Best schedule, no branch | Free | 1.2 | 1.4 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 0.5 | 40.4% | 25.9% | 35.5 | 1.1x | 1.21x | 1.19x | 1.12x | 1.06x | 0.91x |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 1.0 | 58.2% | 19.3% | 35.9 | 1.1x | 1.21x | 1.2x | 1.1x | 1.02x | 0.83x |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 0.5; check at a second unsure token once the buffer holds 16 | 30.8% | 25.9% | 32.5 | 1.1x | 1.21x | 1.25x | 1.2x | 1.15x | 1.02x |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 1.0; check at a second unsure token once the buffer holds 16 | 41.1% | 19.4% | 27.7 | 1.1x | 1.21x | 1.26x | 1.2x | 1.13x | 0.98x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 0.5 | 47.8% | 24.4% | 34.3 | 0.69x | 0.8x | 0.76x | 0.71x | 0.66x | 0.55x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 1.0 | 64.3% | 18.0% | 34.1 | 0.69x | 0.8x | 0.75x | 0.68x | 0.62x | 0.5x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 0.5; check at a second unsure token once the buffer holds 16 | 35.0% | 24.0% | 30.1 | 0.69x | 0.8x | 0.82x | 0.78x | 0.74x | 0.64x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 1.0; check at a second unsure token once the buffer holds 16 | 46.1% | 17.4% | 24.8 | 0.69x | 0.8x | 0.82x | 0.77x | 0.72x | 0.61x |

Runs: `trace32b`, `traceL2_q276`.

### Study 14. Rejections by who chose the token

Exact check. A replica round emits the drafter's tokens that the replica accepts, then one token of the replica's own at the place where the drafter had proposed something else (the token after a block the replica accepted whole, about 1% of tokens, is counted with the drafter's). *Rejected* is how often BF16 rejects a token of that kind; *share of rejections* adds up to 100% over the two *any* rows of a run. Read the first two gap rows of each kind against each other: when the replica is nearly tied, BF16 still sides with the replica's first choice about two times in three, whether or not the drafter did.

| Run | Token chosen by | Replica's top-two gap | Share of tokens | Rejected by BF16 | Share of rejections |
| --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | under 0.25 | 0.4% | 34.0% | 9.8% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | 0.25 to 0.5 | 0.7% | 25.1% | 12.1% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | 0.5 to 1 | 1.5% | 7.2% | 8.1% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | 1 or more | 82.2% | 0.2% | 9.4% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | any | 84.8% | 0.6% | 39.3% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | under 0.25 | 0.6% | 38.4% | 16.5% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | 0.25 to 0.5 | 0.9% | 28.5% | 19.4% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | 0.5 to 1 | 1.5% | 12.5% | 14.2% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | 1 or more | 12.1% | 1.2% | 10.6% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | any | 15.2% | 5.5% | 60.7% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | under 0.25 | 0.5% | 27.9% | 9.8% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | 0.25 to 0.5 | 0.9% | 22.7% | 13.2% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | 0.5 to 1 | 2.0% | 7.2% | 9.3% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | 1 or more | 77.9% | 0.1% | 3.9% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | any | 81.3% | 0.7% | 36.1% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | under 0.25 | 0.8% | 39.8% | 20.1% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | 0.25 to 0.5 | 1.3% | 25.8% | 21.4% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | 0.5 to 1 | 2.1% | 9.6% | 13.3% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | 1 or more | 14.5% | 1.0% | 9.1% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | any | 18.7% | 5.2% | 63.9% |

Runs: `trace32b`, `traceL2_q276`.

### Study 15. What a more faithful replica would give

Exact check, same replay and cost model as Study 12. Each row assumes a replica that never loses a token BF16 prefers by more than the stated number of logits: those rejections are taken out of the trace and everything else is left as measured. *Agreement* is the share of committed tokens BF16 did not have to correct. The last two columns are the modelled speed over DFlash with the schedule that ran and with the early check of Study 12 (after a token with a replica gap under 0.5, once the buffer holds 16). The rows from 0.5 down ask the replica to reproduce choices BF16 itself makes by a fraction of a logit, which 4-bit weights cannot be expected to do; read them as what a relaxed check of that size buys instead.

| Run | Replica never loses a token BF16 prefers | Rejections removed | Agreement | Tokens per rejection | As run | With the early check | With ties kept and the early check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | The replica as it is | 0.0% | 98.64% | 73 | 1.1x | 1.2x | 1.25x |
| L40S · Qwen3-8B, math and code, exact | by more than 2.0 | 9.0% | 98.76% | 81 | 1.13x | 1.23x | 1.28x |
| L40S · Qwen3-8B, math and code, exact | by more than 1.0 | 15.7% | 98.85% | 87 | 1.16x | 1.26x | 1.31x |
| L40S · Qwen3-8B, math and code, exact | by more than 0.5 | 28.4% | 99.02% | 102 | 1.22x | 1.29x | 1.34x |
| L40S · Qwen3-8B, math and code, exact | by more than 0.25 | 46.1% | 99.26% | 136 | 1.29x | 1.33x | 1.38x |
| L40S · Qwen3-8B, math and code, exact | at all (no rejections) | 100.0% | 100.0% | – | 1.56x | 1.44x | 1.44x |
| B200 · Qwen3-32B, math and code, exact | The replica as it is | 0.0% | 98.47% | 65 | 0.69x | 0.78x | 0.82x |
| B200 · Qwen3-32B, math and code, exact | by more than 2.0 | 6.0% | 98.56% | 69 | 0.71x | 0.8x | 0.84x |
| B200 · Qwen3-32B, math and code, exact | by more than 1.0 | 12.5% | 98.66% | 74 | 0.73x | 0.82x | 0.85x |
| B200 · Qwen3-32B, math and code, exact | by more than 0.5 | 21.0% | 98.79% | 82 | 0.75x | 0.84x | 0.87x |
| B200 · Qwen3-32B, math and code, exact | by more than 0.25 | 34.9% | 99.0% | 100 | 0.79x | 0.86x | 0.9x |
| B200 · Qwen3-32B, math and code, exact | at all (no rejections) | 100.0% | 100.0% | – | 1.02x | 0.95x | 0.95x |

Runs: `trace32b`, `traceL2_q276`.

<!-- analysis:end -->

---

## 6. Repository Map, Checkpoints & Locked Manifests

### Code & Data Layout

| Path | Purpose |
| --- | --- |
| `sglang_plugin/tinyml_sglang/` | **One-server SGLang plugin:** `worker.py` (`HierDFlashWorker`, shared BF16 prefill, cumulative-risk stopping, stop-protected relaxed verify), `batched.py` (`BSZ = 1..8` exact `r3` & relaxed `r4` fixed-round verify), `draft_w8.py` (`DraftProjectionWorker` W8 draft projection) |
| `sglang_engine/exp2_runner.py` | **Isolated MLSys orchestrator:** runs 12-arm `table1` (`B = 1`), `batch` (`BSZ = 1, 2, 4, 8` across $\delta$), and `smoke_gate` with per-arm child subprocess isolation, log activation proofs, trace replay verification, and teacher-forced BF16 divergence |
| `sglang_engine/` | Checkpoint preparation (`prepare.py`), teacher-forced BF16 tie/NLL scorer (`divergence.py`), GEMM benchmark (`gemm_bench.py`), and legacy two-server runtime |
| `tools/build_standard.py` | Deterministically builds & SHA-locks `standard_v1.jsonl` (`464` held-out prompts, `[0% in q276]`) and `quantcal_eval128.jsonl` (`128` in-`q276` calibration check prompts) |
| `tools/build_untouched.py` | Deterministically builds & SHA-locks `untouched_v1.jsonl` (`320` OOD prompts: SVAMP, stdlib BigCodeBench pre-gated in sandbox, unseen Spec-Bench Chat & Translation; 0% overlap with all prior splits) |
| `tools/plot_exp2_mlsys.py` | Consolidates runs, grades code tasks via `scripts/modal_b200.py::grade_humaneval`, computes stratified paired bootstrap 95% CIs, and renders paper figures (`fig_bsz_scaling`, `fig_multibench_baselines`, `fig_quality_pareto`) + CSV/Markdown tables |
| `experiments/studies/study.exp2.l40s.toml` | Locked L40S study config pinning `Qwen/Qwen3-8B`, `z-lab/Qwen3-8B-DFlash-b16`, `W8` replica, and `INT8`/`INT4` drafters |
| `experiments/tables/exp2_mlsys/` | Compact paper-ready CSV summaries (`table_standard_12arms.csv`, `table_ood_12arms.csv`, `table_q276_calcheck.csv`, `table_bsz_standard.csv`, `table_bsz_ood.csv`) |
| `experiments/LOG.md` & `tools/ledger.py` | Chronological 77-entry experiment log (`python tools/ledger.py > experiments/LOG.md`) |
| `scripts/modal_b200.py` | Modal GPU execution (`serve`, `quantize`) and network-isolated CPU sandbox grading (`grade_humaneval`) |
| `tests/` | CPU unit test suite (`uv run --locked python -m pytest -q`) |

### Shared Modal Volume Checkpoints (`tinyml-experiments`, env `main`)

Mounted at `/storage` inside Modal containers (resolved via `checkpoints/sglang/...` symlinks):

| Volume Path | Precision & Role | Used By |
| --- | --- | --- |
| `/checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8` | `NVFP4A16` GPTQ (`q276`) body + `INT8` (`W8`) `lm_head` | `hier_*`, `r3_hier_*`, `r4_hier_*`, `replica_dflash*` |
| `/checkpoints/sglang/qwen3_8b-replica-nvfp4-a16-q276-rebuilt` | `NVFP4A16` GPTQ (`q276`) body + standard `BF16` `lm_head` | `quantspec_g8` (`--speculative-algorithm STANDALONE`, $\gamma=8$) |
| `/checkpoints/sglang/qwen3_8b-drafter-int4` | `W4A16` (`INT4`) learned DFlash layers | All hierarchical & `replica_dflash` arms |
| `/checkpoints/sglang/qwen3_8b-drafter-int8` | `W8A16` (`INT8`) learned DFlash layers | Tuned Direct DFlash (`direct_d0`, `direct_ties`, `direct_d05`, `direct_d1`) |

### Locked Evaluation Manifests (`data/manifests/` on Volume / rebuilt locally)

| Manifest | Prompts | Domain Breakdown | Calibration Overlap | SHA-256 Prefix |
| --- | --- | --- | --- | --- |
| `standard_v1.jsonl` | 464 | 128 GSM8K, 128 HumanEval, 128 MBPP, 80 MT-Bench Chat | `0%` in `q276` | `e68e4977b32fbbe3...` |
| `untouched_v1.jsonl` | 320 | 128 SVAMP, 128 BigCodeBench (stdlib), 32 Chat, 32 Translation | `0%` in all prior splits | `99fc0dd0f8a72045...` |
| `quantcal_eval128.jsonl` | 128 | 108 GSM8K, 20 HumanEval | `100%` in `q276` | `62e926ac7bdda8d4...` |

---

## 7. Original paper workflow

The commands below assume an authenticated Modal workspace with a `main` environment.
Building the Untouched panel, grading code and running GPU jobs incur charges.

### 7.1 Environment & Unit Tests

```bash
uv sync --locked
uv run --locked python -m pytest -q
```

### 7.2 Build & Verify Locked Manifests

```bash
# Reconstructs prior splits, gates BigCodeBench canonical solutions in isolated CPU container,
# verifies 0% ID + normalized-text overlap, and writes SHA-256 lockfiles:
uv run --locked python -m tools.build_untouched
uv run --locked python -m tools.build_standard
```

### 7.3 Run the 12-Arm `B = 1` & `BSZ = 1..8` Suites (`exp2_runner.py`)

Prepare the [L40S checkpoints and Standard manifest](../README.md) in your own
`tinyml-experiments` volume first. For the OOD runs, also upload
`data/manifests/untouched_v1.jsonl` to `/data/manifests/untouched_v1.jsonl`.
Run the jobs sequentially and choose fresh output paths when repeating them.

Every arm runs in a clean child subprocess inside the **same** GPU container so `Engine.shutdown()` and `TINYML_HIER_*` variables never leak across arms while keeping all speedups strictly same-GPU:

```bash
# 1. Fast upfront smoke gate (verifies plugin activation proofs, shared prefill KV copy,
#    QuantSpec STANDALONE, relaxed stop-token protection, and 8-lane batched graph capture):
TINYML_GPU=L40S uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command \
  "-m sglang_engine.exp2_runner smoke_gate --study experiments/studies/study.exp2.l40s.toml --manifest data/manifests/standard_v1.jsonl --output runs/exp2_phase2_smoke"

# 2. Full 12-arm Table 1 suite (B = 1) + companion traces + BF16 teacher-forced divergence:
TINYML_GPU=L40S uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command \
  "-m sglang_engine.exp2_runner table1 --study experiments/studies/study.exp2.l40s.toml --manifest data/manifests/standard_v1.jsonl --output runs/exp2_std_table1"

TINYML_GPU=L40S uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command \
  "-m sglang_engine.exp2_runner table1 --study experiments/studies/study.exp2.l40s.toml --manifest data/manifests/untouched_v1.jsonl --output runs/exp2_table1"

# 3. Batch scaling sweep across BSZ = 1, 2, 4, 8 and delta in {0, 0.5, 1.0}:
TINYML_GPU=L40S uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command \
  "-m sglang_engine.exp2_runner batch --study experiments/studies/study.exp2.l40s.toml --manifest data/manifests/standard_v1.jsonl --batches 1,2,4,8 --deltas 0.0,0.5,1.0 --output runs/exp2_std_batch1248"

TINYML_GPU=L40S uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command \
  "-m sglang_engine.exp2_runner batch --study experiments/studies/study.exp2.l40s.toml --manifest data/manifests/untouched_v1.jsonl --batches 1,2,4,8 --deltas 0.0,0.5,1.0 --output runs/exp2_ood_batch1248"
```

### 7.4 Sandbox Code Grading & Paper Figures / Tables

```bash
# Sync run directories into .results/, grade HumanEval / MBPP / BigCodeBench in isolated CPU containers,
# and regenerate .results/exp2_mlsys/{fig_*.pdf,fig_*.png,table_*.csv,TABLES.md,mlsys_summary.json}:
uv run --locked python -m tools.plot_exp2_mlsys --grade-run .results/exp2_std_table1 --manifest data/manifests/standard_v1.jsonl
uv run --locked python -m tools.plot_exp2_mlsys --grade-run .results/exp2_table1 --manifest data/manifests/untouched_v1.jsonl
uv run --locked python -m tools.plot_exp2_mlsys
```

### 7.5 Checkpoint variants for model and precision studies (#1 & #8)

To bring up a new model pair for **Item #1** (`Qwen3-4B`, `Llama-3.1-8B-Instruct` [`block_size=10`], or `gemma-4-12B-it`) or new middle-model quantizations for **Item #8** (`INT4`, `INT8`, `FP8`):

1. **Generate BF16 calibration rollouts (`q276`) and build on-policy GPTQ replica:**
   ```bash
   # Rollouts -> token IDs -> weight-only replica:
   TINYML_GPU=B200 uv run --locked modal run --detach --env main scripts/modal_b200.py::serve --command \
     "-m sglang_engine.prepare --study <STUDY.toml> rollouts --model <MODEL_KEY> --records runs/<BF16_RUN>/records.jsonl --manifest data/manifests/quantcal.jsonl --output runs/onpolicy/<MODEL_KEY>_q276.jsonl"
   TINYML_GPU=B200 uv run --locked modal run --detach --env main scripts/modal_b200.py::quantize --command \
     "-m sglang_engine.prepare --study <STUDY.toml> replica --model <MODEL_KEY> --precision nvfp4 --nvfp4-activations bf16 --calibration runs/onpolicy/<MODEL_KEY>_q276.jsonl --samples 276 --tag q276"
   ```
2. **Quantize DFlash drafter (`int8` for Direct, `int4` for Hierarchy) and attach `W8` `lm_head`:**
   Use `sglang_engine.prepare drafter --precision {int8,int4}` and `tools.engaging.head_variant` to export the `lmhead-w8` replica checkpoint.
3. **Run `--smoke-only` / `smoke_gate` first** via `sglang_engine.exp2_runner` before launching full 464/320-prompt timed sweeps.

---

## 8. Measurement Rules & Operational Pitfalls

1. **Always pair against same-job / same-GPU baselines.** Individual L40S cards vary by up to `13%` in raw BF16 clock/memory throughput; `exp2_runner.py` runs all arms sequentially on the same physical allocation and `plot_exp2_mlsys.py` pairs each arm against that card's `bf16` and matched `direct` baseline.
2. **Warm up all `B` lanes and flush the radix cache.** Before timed batches, `exp2_runner.py` runs a disjoint `B`-request warm-up (`WARMUP_PROMPT`) and flushes the radix cache so neither CUDA graph compilation nor prefix-cache hits contaminate timed prompts. (For legacy `run.py` runs, `tools/summarize.py` drops the designated cold-start prompt.)
3. **Compare lossy against lossy at the same $\delta$, with stop tokens protected.** Never compare relaxed hierarchy ($\delta > 0$) against exact Direct DFlash, and ensure stop/EOS tokens are never forgiven by $\delta$.
4. **Separate `TINYML_HIER_TRACE` from timed runs.** Writing per-cycle JSON traces syncs device scalars every outer check; `exp2_runner.py` runs uninstrumented timed passes first and companion traced passes afterward, asserting bit-exact token match (`compare_trace_to_timed`).
5. **`quantspec_g8` requires the standard `BF16` `lm_head` replica (`q276-rebuilt`), not `lmhead-w8`.** SGLang's `STANDALONE` speculative worker expects standard vocabulary projection weights; `DraftProjectionWorker` (`draft-w8`) is only for the replica/drafter server roles.
6. **On-policy GPTQ calibration is mandatory for `NVFP4A16`.** Data-free RTN loses `~0.8` percentage points of BF16 agreement (`commit 8c48f90`); `276` calibration prompts (`q276`) eliminate calibration overfitting (`<0.1%` gap to held-out and OOD).
7. **Never execute model-generated code outside the isolated container.** Code completions (`HumanEval`, `MBPP`, `BigCodeBench`) are only executed via `scripts/modal_b200.py::grade_humaneval` in a CPU container with no GPU, Volume, secrets, or network access.
