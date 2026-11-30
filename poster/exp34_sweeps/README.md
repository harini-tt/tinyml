# Acceptance slack and buffer size sweeps (items 3, 4 and 9)

Owner: Videet
Status: draft
Claim: Relaxing the BF16 check is what makes the hierarchy pay off. At K = 64, ours goes from
0.88× DFlash under exact checking to 1.63× at δ = 1 (DFlash given the same δ). Under exact
checking a larger buffer hurts (1.18× at K = 32, 0.57× at K = 128) unless the risk cap is on,
which holds about 1.3× from K = 32 to 128. Our output length stays within 1% of BF16 at every δ.
Setup: Qwen3-8B, L40S, standard_v1 (464 prompts: GSM8K, HumanEval, MBPP, chat), batch size 1
Source: Modal runs exp3_delta_a, exp3_delta_b, exp3_delta_c (δ sweep), exp4_k_d0,
exp4_k_d0_risk, exp4_k_d1 (K sweep). `tools/plot_exp34_sweeps.py` builds `data/` from them
with 2,000-sample stratified paired bootstrap intervals, then calls `plot.py`.

| Figure | Shows |
|---|---|
| fig_delta_sweep | Acceptance, tokens per BF16 pass, and speedup over BF16 as δ goes from 0 to 3, ours vs DFlash |
| fig_length_sweep | Mean output length relative to BF16 as δ grows, ours vs DFlash, with 95% bands |
| fig_buffer_sweep | Tokens per BF16 pass, acceptance, and speedup over BF16 as K goes from 16 to 128, for exact, exact + risk cap, and δ = 1 |

## Data

- `data/table_delta_sweep.csv`: one row per arm of the three δ runs. `kind` is `bf16`,
  `direct` (DFlash) or `hier` (ours). The `ties` row (δ = 1e-4) is in the table but not
  plotted, because δ = 0.1 produced the same tokens.
- `data/table_buffer_sweep.csv`: one row per arm of the three K runs. `line` names the curve.
- Speedups are completion-time ratios on the same prompts in the same job: `vs_bf16` against
  plain BF16, `vs_direct` against DFlash at the same δ. `_lo` and `_hi` are the 95% interval.
