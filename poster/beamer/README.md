# TinyML research poster

The poster is one 36 × 48 inch portrait page. Upload the source ZIP to Overleaf and select `tinyml-poster.tex` with pdfLaTeX, or build locally with latexmk. The included vector PDFs are enough to compile either version. To redraw the plot PDFs, run plot_poster_figures.py with Matplotlib and NumPy installed.

## Figure sources

| Panel | Evidence |
|---|---|
| Four-model transfer | Per-benchmark results from poster/exp1_four_models/data/l40s_four_model_data.csv on ben/experiment-1 at 553a5a3. The chart uses the pooled rows with paired 95% intervals. |
| Task accuracy and BF16 disagreement | Standard and Untouched accuracy from the team's 12-arm tables on main at c054483. The points show percentage-point differences from the BF16 task score with an equally weighted mean across five tasks. The Standard first-disagreement values at one nat (0.301, 0.155) are the published HANDOFF.md means; the poster shows those point estimates. |
| Speed and acceptance by benchmark | Team export 2-multibench.pdf. The original marks and uncertainty are retained, with horizontal axis descriptions in the poster. |
| Baselines | Standard 12-arm table at c054483. Completion speedups show paired intervals and first-token latency is the measured mean. Dashed lines mark greedy BF16. |
| Slack and buffer size | Source CSVs in poster/exp34_sweeps/ on main at c054483. Speed ratios compare with direct DFlash at the same threshold; speed and output-length intervals come directly from the sweep tables. |
| Batch size | Standard batch table and matched-DFlash confidence intervals from HANDOFF.md at c054483. Throughput is observed tokens per second. The A6000 note uses Ani’s Untouched batch results at 843e8c5. |
| Hardware transfer | Standard and Untouched hardware rows from Ani’s final table, poster/a6000_replica/data/table_a6000_replica.csv on ani/experiments at 843e8c5. |
| Replica precision | Pooled rows from poster/middle_precision_standard/data/table_middle_precision_standard.csv at 23fcf9d. The CSV also contains the per-benchmark estimates. |
