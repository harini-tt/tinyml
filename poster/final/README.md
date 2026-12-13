# Final TinyML poster

The final poster uses the four-model table and prints at 36 × 48 inches in portrait orientation.

- [poster.pdf](poster.pdf) is the print-ready file.
- [poster.tex](poster.tex) is the editable Beamer source. Upload it and the figures folder to Overleaf, select **poster.tex** as the main document and use **pdfLaTeX**.
- The figures folder contains the seven PDF plots used in the poster and the standalone decoder diagram.
- The data folder contains the results used for the plots and the source values for the two LaTeX tables.

## Build

Run **make** from this directory to compile the poster with pdfLaTeX. The checked-in figures are sufficient for LaTeX and Overleaf.

For plot or data edits, install the Python dependencies and run:

    python3 -m pip install -r requirements.txt
    make figures
    make diagram

The last command rebuilds the poster and exports the decoder diagram with its color key. The benchmark bar chart (**figures/2-multibench.pdf**) is the team’s original vector export. Its horizontal labels are set in the poster source, and the plotting script leaves that PDF in place.

## Data provenance

| Section | Source |
|---|---|
| Four-model table | Experiment #1 Standard rows at 553a5a3, bundled in data/l40s_four_model_data.csv. |
| Accuracy, baselines, and batch size | Standard, Untouched, and Standard batch tables from main at c054483. The first-disagreement means and paired batch intervals are from the handoff at that revision. |
| Slack and buffer sweeps | The two CSVs under poster/exp34_sweeps on main at c054483. |
| Hardware comparison | The matched-DFlash Standard and Untouched rows from Ani’s A6000 study at 843e8c5. The batch-8 note uses the Untouched batch subset from the same study. |
| Replica precision | The Standard middle-precision CSV from Ani’s branch at 23fcf9d, including the per-benchmark rows. The poster plots the pooled rows. |

Both earlier poster layouts and their intermediate assets are preserved in [the poster archive at cebc7fd](https://github.com/harini-tt/tinyml/tree/cebc7fdf3fd257849bd9077799088bb70826d087/poster/beamer/).
