# Standard middle-model precision sweep on Modal

Item 8 measures all four middle-model formats and all four controls on one L40S in the `amogus` workspace. Each configuration uses the same 464 Standard prompts. The full sweep measures stock DFlash and the two threshold-matched direct DFlash controls again on this GPU. [Configuration and metric definitions](../README.md)

The CPU preflight hashed all six staged weight files and 46 auxiliary files on the mounted team volume. The Standard manifest matched the paper digest. The final BF16 target and stock DFlash drafter resolve to the revisions pinned in the study. [Expected files](expected.json) · [Verified software and weight hashes](cpu-preflight.json)

The Modal runner checks the physical GPU, records its UUID, and runs the same native timing and instrumented replay as Engaging. Before the first full baseline starts, a separate reviewer reads the 72 smoke outputs, four pilot prompts per configuration, both hierarchical token replays and independent BF16 first-difference measurements. [Launcher](app.py) · [Runner](run_modal.py) · [Pilot checks](review.py)

Stock DFlash produced the same tokens on all 464 prompts across both cards. The 77,846 tokens took 550.70 seconds of total request time on Modal and 544.17 seconds on Engaging. [Full-panel baseline check](stock-baseline-cross-site.json)

## Reproduce the measured source

From a checkout containing paper commit `c054483ec6a420cdef30ebe9794a9cfda552215c`, set `ARTIFACT` to the absolute path of this directory. The bundle holds the two experiment commits based on that paper commit.

```sh
git bundle verify "$ARTIFACT/measured-source.bundle"
git fetch "$ARTIFACT/measured-source.bundle" HEAD
git archive "$(cat "$ARTIFACT/revision")" > "$ARTIFACT/source.tar"
python3 -c 'import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]); assert hashlib.sha256((p/"source.tar").read_bytes()).hexdigest()==(p/"archive.sha256").read_text().strip()' "$ARTIFACT"
```

The launcher uses the recorded Modal runtime image and the existing `tinyml-experiments` volume in the `main` environment. The weight directory is `checkpoints/sglang/ani-item8-standard-w8-180bf51`. From this directory, `MODAL_PROFILE=amogus modal run --env main app.py::prepare --weights` repeats the CPU check. `MODAL_PROFILE=amogus modal run --detach --env main app.py::sweep` starts a fresh eight-hour-limit, single-L40S attempt. Each attempt writes its inputs, records, token traces, pilot receipt and summary under its own directory in `runs/ani-item8-standard-20261201/`.

## Validated migration

Modal attempt `modal-7a3d41304d7b4703` passed all 12 six-prompt smoke configurations. Both four-prompt hierarchical pilots reproduced every timed token on the Modal L40S. Across providers, 72/72 smoke outputs and 16/16 full-length pilot outputs had identical token sequences. [Pilot review](pilot-review.json) · [Cross-site token comparison](cross-site-pilot-tokens.json)

Engaging job `31199498` released its GPU after its completed configurations were recorded. Its separate partial result contains `direct_stock_d0`, `nvfp4_d0`, `int4_d1`, `direct_d0`, `fp8_d0`. All completed configurations have 464 requests. The paper sweep uses its own Modal baselines and timings. [Engaging audit](engaging-retained-audit.json) · [Retained records and traces](engaging-retained-records.tar.gz) · [Release receipt](engaging-cutover.json)

## Full-panel results

All 12 configurations completed. All 3,712 hierarchical token replays matched the timed outputs. [Per-benchmark figure and table](../../../../../../poster/middle_precision_standard/README.md) · [Native summary](standard-summary.json) · [Records and traces](standard-records.tar.gz) · [Checksums and counts](verification.json)

To rebuild the table, extract the records, copy `standard-summary.json` into the extracted `study/` folder as `summary.json`, then run `python reduce_standard.py PATH_TO_STUDY OUTPUT_DIR`.
