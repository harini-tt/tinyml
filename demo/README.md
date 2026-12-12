# Demo video

[![Speculate Twice, Verify Once demo: BF16, DFlash and ours racing on one prompt](speculate-twice-demo.gif)](speculate-twice-demo.mp4)

The animation above is a GIF preview. Click it for the full-quality video, [speculate-twice-demo.mp4](speculate-twice-demo.mp4).

A 30 s video of Qwen3-8B answering one prompt three ways on an NVIDIA L40S, side by side:
plain BF16 decoding, tuned DFlash at δ = 1, and our hierarchy at δ = 1. It opens with a
title and an animation of how DFlash and our method use the BF16 model, then races the
three columns using streaming timings measured on the GPU.

The video uses HumanEval/124, where all three wrote the same 254 tokens. Ours took 0.53 s,
DFlash 0.99 s and BF16 5.45 s, each the median of 3 runs: 1.87x DFlash and 10.3x BF16.
The prompt was hand-picked from 8 candidates; across all 464 Standard prompts the speedups
are 1.68x DFlash and 5.97x BF16.

## Render

```
uv run --no-project --with pillow --with numpy python demo/render/render.py \
  --timeline demo/data/captures/HumanEval__124.json --out demo/out/speculate-twice-demo.mp4
```

Add `--preview` for a fast 10 fps render, or `--still 5,12.5,20 --out <prefix>` to write
PNG frames at those times. Renders go to `demo/out/`, which git ignores. To update the copies
this README shows, copy the video to `demo/speculate-twice-demo.mp4` and remake the GIF:

```
ffmpeg -i demo/speculate-twice-demo.mp4 -vf "fps=10,scale=960:-1:flags=lanczos,split[s0][s1];\
[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  demo/speculate-twice-demo.gif
```

Colours, fonts and scene lengths are constants at the top of `render.py`. It needs ffmpeg
and the macOS SF Mono and SF Pro fonts.

## Data

`data/captures/` holds one timeline per captured prompt: every streamed chunk with its
arrival time for each method, plus the medians and speedups. `captures_summary.json` has
every run's latency, token counts and whether ours matched BF16 token for token.

To capture new timings on a Modal L40S (about 16 GPU minutes for 8 prompts × 3 runs):

```
MODAL_PROFILE=amongus TINYML_GPU=L40S uv run --locked modal run --detach --env main \
  scripts/modal_b200.py::serve --command "-m sglang_engine.demo_stream run \
  --study experiments/studies/study.exp2.l40s.toml --manifest data/manifests/standard_v1.jsonl \
  --prompts HumanEval/124 --reps 3 --output runs/demo_stream_l40s"
MODAL_PROFILE=amongus tools/sync.sh demo_stream_l40s
uv run --locked python -m sglang_engine.demo_stream assemble --run .results/demo_stream_l40s \
  --manifest data/manifests/standard_v1.jsonl --out demo/data/captures
```

`sglang_engine/demo_stream.py` launches each method exactly as the Table 1 runner does,
in its own process, and streams every request.

`render/synthetic_timeline.py` builds an approximate timeline from earlier
non-streaming runs. It was used to draft the video before the real timings existed.
