# Demo video

[![Speculate Twice, Verify Once: BF16, DFlash and STEVE answering one prompt](speculate-twice-demo.gif)](speculate-twice-demo.mp4)

The animation above is a GIF preview. Click it for the full-quality video, [speculate-twice-demo.mp4](speculate-twice-demo.mp4).

The video shows Qwen3-8B answering one prompt three ways on an NVIDIA L40S:
plain BF16 decoding, tuned DFlash at δ = 1 and STEVE at δ = 1. After an introduction
to verification, the three columns replay measured streaming times side by side.
Playback speed varies, but the timers show elapsed seconds.

All three methods generated the same 254 tokens on [HumanEval/124](data/captures/HumanEval__124.json).
Median latency over three runs was 0.53 s for STEVE, 0.99 s for DFlash and 5.45 s for BF16.
That makes STEVE 1.87× faster than DFlash and 10.3× faster than BF16 on this example,
selected from eight candidates. Across all [464 Standard prompts](../experiments/tables/exp2_mlsys/table_standard_12arms.csv),
the corresponding speedups were 1.68× and 5.97×.

## Render from a saved capture

Run from the repository root on macOS with `uv`, FFmpeg on `PATH`, and the SF Mono
and SF Pro system fonts. The [renderer](render/render.py) uses the saved timeline;
no GPU or model weights are needed.

```sh
uv run --no-project --with pillow python demo/render/render.py \
  --timeline demo/data/captures/HumanEval__124.json --out demo/out/speculate-twice-demo.mp4
```

Add `--preview` for a 10 fps render. For PNG frames, replace the output option
with `--still 5,12.5,20 --out demo/out/frame`. To make a GIF preview in the same
output directory, run:

```sh
ffmpeg -i demo/out/speculate-twice-demo.mp4 -vf "fps=10,scale=960:-1:flags=lanczos,split[s0][s1];\
[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  demo/out/speculate-twice-demo.gif
```

## Timing data

[Captures](data/captures/) contain each streamed chunk and its arrival time, plus median
latencies and speedups. The [summary](data/captures/captures_summary.json) lists individual
run times, token counts and agreement with BF16. The [synthetic timeline helper](render/synthetic_timeline.py)
interpolates chunk times from non-streaming records for layout tests only.

The [release benchmark](../README.md#installation-and-quick-start) is a separate four-method
comparison on 12 prompts. After setup, `bash reproduce.sh demo --dry-run` previews the
benchmark without running inference. The live benchmark produces a comparison table
and plot, not a streaming timeline.
