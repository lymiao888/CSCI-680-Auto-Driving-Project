# ThinkOnce: Reducing Tail Latency in Driving VLAs by Reusing Reasoning Across Control Steps

CSCI 680 (Autonomous Driving and Connected Mobility), William & Mary, Fall 2026 — final project.

Reasoning vision-language-action (VLA) models regenerate a natural-language reasoning trace at every
control step, although the trace is usually the same as 0.1 s earlier. **ThinkOnce** treats the
previous step's trace as a speculative draft, verifies the whole draft in one forward pass under the
new observation, and decodes only from the first token where the model disagrees. A deadline-aware
scheduler acts on the unverified draft for one step when fresh reasoning would miss the step budget.

Model: NVIDIA Alpamayo 1.5 (10B). Data: 100 clips (11,000 control steps at 10 Hz) of the NVIDIA
PhysicalAI-AV dataset. Hardware: NVIDIA A100 80 GB.

## Key results

| | Vanilla (B1) | ThinkOnce | ThinkOnce + deadline (α = 0.8) |
|---|---|---|---|
| Sequential decode passes / step | 15.7 | 3.2 (4.8× fewer) | — |
| Mean step latency | 1,524 ms | 982 ms (1.55×) | — |
| p99 step latency | 2,884 ms | 2,420 ms | 1,348 ms |
| Deadline-miss rate at D = 0.8 × median B1 | 92% | 12% | 1.6% |
| Energy / step | 264 J | 172 J | — |
| Traces identical to B1 | — | 98.6% in bf16, 100% of mismatches resolved in fp32 | — |

- Decoding is 45% of mean latency but 98.8% of its variance; 86% of steps repeat the previous trace.
- The deadline-scheduler numbers come from a trace-driven simulation over measured stage times.

Full write-up: [`report/final_report.pdf`](report/final_report.pdf).

## Repository layout

```
thinkonce/
  engine.py        KV-cache-level Alpamayo 1.5 rollout: prefill, greedy decode,
                   one-pass draft verification + KV crop, action expert, per-stage timing
  run_replay.py    paired 10 Hz replay of B1 / ThinkOnce / B3(k) on PhysicalAI-AV clips
  analyze.py       all metrics, B2 estimate, deadline-scheduler simulation, figures, summary.json
  diag_margin.py   logit-margin diagnosis of the bf16 mismatches (numerical near-ties)
  fp32_check.py    fp32 re-run of mismatched steps + random matched controls
  smoke_test.py    checks the greedy engine == HF generate(do_sample=False) on one frame
  smoke_dummy.py   minimal engine run without the dataset
  peek.py          print traces from a run directory
scripts/
  env.example.sh   environment variables / venv activation (edit paths)
results/           summary.json, fig1–fig7, margin_diag.json, fp32_check*.json, timeline_traces.txt
data/raw_runs/     per-clip replay records (*.jsonl, *.npz) and GPU power logs (power_gpu*.csv)
logs/              setup, replay, analysis, diagnosis and fp32 logs
report/            final report (PDF + LaTeX source + figures)
```

## Setup

1. Clone NVIDIA's Alpamayo 1.5 inference code next to this repository and install it in a
   Python 3.12 virtual environment (we used PyTorch 2.8.0, Transformers 4.57.1, flash-attn 2.8.3,
   physical_ai_av 0.2.0); see `requirements.txt`.
2. Request access to `nvidia/Alpamayo-1.5-10B` and to the PhysicalAI-AV dataset on Hugging Face and
   log in (`huggingface-cli login`).
3. Edit and source `scripts/env.example.sh`.

## Reproduce

```bash
cd thinkonce
python smoke_test.py                                    # engine == HF greedy generate

# replay 100 clips, split over two GPUs
CUDA_VISIBLE_DEVICES=0 python run_replay.py --out ../data/raw_runs --shard 0 --num-shards 2 \
    --clip-list ../../alpamayo1.5/notebooks/clip_ids.parquet
CUDA_VISIBLE_DEVICES=1 python run_replay.py --out ../data/raw_runs --shard 1 --num-shards 2 \
    --clip-list ../../alpamayo1.5/notebooks/clip_ids.parquet

python analyze.py ../data/raw_runs ../results            # metrics + figures (CPU only)
python diag_margin.py ../data/raw_runs ../results/margin_diag.json
python fp32_check.py ../data/raw_runs ../results/fp32_check.json
```

Power was logged during the replay with `nvidia-smi` (one CSV per GPU, `data/raw_runs/power_gpu*.csv`).

`analyze.py` only needs the files in `data/raw_runs/`, so all numbers and figures in the report can
be regenerated without a GPU.

## Notes and limitations

- Both B1 and ThinkOnce use greedy decoding; the official code samples (T = 0.6, top-p 0.98),
  under which "identical output" is undefined.
- B2 (prompt-lookup decoding) latency is estimated from measured pass counts, not measured end to end.
- The deadline scheduler is evaluated by trace-driven simulation; asynchronous trace completion
  is not implemented, and the bound is not hard (worst step 3.4 s at α = 0.8).
- Open-loop evaluation on one GPU type and the first 11 s of each clip.
