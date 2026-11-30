# speedtrap: Does a Faster VLA Still Work?
Certifying compilation and quantization of vision-language-action models across GPUs.

[Blog post](https://abdulbasith.pages.dev/blog/overhead-bound-inference/) · [Raw results](results/speed/) · [Technique table](results/tables/technique_table.md)

## TL;DR
Speed-ups can silently change robot task success.
This repo measures speed (latency, p99, memory) for each technique, and will certify task success on LIBERO with paired tests.

So far: SmolVLA at batch size 1 is **overhead-bound**. The CPU launching GPU work sets the pace, not the math. Lower precision and int8 make it slower; `torch.compile` makes it 5.4× faster but takes ~14 minutes on the first call.

## Results
SmolVLA on an NVIDIA L40S, run `64d17ce0` (Modal, OCI host, driver 610.57.04). Warm-up 20, 200 timed actions, GPU synchronized.

| Technique | What it does | p50 | Peak memory | Speed-up |
|---|---|---:|---:|---:|
| `native` | As shipped (bf16) | 350 ms | 1.28 GB | 1.00× |
| `fp32_cast` | Twice the precision | 331 ms | 2.50 GB | 1.06× |
| `fp16_autocast` | Math in fp16 | 397 ms | 1.29 GB | 0.88× |
| `bf16_autocast` | Math in bf16 | 360 ms | 1.28 GB | 0.97× |
| `int8_weight` | Weights in 8-bit integers | 468 ms | 0.70 GB | 0.75× |
| `compile` | `torch.compile` (default mode) | 65 ms | 1.39 GB | 5.4× |

The same GPU is about 1.6× slower on AWS hosts (driver 620.70.06) than on OCI hosts; see `results/logs/2026-11-20_machines.jsonl` and the later runs in `results/speed/`.

**Not done yet:** task success, the certification bounds (`benchmarks/success.py`, `benchmarks/certify.py`), π0.5 numbers and the leaderboard.

## Techniques
Defined in [benchmarks/techniques.py](benchmarks/techniques.py):

- **Baseline:** `native`, `fp32_cast`
- **Precision:** `fp16_autocast`, `bf16_autocast`
- **Compilation:** `compile`, `compile_reduce_overhead`, `compile_max_autotune`
- **Quantization (torchao):** `int8_weight`, `int4_weight`, `int8_compile`

## Install
Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and, for real numbers, an NVIDIA GPU with a recent CUDA driver. Without a GPU everything falls back to the CPU, which is fine for checking the code but not for timing.

```bash
uv sync
huggingface-cli login     # or: export HF_TOKEN=<your token>
```

## Run on any GPU
Works on a local workstation, a university cluster, or a cloud VM (Lambda, RunPod, AWS, GCP...). On a Linux machine with an NVIDIA GPU:

```bash
nvidia-smi                                              # the GPU and driver are visible
uv run python -c "import torch; print(torch.cuda.get_device_name())"
```

The harness picks `cuda` automatically when it's available. Time one model with one technique:

```python
# speed.py — run with: uv run python speed.py
from benchmarks.models import get_model
from benchmarks.policy import load_policy
from benchmarks.speed import measure_speed
from benchmarks.techniques import get_technique

bundle = load_policy(get_model("smolvla"), get_technique("compile"))
r = measure_speed(bundle, n=200, warmup=20)
print(f"p50 {r['p50_ms']:.0f} ms  p99 {r['p99_ms']:.0f} ms  "
      f"first call {r['first_call_ms'] / 1000:.1f} s  memory {r.get('peak_mem_gb', 0):.2f} GB")
```

Swap `"smolvla"` for `"pi05"`, and `"compile"` for any name under [Techniques](#techniques). [scripts/try_speed.py](scripts/try_speed.py) is a ready-made version.

To compare techniques fairly:
- **Run them all in one process on one machine.** The same GPU model varied about 1.6× between hosts in our runs, so numbers from different machines aren't comparable.
- **Keep the machine quiet.** Other CPU-heavy work slows an overhead-bound model down.
- **Note the host:** GPU, driver (`nvidia-smi`), CPU, and `torch` / `lerobot` / `torchao` versions.

> Saving results as rows in `results/speed/` is currently only built into the Modal runner below. A local runner (`scripts/run_speed.py`) is planned.

## Run on Modal (what the paper uses)
[Modal](https://modal.com) rents the GPU per run, records the host machine, and saves one row per technique to `results/speed/<timestamp>_<run_id>.jsonl`. One-time setup:

```bash
uv run modal setup
uv run modal secret create huggingface HF_TOKEN=<your token>
```

Speed for every technique, in one container:

```bash
uv run modal run cloud/modal_app.py \
  --techniques native,fp32_cast,fp16_autocast,bf16_autocast,int8_weight,compile
```

Options: `--model pi05`, `--repeats 5` (one container each, to sample different hosts), `--profile` (saves a PyTorch profiler trace of `native`), and `GPU=L4` in front of the command to change the GPU.

## Charts and tables
Charts and tables (set `POST_RUN` in [charts/_style.py](charts/_style.py) to choose the run):

```bash
make charts            # writes charts/out/ and results/tables/
make publish-charts    # copies them into the blog post
```

## Add your model
Add a `ModelSpec` to `MODELS` in [benchmarks/models.py](benchmarks/models.py): the Hugging Face checkpoint, the LeRobot policy module and class, and a task instruction. Then run with `--model <name>`.

## Citation
```bibtex
@misc{basith2026speedtrap,
  authors = {Mohammad Abdul Basith, Aamir Shoeb},
  title  = {Does a Faster VLA Still Work? Certifying Compilation and Quantization Across GPUs},
  year   = {2026},
  url    = {https://github.com/abdul3asith/speedtrap}
}
```

## License
Apache 2.0, see [LICENSE](LICENSE).
