"""pi0.5 with ExecuTorch + TensorRT on Modal, reproducing pytorch/executorch#25235 on other GPUs.

    uv run modal run cloud/pi05_trt.py::check                         # 1. tools installed?
    uv run modal run cloud/pi05_trt.py::export                        # 2. export the bundle (~10 min)
    uv run modal run cloud/pi05_trt.py::bench                         # 3. time it with his bench_bundle.py

Pick the GPU with an env var, e.g.  GPU=L4 uv run modal run cloud/pi05_trt.py::export --gpu-name l4
"""

import os

import modal

GPU = os.environ.get("GPU", "L40S")

LEROBOT_COMMIT = "434dfad796dd2563899d5cdb813a590f727026f5"  # branch pi05-repro of shoumikhin/lerobot
LEROBOT = (
    f"lerobot[pi,export] @ git+https://github.com/shoumikhin/lerobot@{LEROBOT_COMMIT}"
)
OPENPI_CLIENT = (
    "openpi-client @ git+https://github.com/Physical-Intelligence/openpi.git@215abfb"
    "#subdirectory=packages/openpi-client"
)
POLICY = "lerobot/pi05_libero_finetuned_v044"
TASK = "pick up the book and place it in the back compartment of the caddy"
SRC = "/opt/src"  # his branch checkout, for the benchmark scripts
BENCH = f"{SRC}/benchmarks/pi05_compare"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "ffmpeg")
    .pip_install("torch_tensorrt[executorch]", LEROBOT, "pyarrow", "pillow")
    # openpi-client pins numpy<2, lerobot needs numpy>=2. make_frames.py only uses its image_tools
    # (plain numpy + PIL resize), so install it without its pins and keep lerobot's numpy.
    .pip_install(OPENPI_CLIENT, extra_options="--no-deps")
    .run_commands(
        "python -c 'from openpi_client import image_tools; import numpy; print(\"numpy\", numpy.__version__)'",
        f"git clone --depth 1 -b pi05-repro https://github.com/shoumikhin/lerobot {SRC}",
        f"cd {SRC} && test $(git rev-parse HEAD) = {LEROBOT_COMMIT}",  # fail the build if his branch moved
    )
)

app = modal.App("pi05-trt", image=image)
bundles = modal.Volume.from_name("pi05-bundles", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLUMES = {"/bundles": bundles, "/root/.cache/huggingface": hf_cache}
SECRETS = [modal.Secret.from_name("huggingface")]


@app.function(gpu=GPU, timeout=1800)
def check():
    """Step 1: nvcc, versions and lerobot-export are all present."""
    import subprocess

    import executorch  # noqa: F401
    import lerobot  # noqa: F401
    import torch
    import torch_tensorrt

    print(
        subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout[
            -60:
        ]
    )
    print(
        "torch",
        torch.__version__,
        "| trt",
        torch_tensorrt.__version__,
        "| gpu",
        torch.cuda.get_device_name(),
    )
    print(
        subprocess.run(
            ["lerobot-export", "--help"], capture_output=True, text=True
        ).stdout[:300]
    )


@app.function(gpu=GPU, memory=32768, timeout=3600, volumes=VOLUMES, secrets=SECRETS)
def export(gpu_name: str = "l40s", one_program: bool = True):
    """Step 2: export pi0.5 to a bundle on the volume, and record time + peak host RAM."""
    import resource
    import subprocess
    import time

    out = f"/bundles/{gpu_name}_{'one' if one_program else 'chain'}"
    cmd = [
        "lerobot-export",
        f"--policy.path={POLICY}",
        "--backend.type=executorch_tensorrt",
        "--policy.dtype=bfloat16",
        f"--one_program={str(one_program).lower()}",
        f"--output_dir={out}",
        f"--task={TASK}",
    ]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    mins = (time.time() - t) / 60
    peak_gb = (
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    )  # Linux: KB -> GB
    print(r.stdout[-2000:], r.stderr[-2000:])
    print(
        f"exit={r.returncode} | {out} | export {mins:.1f} min | peak host RAM {peak_gb:.1f} GB"
    )
    bundles.commit()


@app.function(gpu=GPU, timeout=3600, volumes=VOLUMES, secrets=SECRETS)
def bench(bundle: str = "l40s_one", rounds: int = 3, chunks: int = 30, size: int = 256):
    """Step 3: time the bundle with his bench_bundle.py, a fresh process per round, median of round medians.

    size: image size the bundle expects. LeRobot's pi05_libero_finetuned_v044 takes 256x256 (LeRobot's LIBERO
    images); his H100 bundle, made from openpi's weights, takes 224. His make_frames.py hardcodes 224, so we
    write a copy with the size swapped and make the same 16 frames at our size.
    """
    import json
    import os
    import statistics
    import subprocess

    import torch

    frames = f"/bundles/frames{size}.npz"
    if not os.path.exists(frames):
        maker = f"/tmp/make_frames_{size}.py"
        src = open(f"{BENCH}/make_frames.py").read()
        assert "resize_with_pad(image, 224, 224)" in src, "his make_frames.py changed"
        open(maker, "w").write(
            src.replace(
                "resize_with_pad(image, 224, 224)",
                f"resize_with_pad(image, {size}, {size})",
            )
        )
        subprocess.run(["python", maker, frames], check=True)
        bundles.commit()

    gpu = torch.cuda.get_device_name()
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    del torch  # the bench itself runs in fresh subprocesses that never import torch

    p50s = []
    for r in range(rounds):
        out = f"/bundles/{bundle}_r{r}.json"
        subprocess.run(
            [
                "python",
                f"{BENCH}/bench_bundle.py",
                f"/bundles/{bundle}",
                "--frames",
                frames,
                "--out",
                out,
                "--chunks",
                str(chunks),
                "--actions",
                f"/bundles/{bundle}_r{r}.npz",
            ],
            check=True,
        )
        row = json.load(open(out))
        p50s.append(row["model_ms"]["p50"])
        print(
            f"round {r}: p50 {row['model_ms']['p50']} ms | p99 {row['model_ms']['p99']} ms"
            f" | card {row['steady_card_mib']} MiB | torch loaded: {row['torch_loaded']}"
        )
    bundles.commit()

    print(f"\n{gpu} | driver {driver} | bundle {bundle}")
    print(f"MEDIAN of {rounds} rounds: {statistics.median(p50s):.1f} ms per chunk")
