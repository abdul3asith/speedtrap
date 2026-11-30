"""His exact pytorch/executorch#25235 setup on other GPUs: openpi's pi05_libero weights, 224 images, 10 actions,
timed against openpi's own JAX and PyTorch paths with his run_ab.sh and compare.py.

One image holds both environments, so his scripts run unchanged in one container on one GPU:
    system python 3.12   -> the bundle env (lerobot-export, ExecuTorch, Torch-TensorRT)
    /opt/openpi/.venv    -> openpi at 215abfb (JAX + its patched transformers, python 3.11)

    uv run modal run cloud/pi05_openpi.py::prepare                    # A-C, once (download, convert, frames, policy)
    uv run modal run cloud/pi05_openpi.py::export --gpu-name l40s     # D, once per GPU (~10-15 min)
    uv run modal run cloud/pi05_openpi.py::ab --gpu-name l40s         # E-F, his table on this GPU

    GPU=L4 uv run modal run cloud/pi05_openpi.py::export --gpu-name l4
    GPU=L4 uv run modal run cloud/pi05_openpi.py::ab --gpu-name l4
"""

import os

import modal

GPU = os.environ.get("GPU", "L40S")

LEROBOT_COMMIT = (
    "434dfad796dd2563899d5cdb813a590f727026f5"  # shoumikhin/lerobot, branch pi05-repro
)
OPENPI_COMMIT = (
    "215abfb217dbac7d5f1273282331b9b1866c0479"  # the openpi commit in his issue
)
LEROBOT = (
    f"lerobot[pi,export] @ git+https://github.com/shoumikhin/lerobot@{LEROBOT_COMMIT}"
)
TASK = "pick up the book and place it in the back compartment of the caddy"

SRC = "/opt/src"  # his lerobot branch, for benchmarks/pi05_compare
BENCH = f"{SRC}/benchmarks/pi05_compare"
OPENPI = "/opt/openpi"
OPENPI_PY = f"{OPENPI}/.venv/bin/python"

D = "/data"  # volume: checkpoints, frames, bundles, results
JAX_CKPT = f"{D}/pi05_libero"
PT_CKPT = f"{D}/pi05_libero_pytorch"
FRAMES = f"{D}/frames224.npz"
POLICY = f"{D}/pi05_openpi_libero"
BUNDLES = f"{D}/bundles"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "git-lfs", "ffmpeg", "curl", "build-essential")
    # bundle env (system python), same as cloud/pi05_trt.py
    .pip_install("torch_tensorrt[executorch]", LEROBOT, "gsutil", "uv")
    .run_commands(
        f"git clone --depth 1 -b pi05-repro https://github.com/shoumikhin/lerobot {SRC}",
        f"cd {SRC} && test $(git rev-parse HEAD) = {LEROBOT_COMMIT}",
    )
    # openpi env, following openpi's README at that commit
    .env({"GIT_LFS_SKIP_SMUDGE": "1", "UV_LINK_MODE": "copy"})
    .run_commands(
        f"git clone https://github.com/Physical-Intelligence/openpi {OPENPI}",
        f"cd {OPENPI} && git checkout {OPENPI_COMMIT} && git submodule update --init --recursive",
        f"cd {OPENPI} && uv sync",
        # openpi's PyTorch path needs its patched transformers (its README, "Setup" step 3)
        f"cd {OPENPI} && cp -r src/openpi/models_pytorch/transformers_replace/* "
        ".venv/lib/python3.*/site-packages/transformers/",
        f'{OPENPI_PY} -c \'import transformers, jax, torch; print("openpi env:", transformers.__version__, '
        "jax.__version__, torch.__version__)'",
    )
)

app = modal.App("pi05-openpi", image=image)
vol = modal.Volume.from_name("pi05-openpi", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLUMES = {D: vol, "/root/.cache/huggingface": hf_cache}
SECRETS = [modal.Secret.from_name("huggingface")]


def sh(cmd, **kw):
    import subprocess

    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, shell=isinstance(cmd, str), **kw)


@app.function(
    gpu=GPU, cpu=8.0, memory=65536, timeout=3 * 3600, volumes=VOLUMES, secrets=SECRETS
)
def prepare():
    """A-C: openpi's JAX checkpoint, its PyTorch conversion, his 16 frames at 224, and the LeRobot policy folder."""
    import os

    openpi_env = {
        **os.environ,
        "PYTHONPATH": f"{OPENPI}/src:{OPENPI}/packages/openpi-client/src",
    }

    if not os.path.exists(f"{JAX_CKPT}/params"):
        os.makedirs(JAX_CKPT, exist_ok=True)
        sh(f"gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_libero/* {JAX_CKPT}/")
        vol.commit()

    if not os.path.exists(f"{PT_CKPT}/model.safetensors"):
        sh(
            [
                OPENPI_PY,
                f"{OPENPI}/examples/convert_jax_model_to_pytorch.py",
                "--config_name",
                "pi05_libero",
                "--checkpoint_dir",
                JAX_CKPT,
                "--output_path",
                PT_CKPT,
            ],
            cwd=OPENPI,
            env=openpi_env,
        )
        vol.commit()

    if not os.path.exists(FRAMES):
        sh(
            [OPENPI_PY, f"{BENCH}/make_frames.py", FRAMES], env=openpi_env
        )  # his original, 224
        vol.commit()

    if not os.path.exists(f"{POLICY}/config.json"):
        norm = f"{JAX_CKPT}/assets/physical-intelligence/libero/norm_stats.json"
        sh(
            ["python", f"{BENCH}/make_checkpoint.py", PT_CKPT, norm, POLICY]
        )  # bundle env
        vol.commit()

    sh(f"du -sh {JAX_CKPT} {PT_CKPT} {FRAMES} {POLICY}")


@app.function(
    gpu=GPU, cpu=8.0, memory=32768, timeout=2 * 3600, volumes=VOLUMES, secrets=SECRETS
)
def export(gpu_name: str = "l40s"):
    """D: export the bundle from openpi's weights, exactly his command."""
    import resource
    import time

    out = f"{BUNDLES}/{gpu_name}_one"
    t = time.time()
    sh(
        [
            "lerobot-export",
            f"--policy.path={POLICY}",
            "--backend.type=executorch_tensorrt",
            "--policy.dtype=bfloat16",
            f"--task={TASK}",
            "--one_program=true",
            f"--output_dir={out}",
        ]
    )
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    print(
        f"EXPORT {out} | {(time.time() - t) / 60:.1f} min | peak host RAM {peak_gb:.1f} GB"
    )
    vol.commit()


@app.function(
    gpu=GPU, cpu=8.0, memory=65536, timeout=6 * 3600, volumes=VOLUMES, secrets=SECRETS
)
def ab(gpu_name: str = "l40s", rounds: int = 3):
    """E-F: his run_ab.sh (references, then rounds of jax585 / pt585 / bundle) and compare.py, then his table."""
    import glob
    import json
    import os
    import statistics
    import subprocess

    out = f"{D}/out_{gpu_name}"
    bundle = f"{gpu_name}_one"
    env = {
        **os.environ,
        "OPENPI_PY": OPENPI_PY,
        "OPENPI_SRC": OPENPI,
        "BUNDLE_PY": "python",
        "BUNDLES": BUNDLES,
        "JAX_CKPT": JAX_CKPT,
        "PT_CKPT": PT_CKPT,
        "FRAMES": FRAMES,
    }

    if not os.path.exists(f"{out}/ref_state.npz"):
        sh(
            ["bash", f"{BENCH}/run_ab.sh", "0", out, "1", "ref_state", "ref"], env=env
        )  # float32 references
        vol.commit()
    sh(
        [
            "bash",
            f"{BENCH}/run_ab.sh",
            "0",
            out,
            str(rounds),
            "jax585",
            "pt585",
            f"bundle:{bundle}",
        ],
        env=env,
    )
    vol.commit()

    def compare(ref, test):
        r = subprocess.run(
            ["python", f"{BENCH}/compare.py", f"{out}/{ref}.npz", f"{out}/{test}.npz"],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(r.stdout.split("COMPARE ", 1)[1])

    rows = [
        ("ExecuTorch + TensorRT", bundle, "ref_state"),
        ("openpi PyTorch, torch.compile", "pt585", "ref"),
        ("openpi JAX", "jax585", "ref"),
    ]
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()

    table = []
    for label, name, ref in rows:
        runs = sorted(glob.glob(f"{out}/{name}_r*.json"))
        p50s = [json.load(open(f))["model_ms"]["p50"] for f in runs]
        # his "GPU memory": what nvidia-smi reports for the card after the timed chunks
        mems = [json.load(open(f))["steady_card_mib"] or 0 for f in runs]
        err = compare(ref, f"{name}_r1")
        table.append(
            (
                label,
                statistics.median(p50s),
                statistics.median(mems) / 1024,
                err["max_abs_err"],
                err["mean_abs_err"],
                p50s,
            )
        )

    base = table[0][1]
    print(
        f"\n{gpu} | openpi pi05_libero, bf16, batch 1, 10 steps, 10 actions | median of {rounds} rounds\n"
    )
    print(
        "| Path | Time per chunk | Time saved by ExecuTorch + TensorRT | GPU memory | Max / mean error vs float32 |"
    )
    print("|---|---|---|---|---|")
    for label, ms, gib, mx, mean, _ in table:
        saved = "" if ms == base else f"{(1 - base / ms) * 100:.0f}%"
        print(
            f"| {label} | {ms:.1f} ms | {saved} | {gib:.1f} GiB | {mx:.4f} / {mean:.4f} |"
        )
    print("\nper-round p50 (ms):", {label: p50s for label, *_, p50s in table})
