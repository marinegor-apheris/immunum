"""Run the NAT training on Modal: one T4 GPU, one reusable volume, a slim image.

One-time setup (uploads the corpus once; the volume persists between runs):

    uvx modal volume create nat-data
    uvx modal volume put nat-data data/antigen_receptors_sample.parquet /data/antigen_receptors_sample.parquet

Everyday run (appends a run directory to the volume):

    uvx modal run scripts/train_nat_modal.py --epochs 2 --max-sequences 20000

The training itself is scripts/train_nat.py, invoked with --device cuda: the
teachers label on the function's four CPUs while the NAT trains on the T4. A
run's exported checkpoint lands in /vol/runs/<id>/ on the volume; fetch it back
with `uvx modal volume get nat-data /runs/<id> ./nat-<id>`.
"""

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

IMAGE = (
    # python:3.12-slim already ships its python; adding one again collides with it.
    modal.Image.from_registry("python:3.12-slim-bookworm")
    .pip_install("torch==2.*", "polars>=1.30", "numpy>=1.26")
    # The training script, the teacher checkpoints it rebuilds, and the golden
    # fixtures its self-check needs, mounted at run time (not baked in, so an
    # edit to any of them lands on the next run without a rebuild).
    .add_local_dir(REPO_ROOT / "scripts", "/repo/scripts", copy=False)
    .add_local_dir(REPO_ROOT / "resources", "/repo/resources", copy=False)
    .add_local_dir(REPO_ROOT / "fixtures", "/repo/fixtures", copy=False)
)

VOLUME = modal.Volume.from_name("nat-data", create_if_missing=True)
CORPUS = "/vol/data/antigen_receptors_sample.parquet"

app = modal.App("immunum-nat-training")


@app.function(image=IMAGE, gpu="T4", cpu=4, timeout=4 * 60 * 60, volumes={"/vol": VOLUME})
def train(
    run_id: str,
    epochs: int,
    max_sequences: int,
    batch_size: int,
    seed: int,
    augment: bool,
    insertion_weight: float = 1.0,
    flank_skip_weight: float = 1.0,
    internal_skip_weight: float = 1.0,
    max_flank: int = 40,
    truncation_3p_rate: float = 0.15,
    extra_flank_rate: float = 0.3,
) -> str:
    """One training run of scripts/train_nat.py, checkpointing into the volume."""
    if not Path(CORPUS).is_file():
        raise RuntimeError(
            f"no corpus at {CORPUS}: upload it once with "
            "`uvx modal volume put nat-data data/antigen_receptors_sample.parquet "
            "/data/antigen_receptors_sample.parquet`"
        )
    command = [
        "python", "/repo/scripts/train_nat.py",
        "--data", CORPUS,
        "--epochs", str(epochs),
        "--max-sequences", str(max_sequences),
        "--batch-size", str(batch_size),
        "--device", "cuda",
        "--label-cache", "/vol/data/.nat_labels_cache.parquet",
        "--out-dir", f"/vol/runs/{run_id}",
    ]
    if not augment:
        command.append("--no-augment")
    for flag, value in (
        ("--insertion-weight", insertion_weight),
        ("--flank-skip-weight", flank_skip_weight),
        ("--internal-skip-weight", internal_skip_weight),
        ("--max-flank", max_flank),
        ("--truncation-3p-rate", truncation_3p_rate),
        ("--extra-flank-rate", extra_flank_rate),
    ):
        command += [flag, str(value)]
    # Streamed, not captured: a run's loss curve should be readable while it trains.
    # The last lines still come back with a failure, since the stream above the
    # raise is what the function log keeps.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail: list[str] = []
    for line in process.stdout:
        print(line, end="")
        tail.append(line)
        tail = tail[-40:]
    process.wait()
    if process.returncode != 0:
        raise RuntimeError(
            f"training failed with exit code {process.returncode}\n" + "".join(tail)
        )
    return run_id


@app.local_entrypoint()
def main(
    epochs: int = 2,
    max_sequences: int = 20000,
    batch_size: int = 256,
    seed: int = 0,
    insertion_weight: float = 1.0,
    flank_skip_weight: float = 1.0,
    internal_skip_weight: float = 1.0,
    max_flank: int = 40,
    truncation_3p_rate: float = 0.15,
    extra_flank_rate: float = 0.3,
    wait_call: str = "",
) -> None:
    """Spawn a training run server-side, or wait for one already running.

    The default spawns the call and returns at once: the run's lifetime belongs to
    Modal, not to this CLI, so nothing here dies when the machine that launched it
    does. `--wait-call CALL_ID` blocks on a spawned call instead.
    """
    if wait_call:
        run_id = modal.FunctionCall.from_id(wait_call).get()
        print(f"call {wait_call} finished: run {run_id}")
        print(f"fetch the checkpoint: uvx modal volume get nat-data /runs/{run_id} ./nat-{run_id}")
        return
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    call = train.spawn(
        run_id, epochs, max_sequences, batch_size, seed, True,
        insertion_weight, flank_skip_weight, internal_skip_weight, max_flank, truncation_3p_rate,
        extra_flank_rate,
    )
    print(
        f"spawned run {run_id} as call {call.object_id}; its results land in the volume "
        f"under /runs/{run_id}, whatever happens to this CLI. Wait for it with "
        f"--wait-call {call.object_id}"
    )
