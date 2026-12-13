"""Run the NAT training on Modal: one T4 GPU, one reusable volume, a slim image.

One-time setup (uploads the seed corpus once; the volume persists between runs):

    uvx modal volume create nat-data
    uvx modal volume put nat-data data/antigen_receptors_sample.parquet /data/antigen_receptors_sample.parquet

Everyday run (appends a run directory to the volume):

    uvx modal run scripts/train_nat_modal.py --epochs 2 --max-sequences 20000

The FIRST run also caches the corpus: before training, scripts/sample_hf_corpus.py
samples every (chain, species) cell from HuggingFace (ConvergeBio/oas-unpaired) into
/vol/data/cache/<chain>/<species>.parquet, committed by its manifest.json. Later runs
find the manifest and train straight from the cache, with no HuggingFace access.
So one plain run is also the caching run:

    uvx modal run scripts/train_nat_modal.py --epochs 1 --max-sequences 200000 --per-cell 50000

The training itself is scripts/train_nat.py --data /vol/data/cache, invoked with
--device cuda: the teachers label on the function's four CPUs while the NAT trains
on the T4. A run's exported checkpoint lands in /vol/runs/<id>/ on the volume;
fetch it back with `uvx modal volume get nat-data /runs/<id> ./nat-<id>`.
"""

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

IMAGE = (
    # python:3.12-slim already ships its python; adding one again collides with it.
    modal.Image.from_registry("python:3.12-slim-bookworm")
    .pip_install(
        "torch==2.*", "polars>=1.30", "numpy>=1.26",
        # the HF corpus sampler's deps: remote parquet reads and the HF API
        "duckdb>=1.1", "pyarrow>=18", "huggingface_hub>=0.30",
    )
    # The training script, the teacher checkpoints it rebuilds, and the golden
    # fixtures its self-check needs, mounted at run time (not baked in, so an
    # edit to any of them lands on the next run without a rebuild).
    .add_local_dir(REPO_ROOT / "scripts", "/repo/scripts", copy=False)
    .add_local_dir(REPO_ROOT / "resources", "/repo/resources", copy=False)
    .add_local_dir(REPO_ROOT / "fixtures", "/repo/fixtures", copy=False)
)

VOLUME = modal.Volume.from_name("nat-data", create_if_missing=True)
CORPUS = "/vol/data/antigen_receptors_sample.parquet"
CACHE = "/vol/data/cache"
LABEL_CACHE = "/vol/data/.nat_labels_cache.parquet"

app = modal.App("immunum-nat-training")


def stream(command: list[str]) -> None:
    """Run `command`, streaming its output; raise with the tail when it fails."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail: list[str] = []
    for line in process.stdout:
        print(line, end="")
        tail.append(line)
        tail = tail[-40:]
    process.wait()
    if process.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command[:3])} failed with exit code {process.returncode}\n" + "".join(tail)
        )


@app.function(image=IMAGE, gpu="T4", cpu=4, timeout=12 * 60 * 60, volumes={"/vol": VOLUME})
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
    per_cell: int = 50000,
    init: str = "",
    checkpoint_every: int = 0,
) -> str:
    """One training run of scripts/train_nat.py, checkpointing into the volume.

    The first run also samples the corpus cells from HuggingFace into the volume's
    cache; every later run trains from the cache alone.
    """
    if not Path(CORPUS).is_file():
        raise RuntimeError(
            f"no corpus at {CORPUS}: upload it once with "
            "`uvx modal volume put nat-data data/antigen_receptors_sample.parquet "
            "/data/antigen_receptors_sample.parquet`"
        )
    stream([
        "python", "/repo/scripts/sample_hf_corpus.py",
        "--out", CACHE,
        "--per-cell", str(per_cell),
        "--seed", str(seed),
        "--seed-corpus", CORPUS,
    ])
    command = [
        "python", "/repo/scripts/train_nat.py",
        "--data", CACHE,
        "--epochs", str(epochs),
        "--max-sequences", str(max_sequences),
        "--batch-size", str(batch_size),
        "--device", "cuda",
        "--label-cache", LABEL_CACHE,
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
    if init:
        command += ["--init", init]
    if checkpoint_every:
        command += ["--checkpoint-every", str(checkpoint_every)]
    # Streamed, not captured: a run's loss curve should be readable while it trains.
    # The last lines still come back with a failure, since the stream above the
    # raise is what the function log keeps.
    stream(command)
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
    per_cell: int = 50000,
    init: str = "",
    checkpoint_every: int = 0,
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
        extra_flank_rate, per_cell, init, checkpoint_every,
    )
    print(
        f"spawned run {run_id} as call {call.object_id}; its results land in the volume "
        f"under /runs/{run_id}, whatever happens to this CLI. Wait for it with "
        f"--wait-call {call.object_id}"
    )
