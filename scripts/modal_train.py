"""
Modal Serverless Cloud GPU Runner for Full-Scale PhysArch-Flow Experiments & EnergyPlus Validation.
"""

from __future__ import annotations

import modal

app = modal.App("physarch-flow-research")
volume = modal.Volume.from_name("physarch-artifacts", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.5.0",
        "numpy>=1.26.0,<2.3.0",
        "scipy>=1.13.0",
        "shapely>=2.0.0",
        "networkx>=3.2",
        "einops>=0.8.0",
        "pydantic>=2.7.0",
        "datasets>=3.0.0",
        "huggingface-hub>=0.25.0",
        "pyarrow>=17.0.0",
        "matplotlib>=3.9.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("scripts", remote_path="/root/project/scripts")
    .add_local_file("pyproject.toml", remote_path="/root/project/pyproject.toml")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/artifacts": volume},
)
def train_single_mode(
    mode: str,
    dataset: str,
    max_samples: int,
    epochs: int,
    batch_size: int,
    out_dir: str,
) -> str:
    import os
    import subprocess
    import sys
    from pathlib import Path

    volume.reload()
    if (Path(out_dir) / f"ckpt_{mode}.pt").exists():
        print(f"Skipping training for {mode}; checkpoint already exists in {out_dir}")
        return mode

    os.chdir("/root/project")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/project/src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    cmd = [
        sys.executable,
        "scripts/run_benchmark.py",
        "--dataset",
        dataset,
        "--max-samples",
        str(max_samples),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        "5e-4",
        "--hidden-dim",
        "256",
        "--num-layers",
        "6",
        "--output-dir",
        out_dir,
        "--only-mode",
        mode,
        "--train-only",
    ]
    subprocess.run(cmd, env=env, check=True)
    volume.commit()
    return mode


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    volumes={"/artifacts": volume},
)
def evaluate_all_modes(
    dataset: str,
    max_samples: int,
    epochs: int,
    batch_size: int,
    out_dir: str,
) -> dict[str, object]:
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    volume.reload()
    os.chdir("/root/project")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/project/src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    cmd = [
        sys.executable,
        "scripts/run_benchmark.py",
        "--dataset",
        dataset,
        "--max-samples",
        str(max_samples),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--hidden-dim",
        "256",
        "--num-layers",
        "6",
        "--output-dir",
        out_dir,
        "--eval-only",
    ]
    subprocess.run(cmd, env=env, check=True)
    volume.commit()
    out_path = Path(out_dir)
    results = json.loads((out_path / "benchmark_results.json").read_text(encoding="utf-8"))
    return {
        "artifact_dir": out_dir,
        "results": results,
        "floorplan_png": (out_path / "floorplan_comparison.png").read_bytes(),
        "pareto_png": (out_path / "pareto_comparison.png").read_bytes(),
        "idf_text": (out_path / "physarch_sample_0.idf").read_text(encoding="utf-8"),
    }


@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/artifacts": volume},
)
def copy_base_checkpoints(src_dir: str, dst_dir: str, modes: list[str]) -> list[str]:
    import shutil
    from pathlib import Path

    volume.reload()
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for m in modes:
        p = src / f"ckpt_{m}.pt"
        if p.exists():
            shutil.copy2(p, dst / p.name)
            copied.append(m)
    volume.commit()
    return copied


@app.local_entrypoint()
def main(
    dataset: str = "resplan",
    max_samples: int = 5000,
    epochs: int = 80,
    batch_size: int = 64,
    local_out: str = "outputs/modal_resplan",
    reuse_base_subdir: str = "",
) -> None:
    import json
    from pathlib import Path

    out_dir = f"/artifacts/{dataset}_e{epochs}_n{max_samples}_v9"
    modes = ["ddpm", "unconstrained", "weighted", "no_urban", "physarch_config"]
    if reuse_base_subdir:
        copied = copy_base_checkpoints.remote(
            f"/artifacts/{reuse_base_subdir}",
            out_dir,
            ["ddpm", "unconstrained", "weighted"],
        )
        print(f"Reused invariant base checkpoints from {reuse_base_subdir}: {copied}")
        modes = [m for m in modes if m not in copied]

    # Launch all 4 training modes concurrently on 4 Modal A10G GPUs
    handles = [
        train_single_mode.spawn(m, dataset, max_samples, epochs, batch_size, out_dir)
        for m in modes
    ]
    for h in handles:
        done_mode = h.get()
        print(f"Completed remote training for mode: {done_mode}")

    payload = evaluate_all_modes.remote(dataset, max_samples, epochs, batch_size, out_dir)
    dest = Path(local_out)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "benchmark_results.json").write_text(
        json.dumps(payload["results"], indent=2), encoding="utf-8"
    )
    (dest / "floorplan_comparison.png").write_bytes(payload["floorplan_png"])
    (dest / "pareto_comparison.png").write_bytes(payload["pareto_png"])
    (dest / "physarch_sample_0.idf").write_text(payload["idf_text"], encoding="utf-8")

    print(f"Completed cloud run. Remote volume: {payload['artifact_dir']} | Local mirror: {dest.resolve()}")
    print(json.dumps(payload["results"], indent=2))
