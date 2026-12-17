"""Run the complete Gao T7 study from a standalone source bundle on the 5070."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from gao_inputs import require_digest

SUITE = Path(__file__).resolve().parent
REPO = SUITE.parents[2]
FOLDS = [f"dev{i}" for i in range(1, 8)] + ["new_final", "official"]


def launch(args):
    workspace = args.workspace.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (SUITE / "source_manifest.json").is_file():
        manifest = json.loads((SUITE / "source_manifest.json").read_text(encoding="utf-8"))
        for path, checksum in manifest["files"].items():
            require_digest(REPO / path, checksum)
    else:
        manifest = {"source_commit": "working-tree"}
    state = {"pid": os.getpid(), "start": datetime.now(timezone.utc).isoformat(), "source_commit": manifest["source_commit"],
             "python": sys.version, "stages_completed": [], "output": str(root)}
    def status(stage, **fields):
        state.update(stage=stage, updated=datetime.now(timezone.utc).isoformat(), **fields)
        temp = root / "status.json.new"
        temp.write_text(json.dumps(state, indent=2)+"\n", encoding="utf-8")
        os.replace(temp, root / "status.json")
        print(stage, flush=True)

    env = {**os.environ, "PYTHONPATH": str(REPO), "P2_DATA": str(root/"runtime"),
           "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}

    def step(stage, script, *params):
        status(stage, running=True)
        command = [sys.executable, "-u", str(SUITE/script), *map(str, params)]
        with (root/"progress.log").open("a", encoding="utf-8") as log:
            log.write(f"\n{state['updated']}  {stage}\n")
            log.flush()
            with subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as job:
                for line in job.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                if job.wait() != 0:
                    raise RuntimeError(f"{stage} exited with status {job.returncode}")
        state["stages_completed"].append(stage)

    try:
        status("preflight", running=True)
        sys.path.insert(0, str(REPO))
        import geopandas
        import joblib
        import torch
        from models.t6_router.region_experts import run_experts
        from models.t7_error_regression.model import REGRESSOR_PARAMS
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0).lower().find("5070") == -1:
            raise RuntimeError("The Windows training interpreter does not see the RTX 5070")
        state["versions"] = {name: version(name) for name in ("torch","numpy","pandas","transformers","geoclip","scikit-learn","geopandas")}
        state["gpu"] = torch.cuda.get_device_name(0)
        state["regressor_parameters"] = REGRESSOR_PARAMS
        archived = REPO / "report/experiments/2026-11-22-local-models/t7/full_official.json"
        if not archived.is_file():
            raise FileNotFoundError(archived)
        canonical = args.canonical or REPO/"data/splits/main.csv.gz"
        border = args.border or workspace/"data/local_runs/t6_aug8192/bundle_v2/ne_admin0.gpkg"
        variant512 = args.sidecar512 or SUITE/"dhlab512.npz"
        require_digest(variant512, "917ad706804f24741bc0941c381334e91ca0a6a6a3e07e26093964b2221fddf4")
        store = args.store or Path("D:/CS433-T1/aug8192")
        cache = args.cache or workspace/"data/gao_v2b/feature_caches/v2B_6dc10602ae1e0189ecc4"
        encoder = args.encoder or workspace/"data/gao_v2b/vision_encoder"
        augmented = args.augmented or store / "t1_dataset"
        variant7680 = root/"windows7680.npz"
        step("encode_7680", "gao_inputs.py", "encode", "--store", store, "--encoder", encoder,
             "--output", variant7680, "--count", 7680, "--device","cuda","--batch-size", args.batch_size)
        step("prepare", "gao_inputs.py", "prepare", "--cache", cache, "--augmented", augmented, "--sidecars",
             variant512, variant7680, "--output", root/"dataset")
        common = ["--repo",REPO,"--workspace",workspace,"--canonical",canonical,"--border",border,
                  "--data-root",root/"dataset","--output",root/"folds","--device","cuda"]
        for fold in FOLDS:
            step(f"fit_{fold}", "run_gao_t7.py", *common, "--stage","experts","--folds",fold)
        step("fit_T7_and_score", "run_gao_t7.py", *common, "--stage", "summary")
        status("completed", running=False, summary=str(root/"folds/results/summary.json"))
    except Exception:
        status("failed", running=False, failed_stage=state["stage"], error=traceback.format_exc())
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace",default=Path.cwd(),type=Path)
    cli.add_argument("--output",default=Path("D:/CS433-T1/2026-12-07-t7-gao-v2b"),type=Path)
    for option in ("encoder","cache","store","augmented","canonical","border","sidecar512"):
        cli.add_argument("--"+option,type=Path)
    cli.add_argument("--batch-size",type=int,default=16)
    launch(cli.parse_args())
