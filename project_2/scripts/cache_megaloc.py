#!/usr/bin/env python3
"""Extract frozen MegaLoc descriptors (8448-d) for non-nadir images (resumable via shards)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as tfm
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.paths import FEATS
from scripts.download_images import img_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "val", "test_in", "test_city", "test_region"]
NAME = "megaloc"
MEGALOC_DIR = Path(os.environ.get("HF_HOME", "/rcp-scratch/students/yijliu/hf_cache")) / "repos" / "MegaLoc"
TRANSFORM = tfm.Compose([
    tfm.ToTensor(),
    tfm.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    tfm.Resize(size=[322, 322], antialias=True),
])


class Images(Dataset):
    def __init__(self, ids):
        self.ids = np.asarray(ids, dtype=np.int64)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return int(self.ids[i]), TRANSFORM(Image.open(img_path(self.ids[i])).convert("RGB"))


def load_megaloc():
    """Build MegaLoc from a local clone; Python HTTPS to GitHub/HF times out on this host."""
    sys.path.insert(0, str(MEGALOC_DIR))
    from megaloc_model import MegaLoc
    from safetensors.torch import load_file

    model = MegaLoc()
    model.load_state_dict(load_file(MEGALOC_DIR / "model.safetensors"))
    return model


def target_ids() -> np.ndarray:
    splits = pd.read_csv(PROJECT_ROOT / "data/splits/main.csv.gz", usecols=["id", "split"])
    clip_ids = set(np.load(FEATS / "clip_vitl14_ids.npy").tolist())
    ids = splits.id[splits.split.isin(SPLITS)].to_numpy()
    return np.array([i for i in ids if int(i) in clip_ids], dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=20000)
    parser.add_argument("--limit", type=int, default=0, help="smoke test on the first N images")
    args = parser.parse_args()

    ids = target_ids()
    if args.limit:
        ids = ids[: args.limit]
    shard_root = FEATS / (f"{NAME}_smoke_shards" if args.limit else f"{NAME}_shards")
    shard_root.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids):,} images, {len(range(0, len(ids), args.shard_size))} shards", flush=True)

    model = load_megaloc().cuda().eval()
    for k, start in enumerate(range(0, len(ids), args.shard_size)):
        feat_path, id_path = shard_root / f"shard_{k:05d}.npy", shard_root / f"shard_{k:05d}_ids.npy"
        if feat_path.is_file() and id_path.is_file():
            continue
        loader = DataLoader(Images(ids[start : start + args.shard_size]), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=True)
        feats, got = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for batch_ids, x in loader:
                desc = torch.nn.functional.normalize(model(x.cuda(non_blocking=True)).float(), dim=1)
                feats.append(desc.cpu().numpy().astype(np.float16))
                got.append(batch_ids.numpy())
        np.save(feat_path, np.concatenate(feats))
        np.save(id_path, np.concatenate(got))
        print(f"shard {k} done ({start + len(np.concatenate(got)):,}/{len(ids):,})", flush=True)

    feats = np.concatenate([np.load(p) for p in sorted(shard_root.glob("shard_?????.npy"))])
    out_ids = np.concatenate([np.load(p) for p in sorted(shard_root.glob("shard_*_ids.npy"))])
    if not np.isfinite(feats.astype(np.float32)).all():
        raise ValueError("non-finite descriptors")
    stem = f"{NAME}_smoke" if args.limit else NAME
    np.save(FEATS / f"{stem}.npy", feats)
    np.save(FEATS / f"{stem}_ids.npy", out_ids)
    (FEATS / f"{stem}_meta.json").write_text(json.dumps(
        {"model": "gmberton/MegaLoc", "dim": int(feats.shape[1]), "n": int(len(out_ids)),
         "resize": [322, 322], "dtype": "float16", "splits": SPLITS}, indent=2))
    print(f"wrote {FEATS / f'{stem}.npy'} {feats.shape}", flush=True)


if __name__ == "__main__":
    main()
