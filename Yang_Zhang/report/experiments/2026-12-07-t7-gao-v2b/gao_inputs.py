"""Re-encode the archived diffusion photos and build the Gao +8192 data view."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

ENCODER = "90db6ba336e58a1ff3ad67ead0a5c3c0c8ee31c2fd641fb303f0da8c29bde3e6"
PREPROCESSOR = "205d45875859846dc1ca211b9a19f5db72f47e953b396954ee34d48d8e95c3c6"
VISION_CONFIG = "5401222a6d75dded4f2479a92af645f1a882375ecfb3480e53d296504489f4a2"
REAL_FEATURES = "a8b7d78ab386ec95ddb2e94c97063ca8250f4017f694be6645b27e9f48bb9ca5"
REAL_IDS = "1c2160186b427ee98cd630fde69652e0373a93b06c650d26d1b51f905ce9a40b"
DATASET_FILES = {
    "features/clip_vitl14_ids.npy": "cadbcea3f78de4c04c31c3ee08d0d4e43f3b497f17de19d2288f44d26a34a985",
    "meta/smapshot.parquet": "ca51dd23bcb61268e9da2cdcbb467df4d22c5b42eb7dc703e25aa5b3117e0ca7",
    "geo/grid_1km.npy": "e851e30246445e062d4f768194a3cf690a01ad1dd20a74f007e9906d5df78489",
    "splits/main.csv.gz": "33f0cc36302c5fb2b73cbb5565b7b0706662307a296e60d220303a55c66c2df2",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require_digest(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input digest mismatch: {path}")


def ordered_variant_features(expected_ids, inputs):
    ids = np.concatenate([item[0] for item in inputs])
    features = np.concatenate([item[1] for item in inputs])
    if (ids.dtype.kind != "i" or any(ids >= 0) or len(np.unique(ids)) != len(ids)
            or not np.array_equal(np.sort(expected_ids), np.sort(ids))
            or features.shape != (len(ids), 768) or features.dtype != np.float16
            or not np.isfinite(features).all()):
        raise ValueError("Diffusion feature IDs or values do not match the canonical augmented dataset")
    order = np.argsort(ids)
    return features[order[np.searchsorted(ids[order], expected_ids)]]


def load_rows(store, expected_count):
    name = {512: "synthetic.sqlite", 7680: "records.sqlite"}[expected_count]
    with sqlite3.connect((store / name).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        rows = conn.execute(
            "SELECT synthetic_id,parent_id,image_path,image_sha256 FROM samples "
            "WHERE status='accepted' AND parent_split='train' AND is_synthetic=1 AND is_diffusion=1 "
            "ORDER BY parent_id"
        ).fetchall()
    if len(rows) != expected_count or len({r[0] for r in rows}) != expected_count:
        raise ValueError(f"Expected {expected_count} different accepted training variants in {store}")
    for negative_id, parent, relative, checksum in rows:
        path = (store / relative).resolve()
        if negative_id != -parent or parent <= 0 or not path.is_relative_to(store.resolve()):
            raise ValueError(f"Invalid diffusion record for {parent}")
        require_digest(path, checksum)
    return rows


def encode(store, encoder, output, *, count, device, batch_size):
    rows = load_rows(store, count)
    for name, checksum in (("config.json", VISION_CONFIG), ("preprocessor_config.json", PREPROCESSOR),
                           ("model.safetensors", ENCODER)):
        require_digest(encoder / name, checksum)
    ids = np.asarray([r[0] for r in rows], dtype=np.int64)
    hashes = np.asarray([r[3] for r in rows])
    if output.exists():
        with np.load(output, allow_pickle=False) as saved:
            if (saved["encoder"].item() != ENCODER or not np.array_equal(ids, saved["ids"])
                    or not np.array_equal(hashes, saved["image_sha256"])):
                raise ValueError(f"Existing sidecar uses different input data: {output}")
            ordered_variant_features(ids, [(saved["ids"], saved["features"])])
        return
    from PIL import Image
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    torch.set_num_threads(4)
    model, info = CLIPVisionModelWithProjection.from_pretrained(
        str(encoder), local_files_only=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Encoder checkpoint mismatch: {info}")
    model.to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(str(encoder), local_files_only=True)
    features = np.empty((count, 768), dtype=np.float16)
    with torch.inference_mode():
        for start in range(0, count, batch_size):
            paths = [store / r[2] for r in rows[start:start + batch_size]]
            images = []
            for file in paths:
                with Image.open(file) as im:
                    images.append(im.convert("RGB"))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            vectors = model(pixel_values=pixels).image_embeds.float().cpu().numpy()
            features[start:start+len(paths)] = vectors
            if start == 0 or start // batch_size % 32 == 0:
                print(f"Encoded {start + len(paths)}/{count} verified diffusion images", flush=True)
    if not np.isfinite(features).all() or (np.linalg.norm(features.astype(np.float32), axis=1) == 0).any():
        raise ValueError("Nonfinite/zero output from Gao vision encoder")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "encoded.npz"
        np.savez(staged, ids=ids, features=features, image_sha256=hashes, encoder=ENCODER, device=device)
        staged.replace(output)
    print(f"Verified and saved {count} synthetic rows, sha256={sha(output)}", flush=True)


def prepare(cache, augmented, sidecars, output):
    for name, checksum in DATASET_FILES.items():
        require_digest(augmented / name, checksum)
    require_digest(cache / "features.npy", REAL_FEATURES)
    require_digest(cache / "ids.npy", REAL_IDS)
    provenance = {"encoder": ENCODER, "real_features": REAL_FEATURES, "real_ids": REAL_IDS,
                  "source_dataset": DATASET_FILES, "variant_sidecars": [sha(path) for path in sidecars]}
    if output.exists():
        receipt = json.loads((output / "cache_receipt.json").read_text())
        if receipt["inputs"] != provenance:
            raise ValueError("Refusing to reuse an existing data view with different input fingerprints")
        for name, checksum in receipt["files"].items():
            require_digest(output / name, checksum)
        return
    old = np.load(augmented / "features/clip_vitl14_ids.npy")
    real = np.load(cache / "ids.npy", allow_pickle=False)
    if len(real) != 269846 or not np.array_equal(old[np.isin(old, real)], real):
        raise ValueError("Real IDs differ from official feature cache order")
    variants = old[old < 0]
    if len(variants) != 8192 or not np.isin(-variants, real).all():
        raise ValueError("Expected the original 8192 parents in Gao's cache")
    encoded = []
    for path, count in zip(sidecars, (512, 7680), strict=True):
        with np.load(path, allow_pickle=False) as saved:
            if saved["encoder"].item() != ENCODER or len(saved["ids"]) != count:
                raise ValueError(f"Unexpected encoder or sample count in {path}")
            encoded.append((saved["ids"], saved["features"]))
    joined = ordered_variant_features(variants, encoded)
    source = np.load(cache / "features.npy", mmap_mode="r", allow_pickle=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        for name in DATASET_FILES:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            if not name.startswith("features/"):
                shutil.copyfile(augmented / name, stage / name)
        np.save(stage / "features/clip_vitl14_ids.npy", np.concatenate((real, variants)))
        fp = "features/clip_vitl14.npy"
        dest = np.lib.format.open_memmap(stage / fp, mode="w+", dtype=np.float16, shape=(len(real)+len(variants),768))
        for start in range(0, len(real), 4096):
            end = min(start+4096,len(real))
            dest[start:end] = source[start:end]
        dest[len(real):] = joined
        dest.flush()
        del dest
        receipt = {"inputs": provenance, "n_real": len(real), "n_variants": len(variants),
                   "files": {name: sha(stage / name) for name in [*DATASET_FILES, fp]}}
        (stage / "cache_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
        os.rename(stage,output)
    print(f"Ready: {output} with {len(real)} real and {len(variants)} re-encoded diffusion rows", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    enc = sub.add_parser("encode")
    for key in ("store","encoder","output"):
        enc.add_argument("--"+key,type=Path,required=True)
    enc.add_argument("--count",type=int,choices=(512,7680),required=True)
    enc.add_argument("--device",default="cuda")
    enc.add_argument("--batch-size",type=int,default=16)
    prep=sub.add_parser("prepare")
    for key in ("cache","augmented","output"):
        prep.add_argument("--"+key,type=Path,required=True)
    prep.add_argument("--sidecars",type=Path,nargs=2,required=True,metavar=("OLD_512","NEW_7680"))
    params=vars(cli.parse_args()); action=params.pop("action")
    (encode if action=="encode" else prepare)(**params)
