"""Refit Gao's hierarchical B_tune2 on the photo-random split; export frozen CLIP image features."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


BASE_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
SEED = 42


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def id_hash(ids):
    return sha256(np.sort(np.asarray(ids, dtype="<i8")).tobytes()).hexdigest()


def atomic_json(path, payload):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_checkpoint(path, payload):
    temp = path.with_suffix(".pt.part")
    torch.save(payload, temp)
    temp.replace(path)


def available_rows(split_csv, availability):
    splits = pd.read_csv(split_csv, usecols=["id", "split"])
    real = splits.loc[splits.id.gt(0)].copy()
    if not real.split.isin(["train", "val", "test_in"]).all():
        raise ValueError("Unexpected positive ID role in photo-random split")
    status = pd.read_csv(availability, usecols=["id", "split", "status", "path"])
    if (real.id.duplicated().any() or status.id.duplicated().any()
            or set(real.id) != set(status.id)):
        raise ValueError("Availability must cover exactly the real split IDs once")
    full = real.merge(status, on="id", validate="one_to_one", suffixes=("", "_audit"))
    if not full.split.equals(full.split_audit):
        raise ValueError("Availability role differs from split")
    good = full.status.isin(["shared", "private"])
    if not full.path.notna().eq(good).all():
        raise ValueError("Only verified raw photos may have an image path")
    return full.loc[good, ["id", "split", "path"]].sort_values("id").reset_index(drop=True)


def build_layout(xy, canton, train):
    """Fit nested k-means canton cells and medoids using unique training camera sites."""
    from scipy.spatial.distance import cdist
    from sklearn.cluster import KMeans

    centers, children = [], []
    labels = np.full(len(xy), -1, dtype=np.int64)
    names = sorted(set(canton[train]))
    if not names:
        raise ValueError("No training cantons")

    def grow(sites, indices):
        if len(sites) >= 400:
            km = KMeans(n_clusters=2, n_init=5, random_state=SEED).fit(sites)
            groups = [sites[km.labels_ == i] for i in range(2)]
            original = np.linalg.norm(sites - sites.mean(axis=0), axis=1).mean()
            refined = np.linalg.norm(sites - km.cluster_centers_[km.labels_], axis=1).mean()
            if min(map(len, groups)) >= 200 and original - refined >= 500:
                branch = cdist(xy[indices], km.cluster_centers_).argmin(axis=1)
                for i, group in enumerate(groups):
                    grow(group, indices[branch == i])
                return
        costs = np.concatenate([cdist(sites[i:i + 128], sites).sum(axis=1)
                                for i in range(0, len(sites), 128)])
        labels[indices] = len(centers)
        centers.append(sites[costs.argmin()])

    for name in names:
        mask = canton == name
        sites = xy[train & mask]
        _, unique = np.unique(np.floor(sites / 100), axis=0, return_index=True)
        begin = len(centers)
        grow(sites[unique], np.flatnonzero(mask))
        children.append(len(centers) - begin)
    return labels, np.stack(centers), names, children


def training_geography(rows, args):
    import geopandas as gpd
    from pyproj import Transformer

    meta = pd.read_parquet(args.metadata, columns=["id", "latitude", "longitude"])
    subset = rows.loc[rows.split.isin(["train", "val"])].merge(meta, on="id", how="left",
                                                               validate="one_to_one")
    if not np.isfinite(subset[["latitude", "longitude"]]).all().all():
        raise ValueError("Missing training or validation camera coordinates")
    projector = Transformer.from_crs(4326, 2056, always_xy=True)
    xy = np.column_stack(projector.transform(subset.longitude, subset.latitude))
    areas = gpd.read_file(args.cantons)[["name", "geometry"]].to_crs(2056)
    points = gpd.GeoDataFrame(subset[["id"]].copy(), geometry=gpd.points_from_xy(*xy.T), crs=2056)
    joined = points.sjoin(areas, how="left", predicate="within")
    if not joined.index.is_unique:
        raise ValueError("Ambiguous canton boundaries in training layout")
    canton = joined.name.reindex(subset.index).copy()
    train = subset.split.eq("train").to_numpy()
    # The new pool includes a 5-km band just across the national border.
    missing_train = train & canton.isna().to_numpy()
    if missing_train.any():
        nearest = points.loc[missing_train].sjoin_nearest(areas, how="left", distance_col="metres")
        nearest = nearest.sort_values(["metres", "name"]).loc[lambda x: ~x.index.duplicated()]
        canton.loc[missing_train] = nearest.name.reindex(canton[missing_train].index)
    if canton.loc[train].isna().any():
        raise ValueError("No training canton for a camera site")
    labels, centers, names, children = build_layout(xy, canton.fillna("").to_numpy(), train)
    return subset, xy, labels, centers, names, children, int(missing_train.sum())


class Photos(Dataset):
    def __init__(self, paths, order):
        self.paths, self.order = paths, order

    def __len__(self):
        return len(self.order)

    def __getitem__(self, j):
        index = int(self.order[j])
        with Image.open(self.paths[index]) as image:
            return image.convert("RGB"), index


def collate(batch, processor):
    images, indices = zip(*batch)
    x = processor(images=list(images), return_tensors="pt").pixel_values
    return x, np.asarray(indices, dtype=np.int64)


def loader(paths, indices, processor, args):
    return DataLoader(Photos(paths, indices), batch_size=args.microbatch_size,
                      num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
                      collate_fn=partial(collate, processor=processor))


class Locator(nn.Module):
    def __init__(self, encoder, children):
        super().__init__()
        self.encoder = encoder
        encoder.requires_grad_(False)
        for block in encoder.vision_model.encoder.layers[-2:]:
            block.requires_grad_(True)
        self.trunk = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 256), nn.ReLU())
        self.cell = nn.Linear(256, sum(children))
        self.canton = nn.Linear(256, len(children))
        self.children_per_canton = children

    def forward(self, x):
        h = self.trunk(self.encoder(pixel_values=x).image_embeds)
        state = F.log_softmax(self.canton(h).float(), dim=1)
        cells = self.cell(h).float().split(self.children_per_canton, dim=1)
        return torch.cat([F.log_softmax(part, dim=1) + state[:, i:i + 1]
                          for i, part in enumerate(cells)], dim=1)


def trainable_state(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def restore(model, weights):
    expected = {k for k, v in model.named_parameters() if v.requires_grad}
    if set(weights) != expected:
        raise ValueError("Checkpoint parameter set differs from trainable parameters")
    model.load_state_dict(weights, strict=False)


def load_pretrained_vision(model_path):
    """Text-only weights in a full CLIP snapshot are unused; every vision weight is required."""
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    # Full CLIP snapshots store projection_dim on the *joint* config; older
    # vision sub-configs may omit it, silently falling back to 512.
    raw = json.loads((Path(model_path)/"config.json").read_text())
    config = CLIPVisionConfig.from_pretrained(model_path, local_files_only=True)
    if raw.get("model_type") == "clip":
        config.projection_dim = int(raw["projection_dim"])
    if config.projection_dim != 768:
        raise ValueError("T5 requires 768-D public CLIP visual projection")
    encoder, info = CLIPVisionModelWithProjection.from_pretrained(
        model_path, config=config, local_files_only=True, output_loading_info=True)
    load_errors = {key: sorted(map(str, info.get(key, [])))
                   for key in ("missing_keys", "mismatched_keys", "error_msgs") if info.get(key)}
    if load_errors:
        raise ValueError(f"Incomplete pretrained CLIP vision/projection load: {load_errors}")
    print(f"Loaded {len(encoder.state_dict())} CLIP vision/projection tensors from {model_path}; "
          "no missing or mismatched parameters", flush=True)
    return encoder


def precision(args):
    dtype = torch.float16 if args.fp16 else torch.bfloat16
    return torch.autocast("cuda", dtype=dtype, enabled=args.fp16 or args.bf16)


@torch.inference_mode()
def validation(model, paths, indices, xy, centers, processor, args):
    model.eval()
    errors = []
    for x, rows in loader(paths, indices, processor, args):
        pred = model(x.to(args.device, non_blocking=True)).argmax(1).cpu().numpy()
        errors.extend(np.linalg.norm(centers[pred] - xy[rows], axis=1) / 1000)
    return float(np.median(errors))


def run_training(rows, args, common):
    from sklearn import config_context
    from threadpoolctl import threadpool_limits
    from transformers import CLIPImageProcessor

    with threadpool_limits(limits=2), config_context():
        sub, xy, labels, centers, names, children, border = training_geography(rows, args)
    paths = sub.path.to_numpy()
    train = np.flatnonzero(sub.split.eq("train"))
    val = np.flatnonzero(sub.split.eq("val"))
    if not len(train) or not len(val) or (labels[train] < 0).any():
        raise ValueError("Every training photo must have a camera cell; validation cannot be empty")
    layout = sha256(np.asarray(centers, dtype="<f8").tobytes() +
                    np.asarray(labels[train], dtype="<i8").tobytes()).hexdigest()
    spec = dict(common, base_revision=BASE_REVISION, seed=SEED, batch_size=args.batch_size,
                microbatch_size=args.microbatch_size, train_precision=(
                    "float16" if args.fp16 else "bfloat16" if args.bf16 else "float32"),
                validation_precision="float32", extraction_precision="float32", epochs=args.epochs,
                lr_head=3e-4, lr_vision=1e-5, cantons=names, children=children, layout=layout,
                border_train_nearest_canton=border)
    run = args.run_dir
    if (run/"config.json").exists() and json.loads((run/"config.json").read_text()) != spec:
        raise ValueError("Refusing to resume a different photo split, layout or training configuration")
    atomic_json(run/"config.json", spec)
    print(f"train={len(train)} validation={len(val)} cantons={len(names)} "
          f"cells={len(centers)} border_train_nearest_canton={border}", flush=True)
    torch.manual_seed(SEED)
    processor = CLIPImageProcessor.from_pretrained(args.base_snapshot, local_files_only=True)
    encoder = load_pretrained_vision(args.base_snapshot)
    model = Locator(encoder, children).to(args.device)
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in named if p.requires_grad and not n.startswith("encoder.")], "lr": 3e-4},
        {"params": [p for n, p in named if p.requires_grad and n.startswith("encoder.")], "lr": 1e-5},
    ])
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    last, best_file = run/"last.pt", run/"best.pt"
    epoch, cursor, total_loss, best, history = 0, 0, 0., float("inf"), []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["config"] != spec:
            raise ValueError("Resume checkpoint does not match run configuration")
        restore(model, saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        epoch, cursor, total_loss, best, history = [saved[k] for k in
                                                   ("epoch","cursor","total_loss","best","history")]
        torch.set_rng_state(saved["torch_rng"])
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
        del saved
    def save():
        payload = dict(weights=trainable_state(model), optimizer=optimizer.state_dict(),
                       epoch=epoch, cursor=cursor, total_loss=total_loss, best=best, history=history, scaler=scaler.state_dict(),
                       config=spec, torch_rng=torch.get_rng_state())
        if args.device.startswith("cuda"):
            payload["cuda_rng"] = torch.cuda.get_rng_state(args.device)
        atomic_checkpoint(last, payload)

    while epoch < args.epochs:
        started = time.monotonic()
        previous_cursor = cursor
        order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + epoch)).numpy()]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        group_start = cursor
        for x, idx in loader(paths, order[cursor:], processor, args):
            size = min(args.batch_size, len(train) - group_start)
            with precision(args):
                joint = model(x.to(args.device, non_blocking=True))
                loss = F.nll_loss(joint, torch.as_tensor(labels[idx], device=args.device), reduction="sum")
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss is not finite")
            scaler.scale(loss / size).backward()
            total_loss += float(loss.detach())
            cursor += len(idx)
            if cursor - group_start != size:
                continue
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            group_start = cursor
            step = (cursor + args.batch_size - 1) // args.batch_size
            if step == 1 or step % 100 == 0:
                speed = (cursor - previous_cursor) / max(time.monotonic() - started, .001)
                print(f"epoch={epoch+1}/{args.epochs} train={cursor}/{len(train)} "
                      f"loss={total_loss/cursor:.4f} photos_per_second={speed:.1f}", flush=True)
            if step == 1 or step % args.checkpoint_steps == 0:
                save()
        metric = validation(model, paths, val, xy, centers, processor, args)
        if not np.isfinite(metric):
            raise FloatingPointError("Validation median is not finite")
        history.append(dict(epoch=epoch+1, train_loss=total_loss / len(train),
                            validation_median_lv95_km=metric, validation_photos=len(val)))
        if metric < best:
            best = metric
            atomic_checkpoint(best_file, dict(weights=trainable_state(model), epoch=epoch+1,
                                              validation_median_lv95_km=metric, config=spec))
        epoch += 1
        cursor, total_loss = 0, 0.
        save()
        atomic_json(run/"history.json", history)
        print(f"epoch={epoch}/{args.epochs} validation_median_lv95_km={metric:.3f}", flush=True)
    selected = torch.load(best_file, map_location="cpu", weights_only=True)
    restore(model, selected["weights"])
    output = run/"encoder"
    model.encoder.cpu().save_pretrained(output, safe_serialization=True, max_shard_size="4GB")
    processor.save_pretrained(output)
    weights = output/"model.safetensors"
    atomic_json(run/"encoder_receipt.json", dict(common, encoder_sha256=file_hash(weights),
                best_epoch=selected["epoch"], validation_median_lv95_km=selected["validation_median_lv95_km"],
                base_revision=BASE_REVISION, train_precision=spec["train_precision"],
                validation_precision="float32", extraction_precision="float32", feature_source="new_grouped_split_CLIP_B_tune2"))


def install_input(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.resolve() != source.resolve() and file_hash(target) != file_hash(source):
            raise ValueError(f"Existing data input differs: {target}")
        return
    temp = target.with_name(target.name + ".part")
    shutil.copyfile(source, temp)
    temp.replace(target)


@torch.inference_mode()
def extract(rows, args, common):
    from transformers import CLIPImageProcessor

    model_dir = args.run_dir/"encoder"
    info = json.loads((args.run_dir/"encoder_receipt.json").read_text())
    if any(info.get(k) != v for k, v in common.items()):
        raise ValueError("Encoder was not fitted/selected on these available train/validation rows")
    if file_hash(model_dir/"model.safetensors") != info["encoder_sha256"]:
        raise ValueError("Encoder checksum differs from training receipt")
    target = args.data_root/"features"
    target.mkdir(parents=True, exist_ok=True)
    install_input(args.metadata, args.data_root/"meta/smapshot.parquet")
    if args.grid_source is not None:
        install_input(args.grid_source, args.data_root/"geo/grid_1km.npy")
    elif not (args.data_root/"geo/grid_1km.npy").is_file():
        raise ValueError("Supply --grid-source or place approved grid under data-root/geo")
    features, ids_out = target/"clip_vitl14.npy", target/"clip_vitl14_ids.npy"
    receipt = target/"refit_receipt.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if (any(old.get(k) != v for k, v in info.items()) or file_hash(features) != old["features_sha256"]
                or file_hash(ids_out) != old["feature_ids_sha256"]):
            raise ValueError("Existing feature cache was produced by a different run")
        print(f"Already complete: {receipt}", flush=True)
        return
    model = load_pretrained_vision(model_dir).eval().to(args.device)
    processor = CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True)
    ids = rows.id.to_numpy(dtype=np.int64)
    temp = features.with_name("clip_vitl14.part.npy")
    # An interrupted cache has no completion receipt and is regenerated atomically.
    matrix = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float16, shape=(len(rows),768))
    done = 0
    for x, idx in loader(rows.path.to_numpy(), np.arange(len(rows)), processor, args):
        # Match the archived v2B cache: raw projected image embedding, no L2-normalization.
        feat = model(pixel_values=x.to(args.device, non_blocking=True)).image_embeds
        values = feat.float().cpu().numpy().astype(np.float16)
        if values.shape != (len(idx),768) or not np.isfinite(values).all():
            raise ValueError("Malformed refit image features")
        matrix[idx] = values
        done += len(idx)
        if done // 4096 != (done-len(idx)) // 4096:
            print(f"extract={done}/{len(rows)}", flush=True)
    matrix.flush()
    del matrix
    temp.replace(features)
    staged_ids = target/"clip_vitl14_ids.part.npy"
    np.save(staged_ids, ids, allow_pickle=False)
    staged_ids.replace(ids_out)
    counts = {str(k):int(v) for k,v in rows.split.value_counts().items()}
    atomic_json(receipt, dict(info, features_sha256=file_hash(features), feature_ids_sha256=file_hash(ids_out),
                             n_real=len(ids), n_variants=0, shape=[len(ids),768], by_split=counts,
                             dtype="float16", normalized=False))
    print(f"Complete: {receipt}", flush=True)


def main():
    from filelock import FileLock

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("split-csv","availability","metadata","cantons","base-snapshot","data-root","run-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--grid-source", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--microbatch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--checkpoint-steps", type=int, default=500)
    amp = p.add_mutually_exclusive_group()
    amp.add_argument("--bf16", action="store_true", help="Use bfloat16 training on supported GPUs.")
    amp.add_argument("--fp16", action="store_true", help="Use float16 training with dynamic gradient scaling.")
    p.add_argument("--stage", choices=("train","extract","all"), default="all")
    args = p.parse_args()
    if (min(args.batch_size, args.microbatch_size, args.epochs, args.checkpoint_steps) < 1
            or args.batch_size % args.microbatch_size or args.workers < 0):
        p.error("Batch size must be a positive multiple of microbatch size; invalid training configuration.")
    if args.fp16 and not args.device.startswith("cuda"):
        p.error("FP16 training requires CUDA.")
    if args.bf16 and (not args.device.startswith("cuda") or not torch.cuda.is_bf16_supported()):
        p.error("BF16 requires a CUDA GPU with bfloat16 support.")
    if args.base_snapshot.resolve().name != BASE_REVISION:
        p.error(f"Use the public openai/clip-vit-large-patch14 snapshot at revision {BASE_REVISION}.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.run_dir/"training.lock"), timeout=0):
        rows = available_rows(args.split_csv, args.availability)
        # A pinned audit supplies identical training and validation sets even when more JPEGs arrive later.
        common = dict(split_sha256=file_hash(args.split_csv), availability_sha256=file_hash(args.availability),
                      fit_train_ids_sha256=id_hash(rows.loc[rows.split.eq("train"),"id"]),
                      validation_ids_sha256=id_hash(rows.loc[rows.split.eq("val"),"id"]),
                      metadata_sha256=file_hash(args.metadata), cantons_sha256=file_hash(args.cantons))
        if args.stage in ("all", "train"):
            run_training(rows, args, common)
        if args.stage in ("all", "extract"):
            extract(rows, args, common)


if __name__ == "__main__":
    main()
