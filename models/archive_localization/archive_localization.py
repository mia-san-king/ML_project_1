"""Station pooling, catalog interpolation and GeoCLIP frame ablation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CATALOG_PATTERN = r"^(.*?)([0-9]{1,12})([A-Z\-_/ ]*)$"
CLIP_MEAN = np.array([.48145466, .4578275, .40821073], np.float32)[:, None, None]
CLIP_STD = np.array([.26862954, .26130258, .27577711], np.float32)[:, None, None]


def station_keys(data):
    """A split-local station group key, missing for ineligible photos."""
    title = data.title.astype("string").str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    date = data.date_shot_min.astype("string").str[:10]
    valid = (
        data.collection_id.eq(12)
        & data.view_type.eq("terrestrial")
        & date.eq(data.date_shot_max.astype("string").str[:10])
        & title.str.contains(r"\bstation:\s*\S", na=False)
    )
    return (title + "|" + date).where(valid)


def pool_stations(metadata, ids, scores, candidate_xy, kind):
    """Pool a common candidate axis for every eligible station/date group."""
    indexed = metadata.set_index("id")
    if not indexed.index.is_unique or not pd.Index(ids).is_unique:
        raise ValueError("Metadata and score rows must each have unique photo IDs.")
    data = indexed.loc[ids].reset_index()
    keys = station_keys(data)
    if scores.shape != (len(data), len(candidate_xy)) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and match the query and candidate axes.")
    if kind == "probability" and (np.any(scores < 0) or not np.allclose(scores.sum(1), 1)):
        raise ValueError("Probability rows must be nonnegative and sum to one.")
    data["station"] = keys
    individual = scores.argmax(axis=1)
    output = []
    rng = np.random.default_rng(39025)
    for split, split_rows in data.loc[keys.notna()].sort_values("id").groupby("split"):
        groups = [g.index.to_numpy() for _, g in split_rows.groupby("station", sort=False) if len(g) >= 2]
        if not groups:
            continue
        eligible = split_rows.index[split_rows.station.isin([data.station[i[0]] for i in groups])]
        shuffled = pd.Series(rng.permutation(eligible), index=eligible)
        for indices in groups:
            values = scores[indices]
            results = {
                "individual": individual[indices],
                "station_mean": values.mean(0).argmax(),
                "shuffled_mean": scores[shuffled.loc[indices]].mean(0).argmax(),
            }
            if kind == "probability":
                results["station_mean_log_probability"] = np.log(values.clip(1e-30)).mean(0).argmax()
            for method, prediction in results.items():
                xy = np.broadcast_to(candidate_xy[prediction], (len(indices), 2))
                output.append(pd.DataFrame({
                    "id": data.id.loc[indices], "split": split,
                    "station": data.station.loc[indices], "method": method,
                    "pred_x": xy[:, 0], "pred_y": xy[:, 1],
                }))
    columns = ["id", "split", "station", "method", "pred_x", "pred_y"]
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=columns)


def parse_catalog(rows):
    rows = rows.copy()
    parts = rows.original_id.astype("string").str.strip().str.upper().str.extract(CATALOG_PATTERN)
    rows["series"] = rows.collection_id.astype("string") + "|" + parts[0] + "|" + parts[2]
    rows["number"] = pd.to_numeric(parts[1], errors="coerce")
    return rows.dropna(subset=["series", "number"])


def interpolate_catalog(anchors, queries, rules=None):
    """Return bracketing estimates without accessing query coordinates."""
    anchors = parse_catalog(anchors)
    anchors = anchors.loc[np.isfinite(anchors[["x", "y"]]).all(axis=1)]
    anchors = anchors.drop_duplicates(["series", "number"], keep=False)
    by_series = {
        key: frame.sort_values("number")
        for key, frame in anchors.groupby("series", sort=False)
    }
    output = []
    rng = np.random.default_rng(31025)
    for series, group in parse_catalog(queries).groupby("series", sort=False):
        reference = by_series.get(series)
        if reference is None or len(reference) < 2:
            continue
        numbers = reference.number.to_numpy(dtype=float)
        query_numbers = group.number.to_numpy(dtype=float)
        insertion = np.searchsorted(numbers, query_numbers)
        valid = (insertion > 0) & (insertion < len(numbers))
        valid &= numbers[np.minimum(insertion, len(numbers) - 1)] != query_numbers
        if not valid.any():
            continue
        group = group.iloc[valid].copy()
        right = insertion[valid]
        left = right - 1
        xy = reference[["x", "y"]].to_numpy(dtype=float)
        left_gap = query_numbers[valid] - numbers[left]
        right_gap = numbers[right] - query_numbers[valid]
        fraction = (left_gap / (left_gap + right_gap))[:, None]
        predicted = xy[left] + fraction * (xy[right] - xy[left])
        nearest = xy[np.where(left_gap <= right_gap, left, right)]
        shuffled = xy[rng.permutation(len(xy))]
        shuffled = shuffled[left] + fraction * (shuffled[right] - shuffled[left])
        group[["pred_x", "pred_y"]] = predicted
        group[["nearest_x", "nearest_y"]] = nearest
        group[["shuffled_x", "shuffled_y"]] = shuffled
        group["catalog_gap"] = np.maximum(left_gap, right_gap)
        group["anchor_km"] = np.linalg.norm(xy[right] - xy[left], axis=1) / 1000

        outer_left = np.maximum(left - 1, 0)
        outer_right = np.minimum(right + 1, len(xy) - 1)
        left_velocity = (xy[left] - xy[outer_left]) / np.maximum(numbers[left] - numbers[outer_left], 1)[:, None]
        right_velocity = (xy[outer_right] - xy[right]) / np.maximum(numbers[outer_right] - numbers[right], 1)[:, None]
        left_position = xy[left] + left_velocity * left_gap[:, None]
        right_position = xy[right] - right_velocity * right_gap[:, None]
        spread = np.maximum(
            np.linalg.norm(left_position - predicted, axis=1),
            np.linalg.norm(right_position - predicted, axis=1),
        ) / 1000
        group["trajectory_km"] = np.where((outer_left < left) & (outer_right > right), spread, np.nan)
        output.append(group.drop(columns="number"))

    fields = ["series", "pred_x", "pred_y", "nearest_x", "nearest_y", "shuffled_x", "shuffled_y",
              "catalog_gap", "anchor_km", "trajectory_km"]
    if not output:
        return queries.iloc[:0].reindex(columns=[*queries.columns, *fields])
    result = pd.concat(output, ignore_index=True)
    if rules is not None:
        rules = rules.rename(columns={"collection": "collection_id", "view": "view_type"})
        merged = result.merge(rules, on=["collection_id", "view_type"], suffixes=("", "_limit"),
                              validate="many_to_one")
        keep = merged.catalog_gap.le(merged.catalog_gap_limit) & merged.anchor_km.le(merged.anchor_km_limit)
        keep &= merged.trajectory_km_limit.isna() | merged.trajectory_km.le(merged.trajectory_km_limit)
        result = merged.loc[keep, result.columns]
    return result


def frame_masks(pixels):
    from scipy.ndimage import binary_dilation

    gray = (pixels * CLIP_STD + CLIP_MEAN).mean(1)
    y, x = np.indices((224, 224))
    edge = np.minimum.reduce([x, y, 223 - x, 223 - y])
    persistent = ((gray < .22).mean(0) > .75) & (edge < 35)
    mask = binary_dilation(persistent, iterations=2)
    return mask, interior_control_mask(mask)


def interior_control_mask(mask):
    y, x = np.where(mask)
    if not 50 <= len(y) <= 3500:
        raise ValueError("Frame mask must contain between 50 and 3,500 pixels.")
    ty = np.where(y < 28, y + 39, np.where(y > 195, y - 39, y))
    tx = np.where(x < 28, x + 39, np.where(x > 195, x - 39, x))
    control = np.zeros_like(mask)
    control[ty, tx] = True
    if control.sum() != mask.sum() or (control & mask).any() or np.any(
        np.minimum.reduce([tx, ty, 223 - tx, 223 - ty]) < 28
    ):
        raise ValueError("Could not construct a disjoint equal-area interior control.")
    return control


def frame_ablation(train, queries, grid, model, device, *, saved_mask=None, batch_size=32):
    import cv2
    import torch
    from PIL import Image
    from torch.nn.functional import normalize

    def load_pixels(path):
        with Image.open(path) as image:
            return model.image_encoder.preprocess_image(image.convert("RGB"))[0].cpu().numpy()

    def repair(pixel, mask):
        rgb = np.clip(np.rint((pixel * CLIP_STD + CLIP_MEAN) * 255), 0, 255)
        rgb = np.ascontiguousarray(rgb.transpose(1, 2, 0), dtype=np.uint8)
        restored = cv2.inpaint(rgb, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        normalized = (restored.transpose(2, 0, 1).astype(np.float32) / 255 - CLIP_MEAN) / CLIP_STD
        return np.where(mask[None], normalized, pixel)

    if saved_mask is None:
        frame_mask, control = frame_masks(np.stack([load_pixels(path) for path in train.path]))
    else:
        with Image.open(saved_mask) as image:
            frame_mask = np.asarray(image.convert("L")) > 0
        if frame_mask.shape != (224, 224):
            raise ValueError("Expected a 224 × 224 frame mask.")
        control = interior_control_mask(frame_mask)

    batches = {key: [] for key in ("baseline", "frame", "interior_control", "labels_only")}
    with torch.inference_mode():
        gps = torch.as_tensor(grid[["latitude", "longitude"]].to_numpy(), dtype=torch.float32, device=device)
        locations = normalize(model.location_encoder(gps))
        scale = model.logit_scale.exp()
        for start in range(0, len(queries), batch_size):
            pixels = np.stack([load_pixels(path) for path in queries.path.iloc[start:start + batch_size]])
            variants = {
                "baseline": pixels,
                "frame": np.stack([repair(pixel, frame_mask) for pixel in pixels]),
                "interior_control": np.stack([repair(pixel, control) for pixel in pixels]),
                "labels_only": np.where(frame_mask[None, None], pixels, 0),
            }
            for key, inputs in variants.items():
                encoded = normalize(model.image_encoder(torch.from_numpy(inputs).to(device)))
                batches[key].append((scale * (encoded @ locations.T)).cpu().numpy())
    scores = {key: np.concatenate(value) for key, value in batches.items()}
    scores["baseline_plus_frame"] = (scores["baseline"] + scores["frame"]) / 2
    xy = grid[["x", "y"]].to_numpy()
    rows = []
    for (split, station), group in queries.reset_index(drop=True).groupby(["split", "station"], sort=False):
        baseline = xy[scores["baseline"][group.index].mean(0).argmax()]
        for method, logits in scores.items():
            peak = xy[logits[group.index].mean(0).argmax()]
            result = dict(split=split, station=station, method=method, pred_x=peak[0], pred_y=peak[1],
                          peak_shift_km=np.linalg.norm(peak - baseline) / 1000)
            if {"x", "y"} <= set(group.columns):
                errors = np.linalg.norm(peak - group[["x", "y"]].to_numpy(), axis=1) / 1000
                result.update(hit5=(errors <= 5).mean(), hit25=(errors <= 25).mean())
            rows.append(result)
    return pd.DataFrame(rows), frame_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pool = commands.add_parser("pool", help="Aggregate and compare station predictions.")
    pool.add_argument("metadata", type=Path)
    pool.add_argument("arrays", type=Path, help="NPZ with ids, scores, and candidate_xy.")
    pool.add_argument("output", type=Path)
    pool.add_argument("--kind", choices=["probability", "score"], default="probability")
    sequence = commands.add_parser("interpolate", help="Interpolate bracketed catalog IDs.")
    sequence.add_argument("anchors", type=Path)
    sequence.add_argument("queries", type=Path)
    sequence.add_argument("output", type=Path)
    selection = sequence.add_mutually_exclusive_group()
    selection.add_argument("--rules", type=Path)
    selection.add_argument("--frozen-rules", action="store_true")
    frame = commands.add_parser("frame", help="Run GeoCLIP frame ablation.")
    frame.add_argument("queries", type=Path)
    frame.add_argument("grid", type=Path)
    frame.add_argument("output", type=Path)
    mask = frame.add_mutually_exclusive_group(required=True)
    mask.add_argument("--train", type=Path)
    mask.add_argument("--mask", type=Path)
    frame.add_argument("--output-mask", type=Path)
    frame.add_argument("--device", default="cpu")
    frame.add_argument("--hub-model")
    frame.add_argument("--revision")
    args = parser.parse_args()

    if args.command == "pool":
        with np.load(args.arrays, allow_pickle=False) as arrays:
            output = pool_stations(pd.read_csv(args.metadata), arrays["ids"], arrays["scores"],
                                   arrays["candidate_xy"], args.kind)
    elif args.command == "interpolate":
        rules_file = HERE / "sequence_archive_rules.csv" if args.frozen_rules else args.rules
        rules = pd.read_csv(rules_file) if rules_file else None
        anchors = pd.read_csv(args.anchors, dtype={"original_id": "string"})
        queries = pd.read_csv(args.queries, dtype={"original_id": "string"})
        if anchors.id.duplicated().any() or queries.id.duplicated().any():
            parser.error("Anchor and query IDs must be unique within each file.")
        if set(anchors.id).intersection(queries.id):
            parser.error("Anchor and query IDs must be disjoint.")
        output = interpolate_catalog(anchors, queries, rules)
    else:
        from geoclip import GeoCLIP
        from PIL import Image

        if args.hub_model:
            options = {"revision": args.revision} if args.revision else {}
            model = GeoCLIP.from_pretrained(args.hub_model, device=args.device, **options)
        else:
            model = GeoCLIP().to(args.device)
        train = pd.read_csv(args.train) if args.train else None
        queries = pd.read_csv(args.queries)
        if queries.empty:
            parser.error("Provide at least one query image.")
        if train is not None and set(train.path).intersection(queries.path):
            parser.error("Training and query images must be disjoint.")
        output, used_mask = frame_ablation(train, queries, pd.read_csv(args.grid), model.eval(),
                                           args.device, saved_mask=args.mask)
        if args.output_mask:
            Image.fromarray(used_mask.astype(np.uint8) * 255).save(args.output_mask)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
