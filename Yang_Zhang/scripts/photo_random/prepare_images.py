"""Audit real-photo pixels and optionally backfill missing or unreadable files privately."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from urllib.parse import urlsplit

import pandas as pd
from PIL import Image
import requests


def resolve_image(images_root, photo_id):
    """Return the canonical JPEG path under a shared or private images root."""
    if int(photo_id) <= 0:
        raise ValueError("Only positive original photo IDs have raw-image paths")
    return Path(images_root) / f"{int(photo_id) // 1000:04d}" / f"{int(photo_id)}.jpg"


def readable(path):
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.load()
            return image.format == "JPEG"
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def fetch_image(session, url, target, delay, attempts):
    # Match the shared image cache's requested IIIF size, resizing and JPEG quality.
    url = url.replace("/full/200,/", "/full/!512,512/")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        time.sleep(delay if attempt == 0 else max(delay, min(30, 2 ** attempt)))
        try:
            response = session.get(url, timeout=(10, 40))
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((512, 512))
        except requests.HTTPError as exc:
            code = exc.response.status_code
            error = f"HTTP {code}"
            if code not in (408, 429) and code < 500:
                return error
        except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError) as exc:
            error = type(exc).__name__
        else:
            with NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", delete=False) as handle:
                temp = Path(handle.name)
            try:
                rgb.save(temp, format="JPEG", quality=90)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
            return ""
    return error


def input_rows(split_csv, metadata):
    photos = pd.read_csv(split_csv, usecols=["id", "split", "previous_split"], dtype={"id": "int64"})
    if not photos.id.is_unique or photos.id.eq(0).any():
        raise ValueError("Expected unique, nonzero manifest IDs")
    photos = photos.loc[photos.id.gt(0)]
    if not len(photos) or not photos.split.isin(["train", "val", "test_in"]).all() or photos.previous_split.isna().any():
        raise ValueError("Invalid real-photo split or previous_split")
    meta = pd.read_parquet(metadata, columns=["id", "image_url"])
    if meta.id.duplicated().any() or not photos.id.isin(meta.id).all():
        raise ValueError("All required originals must have a unique metadata row")
    return photos.merge(meta, on="id", how="left", validate="one_to_one")


def file_sha(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def counts(frame):
    result = dict(Counter(frame.status))
    return {"needed": len(frame), "usable": result.get("shared", 0) + result.get("private", 0),
            "statuses": result}


def verified_shared_rows(audit_dir, manifest_hash, metadata_hash, frame):
    receipt = json.loads((Path(audit_dir) / "summary.json").read_text())
    csv = Path(audit_dir) / "availability.csv.gz"
    if (receipt.get("manifest_sha256") != manifest_hash or receipt.get("metadata_sha256") != metadata_hash
            or receipt.get("availability_sha256") != file_sha(csv)):
        raise ValueError("Prior audit fingerprint does not match these inputs")
    prior = pd.read_csv(csv, usecols=["id", "split", "previous_split", "status", "path"])
    keys = ["id", "split", "previous_split"]
    if not prior.sort_values("id")[keys].reset_index(drop=True).equals(frame.sort_values("id")[keys].reset_index(drop=True)):
        raise ValueError("Prior audit does not describe the frozen original-photo membership")
    return prior[prior.status.eq("shared")].set_index("id").path.to_dict()


def prepare(split_csv, metadata, images_root, output_dir, *, backfill=False, delay=0.5,
            attempts=3, reuse_shared_audit=None):
    shared = Path(images_root).resolve()
    output = Path(output_dir).resolve()
    private = (output / "images").resolve()
    if output == shared or shared in output.parents or private == shared or private in shared.parents or shared in private.parents:
        raise ValueError("Private output and shared image trees must be separate")
    if not shared.is_dir():
        raise FileNotFoundError(f"Shared image directory is unavailable: {shared}")
    if attempts < 1 or not 0 < delay < float("inf"):
        raise ValueError("Delay must be finite and positive, and attempts must be at least one")
    frame = input_rows(split_csv, metadata)
    manifest_hash, metadata_hash = file_sha(split_csv), file_sha(metadata)
    verified = {}
    if reuse_shared_audit is not None:
        if not backfill or Path(reuse_shared_audit).resolve() == output:
            raise ValueError("Use an independent prior audit directory when backfilling")
        verified = verified_shared_rows(reuse_shared_audit, manifest_hash, metadata_hash, frame)
        # Prioritize failed rows so new downloads start immediately.
        frame = frame.assign(known=frame.id.isin(verified)).sort_values("known", kind="stable")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with requests.Session() as session:
        session.headers["User-Agent"] = "EPFL CS-433 historical photo geolocation project"
        for record in frame.itertuples(index=False):
            original = resolve_image(shared, record.id)
            extra = resolve_image(private, record.id)
            chosen, error = "", ""
            if (verified.get(record.id) == str(original) and original.is_file()) or readable(original):
                status, chosen = "shared", str(original)
            elif readable(extra):
                status, chosen = "private", str(extra)
            else:
                status = "corrupt" if original.exists() or extra.exists() else "missing"
                if backfill:
                    url = record.image_url
                    if not isinstance(url, str) or urlsplit(url).scheme not in ("http", "https"):
                        status = "no_url"
                    else:
                        error = fetch_image(session, url, extra, delay, attempts)
                        if error:
                            status = "download_failed"
                        else:
                            status, chosen = "private", str(extra)
            rows.append((record.id, record.split, record.previous_split, status, chosen, error))
            if len(rows) % 1000 == 0:
                print(f"Checked {len(rows)} / {len(frame)} real photos", flush=True)

    audit = pd.DataFrame(rows, columns=["id", "split", "previous_split", "status", "path", "error"]).sort_values("id")
    with TemporaryDirectory(dir=output) as staging:
        staged = Path(staging)
        csv = staged / "availability.csv.gz"
        audit.to_csv(csv, index=False, compression={"method": "gzip", "mtime": 0})
        summary = {
            **counts(audit), "by_split": {k: counts(g) for k, g in audit.groupby("split")},
            "by_previous_split": {k: counts(g) for k, g in audit.groupby("previous_split")},
            "manifest_sha256": manifest_hash, "metadata_sha256": metadata_hash,
            "availability_sha256": file_sha(csv), "download_requested": backfill,
        }
        receipt = staged / "summary.json"
        receipt.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        csv.replace(output / csv.name)
        receipt.replace(output / receipt.name)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split-csv", type=Path, required=True)
    cli.add_argument("--metadata", type=Path, required=True)
    cli.add_argument("--images-root", type=Path, required=True, help="Existing shared JPEG tree (read only)")
    cli.add_argument("--output-dir", type=Path, required=True, help="Private run directory for audit and supplemental images")
    cli.add_argument("--backfill", action="store_true", help="Fetch missing or corrupt originals from archival URLs")
    cli.add_argument("--delay", type=float, default=0.5, help="Seconds between HTTP requests")
    cli.add_argument("--attempts", type=int, default=3, help="Maximum HTTP attempts per original")
    cli.add_argument("--reuse-shared-audit", type=Path, help="Reuse a completed, matching decode audit of the read-only image tree")
    args = cli.parse_args()
    summary = prepare(**vars(args))
    print(f"Verified usable originals: {summary['usable']} / {summary['needed']}", flush=True)


if __name__ == "__main__":
    main()
