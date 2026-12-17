"""Check the exact photo_random_v2 lists using only the Python standard library."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify(source):
    summary = json.loads((HERE / "summary.json").read_text())
    for path, key in [(source, "source_manifest"), (HERE / "main.csv.gz", "manifest"),
                      (HERE / "availability.csv.gz", "availability"), (HERE / "excluded.csv", "excluded")]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == summary[key + "_sha256"],
                f"Unexpected file digest for {path.name}")
    with (HERE / "excluded.csv").open(newline="") as stream:
        excluded = {r["id"]: r["reason"] for r in csv.DictReader(stream)}
    require(Counter(excluded.values()) == summary["exclusions_by_reason"], "Exclusion counts changed")
    hashes = {s: hashlib.sha256() for s in summary["by_split"]}
    counts, additions, groups = Counter(), Counter(), {}
    previous = 0
    with gzip.open(source, "rt") as original, gzip.open(HERE / "main.csv.gz", "rt") as final, \
            gzip.open(HERE / "availability.csv.gz", "rt") as mask:
        effective = csv.DictReader(final)
        assigned = (r for r in csv.DictReader(original) if int(r["id"]) > 0)
        for photo, audit in zip_longest(assigned, csv.DictReader(mask)):
            require(photo and audit and all(photo[k] == audit[k] for k in ("id", "split", "previous_split")),
                    "The public mask does not cover the original assignment exactly")
            key, role = photo["id"], photo["split"]
            require(int(key) > previous, "Expected unique ascending IDs")
            previous = int(key)
            if audit["status"] not in ("shared", "private"):
                require(key in excluded, f"Unexplained omission of {key}")
                del excluded[key]
                continue
            if photo["has_cached_feature"] == "0":
                require(photo["previous_split"] == "buffer", f"Unexpected addition of {key}")
                additions[role] += 1
            photo["has_cached_feature"] = "1"
            require(next(effective, None) == photo and photo["is_synthetic"] == "0",
                    f"Unexpected change to photo {key}")
            require(groups.setdefault(photo["source_group"], role) == role, f"Split group at {key}")
            counts[role] += 1
            hashes[role].update(struct.pack("<q", int(key)))
        require(not excluded and next(effective, None) is None, "Unexpected extra rows")
    require(counts == summary["by_split"] and additions == summary["newly_included_by_split"],
            "Split counts changed")
    for role, digest in hashes.items():
        require(digest.hexdigest() == summary["counts"]["roles"][role]["ids_sha256"],
                f"ID fingerprint mismatch for {role}")
        print(role, counts[role], digest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "photo_random_v1/main.csv.gz")
    verify(parser.parse_args().source)
