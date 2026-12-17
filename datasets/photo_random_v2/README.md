# Photo-random split used in the report

Use [main.csv.gz](main.csv.gz) to select the 283,358 real photos used in the 16 December 2026 refit. Join on SMAPshot `id` and use `split` to distinguish training, validation and testing. The column `previous_split` records each photo's role in the earlier blockwise experiment.

| Role | Earlier random cohort | Added | Report cohort |
| --- | ---: | ---: | ---: |
| `train` | 188,794 | 9,544 | 198,338 |
| `val` | 26,952 | 1,394 | 28,346 |
| `test_in` | 54,100 | 2,574 | 56,674 |

Every photo kept its [original group assignment](../photo_random_v1/main.csv.gz). We added 13,512 photos from the former geographic buffers. Of the 13,515 buffer photos, one was unavailable and two formed a near-duplicate pair across training and testing (cosine similarity at least 0.999). We excluded both and kept the cohort outside the buffers unchanged. [excluded.csv](excluded.csv) lists those three exclusions and the 251 original records outside the buffers omitted from both runs. The blockwise benchmark is unchanged.

## Reproducing the selection

The original training run used the frozen v1 assignment and a separate availability file. The v1 cache flag describes the earlier run. In the filtered v2 manifest every row has a feature. All synthetic variants are excluded.

[availability.csv.gz](availability.csv.gz) covers all 283,612 positive IDs in v1. The two included statuses are `shared` and `private`. Use this file with the v1 assignment for scripts that read split and availability separately. To refit CLIP, add a local `path` column containing the JPEG path for each included row and an empty field for each excluded row. Use that same local file throughout the run. The original images and machine-specific paths are private, so the public file has a different checksum from the internal training audit.

From the repository root, run `python3 datasets/photo_random_v2/verify.py`. This checks file digests, group assignments, exclusions and membership against [summary.json](summary.json). Each split fingerprint is SHA-256 over the sorted photo IDs encoded as signed little-endian 64-bit integers.

For a private training run with the standard grouped JPEG layout, set `IMAGES` and `SUPPLEMENT` to the image roots and `AVAILABILITY` to a new file outside the repository. The following example preserves the selected IDs and stops if an expected file is missing.

```sh
python - "$IMAGES" "$SUPPLEMENT" "$AVAILABILITY" <<'PY'
from pathlib import Path
import sys
import pandas as pd
from scripts.photo_random.prepare_images import resolve_image

roots = {"shared": Path(sys.argv[1]), "private": Path(sys.argv[2])}
photos = pd.read_csv("datasets/photo_random_v2/availability.csv.gz")
def locate(row):
    if row.status not in roots:
        return ""
    image = resolve_image(roots[row.status], row.id)
    if not image.is_file():
        raise FileNotFoundError(image)
    return str(image.resolve())

photos["path"] = [locate(row) for row in photos.itertuples()]
photos.to_csv(sys.argv[3], index=False, mode="x")
PY
```
