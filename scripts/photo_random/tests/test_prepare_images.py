from io import BytesIO

import pandas as pd
import pytest
import requests
from PIL import Image

from scripts.photo_random import prepare_images as prep


def photo_bytes():
    out = BytesIO()
    Image.new("RGB", (9, 7), color=(20, 100, 30)).save(out, format="JPEG")
    return out.getvalue()


def inputs(tmp_path):
    split = tmp_path / "split.csv.gz"
    pd.DataFrame({"id": [1, 1001, 2001, -1], "split": ["train", "val", "test_in", "train"],
                  "previous_split": ["train", "buffer", "test_region", "train"]}).to_csv(split, index=False)
    meta = tmp_path / "meta.parquet"
    pd.DataFrame({"id": [1, 1001, 2001], "image_url": ["https://example.org/a",
                  "https://example.org/iiif/b/full/200,/0/default.jpg", None]}).to_parquet(meta)
    shared = tmp_path / "shared"
    for p, data in [(shared / "0000/1.jpg", photo_bytes()), (shared / "0001/1001.jpg", b"damaged")]:
        p.parent.mkdir(parents=True)
        p.write_bytes(data)
    return split, meta, shared, tmp_path / "run"


def test_audit_then_resume_without_changing_shared_inputs(tmp_path, monkeypatch):
    split, meta, shared, out = inputs(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected request")
    monkeypatch.setattr(requests.Session, "get", forbidden)
    first = prep.prepare(split, meta, shared, out)
    assert first["needed"] == 3 and first["usable"] == 1
    audit = pd.read_csv(out / "availability.csv.gz").set_index("id")
    assert set(audit.index) == {1, 1001, 2001}
    assert audit.loc[1001, "status"] == "corrupt" and pd.isna(audit.loc[1001, "path"])
    assert first["by_split"]["val"]["usable"] == 0
    assert first["by_previous_split"]["buffer"]["needed"] == 1
    class Response:
        status_code = 200
        content = photo_bytes()
        def raise_for_status(self):
            pass
    urls = []
    def fetch(self, url, **kwargs):
        urls.append(url)
        if len(urls) == 1:
            raise requests.Timeout
        return Response()
    monkeypatch.setattr(requests.Session, "get", fetch)
    monkeypatch.setattr(prep.time, "sleep", lambda _: None)
    second = prep.prepare(split, meta, shared, out, backfill=True)
    assert second["usable"] == 2 and second["needed"] == 3
    assert urls == ["https://example.org/iiif/b/full/!512,512/0/default.jpg"] * 2
    assert (shared / "0001/1001.jpg").read_bytes() == b"damaged"
    rows = pd.read_csv(out / "availability.csv.gz").set_index("id")
    assert rows.loc[1001, "status"] == "private" and rows.loc[2001, "status"] == "no_url"
    assert prep.resolve_image(out / "images", 1001).is_file()
    monkeypatch.setattr(requests.Session, "get", forbidden)
    assert prep.prepare(split, meta, shared, out, backfill=True)["usable"] == 2


def test_refuses_writing_into_shared_images_and_duplicate_manifest_ids(tmp_path):
    split, meta, shared, out = inputs(tmp_path)
    with pytest.raises(ValueError, match="shared"):
        prep.prepare(split, meta, shared, shared / "runs")
    frame = pd.read_csv(split)
    pd.concat([frame, frame.iloc[:1]]).to_csv(split, index=False)
    with pytest.raises(ValueError, match="unique"):
        prep.prepare(split, meta, shared, out)


def test_backfill_can_reuse_a_verified_readonly_shared_audit(tmp_path, monkeypatch):
    split, meta, shared, first = inputs(tmp_path)
    prep.prepare(split, meta, shared, first)
    old_readable = prep.readable
    def check_only_failures(path):
        assert path != shared / "0000/1.jpg"
        return old_readable(path)
    monkeypatch.setattr(prep, "readable", check_only_failures)
    monkeypatch.setattr(prep, "fetch_image", lambda *args: "HTTP 404")
    out = tmp_path / "supplement"
    summary = prep.prepare(split, meta, shared, out, backfill=True, reuse_shared_audit=first)
    assert summary["usable"] == 1 and summary["statuses"]["download_failed"] == 1
    with (first / "availability.csv.gz").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        prep.prepare(split, meta, shared, out, backfill=True, reuse_shared_audit=first)
