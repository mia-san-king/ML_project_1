"""Whole Swiss canton folds for Gao T7, with metric exclusion around every boundary."""
import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely

from models.geoclip_time.scripts.rerank_references import _ids_hash, _sha256
from models.t6_router.region_splits import _parent_rows


BUFFER_M = 10_000
CANONICAL_SHA = "67d2a56bcad5ba826d73a63174315779827456fd9011e40583f743021e72a0a3"
GAO_AUGMENTED_IDS_SHA = "581137c395519113438dda700b712c62605b8fdd083f888c8fb50c32264ed6db"
BOUNDARY_SOURCE = "Natural Earth 1:10m admin-1 states/provinces, Swiss records (adm0_a3=CHE)"


def fold_key(name):
    plain = unicodedata.normalize("NFKD",name).encode("ascii","ignore").decode().lower()
    return "canton_" + re.sub("[^a-z0-9]+","_",plain).strip("_")


def _distance_to_nearest(geom, points):
    _, distances = shapely.STRtree(points).query_nearest(geom, all_matches=False, return_distance=True)
    return float(distances[0])


def create_folds(ids, original, blocks, points, polygons, directory, reserve_canton):
    """Write roles in cache order. All points and canton polygons must be in LV95 metres."""
    slugs = {fold_key(name):name for name in polygons}
    if len(slugs) != len(polygons) or "Ticino" not in polygons:
        raise ValueError("Ambiguous canton names or missing Ticino boundary")
    reserve = slugs.get(reserve_canton,reserve_canton)
    if reserve is not None and (reserve not in polygons or reserve=="Ticino"):
        raise ValueError(f"Invalid internal reserve canton: {reserve}")
    train = original == "train"
    validation = original == "val"
    dev = train | validation
    positive = ids > 0
    reserved_area = np.zeros(len(ids),dtype=bool)
    if reserve:
        reserved_area = shapely.dwithin(polygons[reserve], points, BUFFER_M)
    ticino = polygons["Ticino"]
    if (dev & shapely.contains(ticino,points)).any():
        raise ValueError("Canonical development data contain rows inside the official Ticino holdout")
    official_rim = shapely.dwithin(ticino, points, BUFFER_M)
    used = np.zeros(len(ids), dtype=bool)
    regions, skipped = {}, {}
    for slug,name in sorted(slugs.items()):
        if name == "Ticino":
            skipped[slug] = {"name":name, "reason":"official test canton"}
            continue
        geom = polygons[name]
        shapely.prepare(geom)
        core = shapely.contains(geom, points)
        protected = shapely.dwithin(geom, points, BUFFER_M)
        allowed = ~(protected | reserved_area | official_rim)
        query = dev & positive & core & ~official_rim
        if name != reserve:
            query &= ~reserved_area
        if not query.any():
            skipped[slug] = {"name":name, "reason":"no eligible real development queries",
                             "real_core_before_reserve":int((dev & positive & core).sum())}
            continue
        fit = train & allowed
        val = validation & positive & allowed
        if not fit.any() or not val.any():
            raise ValueError(f"{name}: no fitting or calibration examples outside exclusion zones")
        if (used & query).any():
            raise ValueError(f"{name}: query photo already assigned to another canton")
        used |= query
        if not np.isin(-ids[fit & ~positive], ids[fit & positive]).all():
            raise ValueError(f"{name}: training variant separated from its original")
        fitting_points = points[(fit | val) & positive]
        min_distance = _distance_to_nearest(geom,fitting_points)
        if min_distance <= BUFFER_M:
            raise ValueError(f"{name}: fitting/calibration data inside the 10 km exclusion zone")
        if reserve and name != reserve and (reserved_area & (fit | val | query)).any():
            raise ValueError(f"{name}: reserved canton contaminated development roles")
        if np.any((fit & val) | (query & (fit | val))) or np.any((fit | val | query) & ~dev):
            raise ValueError(f"{name}: official rows or overlapping roles")
        rows = pd.DataFrame({"id":ids,"split":np.select([fit,val,query],["train","val","query"],default="ignore"),
                             "block":blocks,"region":np.where(query,slug,"")})
        file = directory / (slug+".csv.gz")
        rows.to_csv(file,index=False,lineterminator="\n",compression={"method":"gzip","mtime":0})
        regions[slug] = {
            "name":name, "role":"reserved" if name==reserve else "development", "file":file.name,
            "query":int(query.sum()), "query_from_train":int((query & train).sum()),
            "query_from_val":int((query & validation).sum()), "query_ids_sha256":_ids_hash(np.sort(ids[query])),
            "train_real":int((fit & positive).sum()), "train_variant":int((fit & ~positive).sum()),
            "val":int(val.sum()), "real_development_in_exterior_belt":int((dev & positive & protected & ~core).sum()),
            "closest_fit_or_val_m":min_distance, "split_sha256":_sha256(file),
        }
    if reserve and fold_key(reserve) not in regions:
        raise ValueError(f"No evaluable photos in reserve canton {reserve}")
    coverage = {"cached_development_real":int((dev & positive).sum()), "assigned_queries":int(used.sum()),
                "unassigned_development_real":int((dev & positive & ~used).sum()),
                "development_real_in_reserve_or_its_buffer":int((dev & positive & reserved_area).sum()),
                "development_real_at_exact_ticino_clearance_le_10km":int((dev & positive & official_rim).sum())}
    return regions, skipped, coverage


def _metric_points(ids, canonical_roles, metadata_path):
    dev = np.isin(canonical_roles,["train","val"])
    meta = pd.read_parquet(metadata_path,columns=["id","latitude","longitude"]).set_index("id",verify_integrity=True)
    coords = meta.loc[ids[dev], ["longitude","latitude"]].to_numpy(dtype=float)
    parent_coords = meta.loc[np.abs(ids[dev]), ["longitude","latitude"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all() or not np.array_equal(coords,parent_coords):
        raise ValueError("Development coordinates are missing or a variant differs from its parent")
    x,y = Transformer.from_crs(4326,2056,always_xy=True).transform(coords[:,0],coords[:,1],errcheck=True)
    # Official test and buffer coordinates are unnecessary for generating development folds.
    points = np.full(len(ids),None,dtype=object)
    points[dev] = shapely.points(x,y)
    return points


def write_canton_splits(*, canonical_split, augmented_ids, metadata, cantons, output_dir, reserve_canton=None):
    files = {"canonical_split":canonical_split, "augmented_ids":augmented_ids,"metadata":metadata,"cantons":cantons}
    inputs = {k:_sha256(path) for k,path in files.items()}
    if inputs["canonical_split"] != CANONICAL_SHA or inputs["augmented_ids"] != GAO_AUGMENTED_IDS_SHA:
        raise ValueError("Expected original official splits and the Gao +8192 ordered cache IDs")
    inputs.update(code_sha256=_sha256(__file__),reserve_canton=reserve_canton,buffer_m=BUFFER_M)
    output = Path(output_dir)
    if output.exists():
        old = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        if old["inputs"] != inputs or any(_sha256(output/r["file"]) != r["split_sha256"] for r in old["regions"].values()):
            raise ValueError("Existing fold files differ from these inputs")
        return {k:output/r["file"] for k,r in old["regions"].items()}
    canonical = pd.read_csv(canonical_split, usecols=["id","block","split"])
    ids,parents = _parent_rows(canonical,np.load(augmented_ids, allow_pickle=False))
    roles = parents.split.to_numpy()
    if ((ids>0).sum(),(ids<0).sum(),((ids>0) & (roles=="train")).sum(),(roles=="val").sum()) != (269846,8192,176308,29529):
        raise ValueError("Expected complete original and augmented training caches")
    points = _metric_points(ids,roles,metadata)
    boundaries = gpd.read_file(cantons)[["name","geometry"]].to_crs(2056)
    if boundaries.name.nunique() != 26 or not boundaries.geometry.is_valid.all() or boundaries.geometry.is_empty.any():
        raise ValueError("Expected valid Natural Earth geometries for all 26 Swiss cantons")
    polygons = boundaries.dissolve(by="name").geometry.to_dict()
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)/"splits"
        stage.mkdir()
        areas,skipped,coverage = create_folds(ids,roles,parents.block.to_numpy(),points,polygons,stage,reserve_canton)
        manifest = {"inputs":inputs,"boundary_source":BOUNDARY_SOURCE,"crs":"EPSG:2056",
                    "protocol":"Queries are original canonical train/val photos strictly inside a canton. "
                               "Training, gallery and calibration exclude all points within 10000 m of the "
                               "canton and globally reserved canton. Their training variants inherit the same role "
                               "as their parent when eligible for training and never enter queries or validation.",
                    "reserve_canton":next((v["name"] for v in areas.values() if v["role"]=="reserved"),None),
                    "regions":areas,"excluded":skipped,"coverage":coverage}
        (stage/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        stage.rename(output)
    return {key:output/r["file"] for key,r in areas.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("canonical-split","augmented-ids","metadata","cantons","output-dir"):
        cli.add_argument("--"+arg,type=Path,required=True)
    cli.add_argument("--reserve-canton")
    write_canton_splits(**vars(cli.parse_args()))
