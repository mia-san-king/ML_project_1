import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import box

from canton_splits import create_folds, fold_key


def fixture():
    polygons = {
        "First": box(0, 0, 30000, 30000),
        "Second": box(30000, 0, 60000, 30000),
        "Graubünden": box(60000, 0, 90000, 30000),
        "Ticino": box(0, 100000, 10000, 110000),
    }
    xs = np.array([10000, 12500, 20000, 35000, 40000, 45000, 49500, 54000, 75000, 77000, 100000])
    split = np.array(["train","val","test_in","train","train","train","val","train","train","val","buffer"])
    ids = np.concatenate([np.arange(1,len(xs)+1), [-1,-4,-6,-8,-9]])
    parents = np.abs(ids)-1
    geo = shapely.points(xs[parents], np.full(len(ids), 15000.))
    return ids, split[parents], geo, polygons


def test_whole_cantons_buffer_reserve_and_parents(tmp_path):
    ids, roles, points, polygons = fixture()
    areas, skipped, coverage = create_folds(ids, roles, np.zeros(len(ids),dtype=int), points,
                                          polygons, tmp_path, reserve_canton="Graubünden")
    assert skipped["canton_ticino"]["name"] == "Ticino"
    assert coverage["assigned_queries"] > 0
    assert areas["canton_graubunden"]["role"] == "reserved"
    first = pd.read_csv(tmp_path/areas["canton_first"]["file"]).set_index("id")
    assert first.loc[[1,2],"split"].tolist() == ["query","query"]
    assert first.loc[[3,-1,4,-4,5,8,-8,9,-9,10,11],"split"].eq("ignore").all()
    assert first.loc[[6,-6],"split"].eq("train").all()
    assert first.loc[7,"split"] == "val"
    assert areas["canton_first"]["closest_fit_or_val_m"] == pytest.approx(15000)
    reserve = pd.read_csv(tmp_path/areas["canton_graubunden"]["file"]).set_index("id")
    assert reserve.loc[[9,10],"split"].eq("query").all()
    assert reserve.loc[[8,-8,-9],"split"].eq("ignore").all()
    further = pd.read_csv(tmp_path/areas["canton_second"]["file"]).set_index("id")
    assert further.loc[8,"split"] == "ignore"  # Inside the reserve's exterior belt.
    assert fold_key("Graubünden") == "canton_graubunden"


def test_boundary_and_invalid_reserve(tmp_path):
    ids, roles, points, polygons = fixture()
    points[3] = shapely.Point(30000,15000)
    points[np.flatnonzero(ids==-4)[0]] = points[3]
    areas, _,_ = create_folds(ids,roles,np.zeros(len(ids)),points,polygons,tmp_path,None)
    for area in ["canton_first","canton_second"]:
        rows = pd.read_csv(tmp_path/areas[area]["file"]).set_index("id")
        assert rows.loc[[4,-4],"split"].eq("ignore").all()
    with pytest.raises(ValueError,match="reserve"):
        create_folds(ids,roles,np.zeros(len(ids)),points,polygons,tmp_path,"Typo")
