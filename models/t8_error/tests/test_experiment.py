import numpy as np
import pandas as pd
import pytest

from models.t8_error.experiment import assign_validation, error_metrics, validate_winners


def test_validation_uses_whole_cantons_and_ignores_row_order():
    frame = pd.DataFrame({"region":np.repeat([f"canton_{i}" for i in range(24)],2)})
    a = assign_validation(frame)
    b = assign_validation(frame.sample(frac=1,random_state=13))
    assert a == b and len(a) == 4


def test_calibration_groups_and_constant_predictor():
    truth = np.arange(1,11,dtype=float)
    good = error_metrics(truth,truth)
    constant = error_metrics(truth,np.full(10,5.5))
    assert good["rmse_km"] == 0 and good["spearman"] == pytest.approx(1)
    assert sum(row["n"] for row in good["calibration"]) == 10
    assert good["risk_groups"]["high"]["observed_mean_km"] > good["risk_groups"]["low"]["observed_mean_km"]
    assert constant["spearman"] is None and constant["risk_groups"] is None
    assert constant["bias_km"] == 0
    with pytest.raises(ValueError):
        error_metrics([0,np.nan],[1,2])


def test_invalid_gallery_or_label_rejected():
    source = pd.DataFrame({"id":[1,2,3],"latitude":[46.,46.,46.],"longitude":[7.,7.,8.]})
    meta=source.set_index("id")
    fold=pd.DataFrame({"id":[1,2,3],"split":["train","query","ignore"],"block":[20,10,10]})
    frame=pd.DataFrame({"id":[2],"block":[10],"latitude":[46.],"longitude":[7.],"T5_neighbor_id":[1],
                        "T5_lat_pred":[46.],"T5_lon_pred":[7.],"T5_error_km":[0.]})
    validate_winners(frame,fold,meta)
    with pytest.raises(ValueError,match="gallery"):
        validate_winners(frame.assign(T5_neighbor_id=3),fold,meta)
    with pytest.raises(ValueError,match="distance"):
        validate_winners(frame.assign(T5_error_km=30.),fold,meta)


def test_final_refit_and_metric_roles(monkeypatch,tmp_path):
    from argparse import Namespace
    from models.t8_error import experiment, model
    regions=np.repeat([f"canton_{i}" for i in range(24)],3)
    n=len(regions)+16
    rng=np.random.default_rng(22)
    data=pd.DataFrame(rng.uniform(size=(n,len(model.INPUT_COLUMNS))),columns=model.INPUT_COLUMNS)
    data["id"]=np.arange(n)+1
    data["block"]=np.arange(n)//3
    data["latitude"]=46.1
    data["longitude"]=7.4
    data["T5_neighbor_id"]=3
    data["T5_error_km"]=20+50*data.t5_visual_std
    dev=data.iloc[:len(regions)].copy()
    dev["region"]=regions
    test=data.iloc[len(regions):].copy()
    test["cohort"]=np.repeat(["test_city","test_in","test_region","reserved_canton_graubunden"],4)
    test["region"]=test.cohort
    monkeypatch.setattr(experiment,"load_data",lambda *_:(dev,test,{"fixture":True}))
    args=Namespace(canton_root=None,baseline_root=None,cache_root=None,output=tmp_path/"out",
                   epochs=2,patience=1,batch_size=32,device="cpu")
    summary=experiment.run(args)
    assert summary["final_training"]["n"]==len(dev)
    assert summary["selection"]["validation_rows"]==12
    assert summary["metrics"]["official_pooled"]["T8_expected_km"]["n"]==12
    output=pd.read_parquet(args.output/"predictions.parquet")
    official=output.loc[output.role.eq("final_evaluation")]
    assert set(official.id)==set(test.id)
    weights=model.load(args.output/"T8.pt")
    np.testing.assert_allclose(official.T8_expected_km,model.predict(weights,official))
    assert experiment.run(args)==summary
