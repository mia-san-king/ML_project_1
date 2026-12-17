import numpy as np
import pandas as pd
import pytest
import torch

from models.t8_error import model


def photos(n, *, offset=0, region="zurich"):
    frame = pd.DataFrame({key: np.ones(n) for key in model.INPUT_COLUMNS})
    frame["id"] = np.arange(n) + offset + 1
    frame["region"] = region
    frame["T5_lat_pred"], frame["T5_lon_pred"] = 46., 7.
    frame["T5_error_km"] = 25.
    return frame


def test_scaled_mse_learns_conditional_mean_and_uses_only_t5_fields():
    df = photos(30)
    df["T5_error_km"] = [10., 10., 100.] * 10  # Identical inputs, mean 40 km and median 10 km.
    df["latitude"], df["T4_error_km"], df["T6_choose_T4"] = 12., 500., True
    learned, history = model.fit(df, epochs=220, seed=42)
    assert history["best_epoch"] == 220
    assert len(model.INPUT_COLUMNS) == 14 and all(x.startswith(("t5_", "T5_")) for x in model.INPUT_COLUMNS)
    assert "T5_error_km" not in model.INPUT_COLUMNS
    query = df.loc[[0, 3]].copy().set_axis([8301, 5])
    p = model.predict(learned, query)
    assert p.name == "T5_expected_km" and p.index.tolist() == [8301, 5]
    np.testing.assert_allclose(p, [40., 40.], atol=.8)
    for field in ("id", "T5_error_km", "latitude", "T4_error_km", "T6_choose_T4"):
        query[field] = np.nan
    np.testing.assert_array_equal(model.predict(learned, query[query.columns[::-1]]), p)
    assert model.predict(learned, query.iloc[:0]).empty


def test_validation_cannot_set_scaling_and_early_stop_restores_best_epoch():
    train = photos(24)
    train["T5_error_km"] = 60.
    val = photos(7, offset=100, region="geneva")
    val["T5_error_km"] = 0.
    train["t5_visual_std"] = np.linspace(.1, .6, len(train))
    val["t5_visual_std"] = .45
    learned, history = model.fit(train, val, epochs=40, patience=3)
    assert history["best_epoch"] < len(history["epochs"]) < 40
    assert history["best_epoch"] == 1 + np.argmin([row["val_rmse_km"] for row in history["epochs"]])
    repeated, _ = model.fit(train, epochs=history["best_epoch"])
    np.testing.assert_array_equal(model.predict(learned, val), model.predict(repeated, val))
    expected = train[list(model.INPUT_COLUMNS)].to_numpy()
    np.testing.assert_allclose(learned.feature_mean.cpu().numpy(), expected.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(learned.feature_scale.cpu().numpy(), np.where(expected.std(axis=0) > 0, expected.std(axis=0), 1), rtol=1e-6)
    assert float(learned.target_scale) == 60.
    for overlap in (val.assign(id=train.id.iloc[0]), val.assign(region=train.region.iloc[0])):
        with pytest.raises(ValueError, match="overlap|disjoint|unique"):
            model.fit(train, overlap, epochs=1)


def test_network_distinguishes_tight_and_dispersed_shortlists():
    train = photos(64)
    dispersed = train.index % 2 == 0
    train["t5_candidate_p90_km"] = np.where(dispersed, 120., 3.)
    train["T5_error_km"] = np.where(dispersed, 90., 12.)
    learned, _ = model.fit(train, epochs=80, batch_size=16)
    fresh = photos(2, offset=100, region="geneva")
    fresh["t5_candidate_p90_km"] = [3., 120.]
    np.testing.assert_allclose(model.predict(learned, fresh), [12., 90.], atol=3.)


def test_portable_reload_and_raw_single_winner_mapping(tmp_path):
    df = photos(7)
    learned, _ = model.fit(df, epochs=2)
    target = tmp_path / "checkpoints/T8.pt"
    model.save(learned, target)
    restored = model.load(target)
    p = model.predict(learned, df)
    np.testing.assert_array_equal(model.predict(restored, df), p)
    raw = df.iloc[0].to_dict()
    for key in ("T5_lat_pred", "T5_lon_pred", "t5_visual_rank", "t5_t3_score", "t5_location_cosine"):
        raw[key[3:]] = raw.pop(key)
    assert model.predict_one(restored, raw) == pytest.approx(p.iloc[0], abs=1e-5)
    assert model.predict_one(restored, df.iloc[0]) >= 0.
    with pytest.raises(ValueError, match="missing|Missing"):
        model.predict(restored, df.drop(columns="t5_winner_visual_score"))
    with pytest.raises(ValueError, match="finite"):
        model.predict(restored, df.assign(t5_t3_score=np.inf))
    with pytest.raises(ValueError, match="nonnegative"):
        model.fit(df.assign(T5_error_km=-1.), epochs=1)
    payload = torch.load(target, weights_only=True, map_location="cpu")
    assert all(t.device.type == "cpu" for t in payload["state_dict"].values())
    payload["input_columns"] = list(reversed(payload["input_columns"]))
    torch.save(payload, target)
    with pytest.raises(ValueError, match="schema|columns|format"):
        model.load(target)
