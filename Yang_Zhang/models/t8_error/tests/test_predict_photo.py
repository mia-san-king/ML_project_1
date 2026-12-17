import pytest


def test_t8_reports_the_same_t5_winner_and_forwards_its_diagnostics(monkeypatch):
    from models.t8_error import predict_photo as app

    winner = {"neighbor_id": 780, "lat_pred": 46.2, "lon_pred": 8.1, "visual_rank": 3,
              "t3_score": .61, "location_cosine": .29, "t5_candidate_median_km": 10.}
    def get_winner(**params):
        assert params == dict(model_path="T5.pt", gallery_path="gallery.npz", feature="q.npy",
                              date_min="1900", date_max="1910", device="cpu")
        return dict(winner)
    monkeypatch.setattr(app, "predict_t5_with_diagnostics", get_winner)
    monkeypatch.setattr(app.model, "load", lambda path, device: "learned T8" if path == "T8.pt" else None)
    def estimate(network, record, *, device):
        assert network == "learned T8" and record == winner and device == "cpu"
        return 27.25
    monkeypatch.setattr(app.model, "predict_one", estimate)
    assert app.predict_photo(feature="q.npy", t5_model="T5.pt", t8_model="T8.pt", gallery="gallery.npz",
                             date_min="1900", date_max="1910") == {
        "neighbor_id": 780, "lat_pred": 46.2, "lon_pred": 8.1, "expected_error_km": 27.25}
