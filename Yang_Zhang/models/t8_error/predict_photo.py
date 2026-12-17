"""Predict one T5 coordinate and its T8 expected great-circle error in kilometres."""
import argparse
import json
from pathlib import Path

from models.t8_error import model
from models.t8_error.diagnostics import predict_t5_with_diagnostics


def predict_photo(*, feature, t5_model, t8_model, gallery, date_min=None, date_max=None, device="cpu"):
    head = model.load(t8_model, device=device)
    winner = predict_t5_with_diagnostics(model_path=t5_model, gallery_path=gallery,
                                         feature=feature, date_min=date_min, date_max=date_max, device=device)
    estimate = model.predict_one(head, winner, device=device)
    return {"lat_pred": winner["lat_pred"], "lon_pred": winner["lon_pred"],
            "neighbor_id": winner["neighbor_id"], "expected_error_km": estimate}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--feature", type=Path, required=True, help="A Gao v2B query feature in .npy format")
    cli.add_argument("--t5-model", type=Path, required=True, help="The official Gao T5.pt")
    cli.add_argument("--gallery", type=Path, required=True, help="The corresponding t5_gallery.npz")
    cli.add_argument("--t8-model", type=Path, required=True, help="The fitted T8.pt error head")
    cli.add_argument("--date-min")
    cli.add_argument("--date-max")
    cli.add_argument("--device", default="cpu")
    print(json.dumps(predict_photo(**vars(cli.parse_args(argv))), allow_nan=False))


if __name__ == "__main__":
    main()
