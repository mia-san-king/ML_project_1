"""Return a frozen T5 location and T9's estimated probability of a 5 km hit."""
import argparse
import json
from pathlib import Path

import pandas as pd

from models.t8_error.diagnostics import predict_t5_with_diagnostics
from models.t8_error.model import WINNER_COLUMNS
from models.t9_reliability.experiment import load_t9, probabilities


def predict_photo(*, feature, t5_model, gallery, t9_head, date_min=None, date_max=None, device="cpu"):
    winner = predict_t5_with_diagnostics(feature=feature, model_path=t5_model, gallery_path=gallery,
                                         date_min=date_min, date_max=date_max, device=device)
    # Indexed T5 inference uses unprefixed keys for the five winning-reference fields.
    features = {**winner, **{key: winner[key[3:]] for key in WINNER_COLUMNS}}
    prob = probabilities(t9_head, pd.DataFrame([features]), device=device)[0]
    return {"lat_pred": winner["lat_pred"], "lon_pred": winner["lon_pred"],
            "neighbor_id": winner["neighbor_id"], "p_within_5km": float(prob)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("feature", "t5-model", "gallery", "t9-model"):
        cli.add_argument("--"+name, required=True, type=Path)
    cli.add_argument("--date-min")
    cli.add_argument("--date-max")
    cli.add_argument("--device", default="cpu")
    args = vars(cli.parse_args())
    head = load_t9(args.pop("t9_model"))
    print(json.dumps(predict_photo(t9_head=head, **args), allow_nan=False))


if __name__ == "__main__":
    main()
