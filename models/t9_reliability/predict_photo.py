"""Return T5's location and the refitted T8 head's estimated distance error for T9."""
import argparse
import json
from pathlib import Path

from models.t8_error.predict_photo import predict_photo as predict_with_error


def predict_photo(*, feature, t5_model, t9_model, gallery, date_min=None, date_max=None, device="cpu"):
    return predict_with_error(feature=feature, t5_model=t5_model, t8_model=t9_model, gallery=gallery,
                              date_min=date_min, date_max=date_max, device=device)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--feature", type=Path, required=True)
    cli.add_argument("--t5-model", type=Path, required=True)
    cli.add_argument("--gallery", type=Path, required=True)
    cli.add_argument("--t9-model", "--t8-model", dest="t9_model", type=Path, required=True,
                     help="Refitted T8 error head used by T9")
    cli.add_argument("--date-min")
    cli.add_argument("--date-max")
    cli.add_argument("--device", default="cpu")
    print(json.dumps(predict_photo(**vars(cli.parse_args(argv))), allow_nan=False))


if __name__ == "__main__":
    main()
