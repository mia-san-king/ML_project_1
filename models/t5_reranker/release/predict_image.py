"""Predict a camera location with the photo-random T5 release on CPU."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3],
                        help="Project root (defaults to this script's repository)")
    parser.add_argument("--image", required=True, type=Path, help="Path to a photograph")
    parser.add_argument("--year", required=True, type=int, help="Year the photograph was taken")
    args = parser.parse_args()

    repository = args.repo.resolve()
    if not (repository / "models/t5_reranker/predict_photo.py").is_file():
        parser.error("--repo must point to the project root containing models/t5_reranker/predict_photo.py")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    run_dir = Path(__file__).resolve().parent / "run"
    encoder_dir = run_dir / "clip/encoder"
    model = run_dir / "t5/T5/T5.pt"
    gallery = run_dir / "t5/T5/t5_gallery.npz"
    for path in (model, gallery, encoder_dir / "model.safetensors", encoder_dir / "config.json",
                 encoder_dir / "preprocessor_config.json"):
        if not path.is_file():
            parser.error(f"Missing T5 release file: {path}")

    for binary in (model, gallery, encoder_dir / "model.safetensors"):
        with binary.open("rb") as handle:
            if handle.read(43).startswith(b"version https://git-lfs.github.com/spec/v1"):
                parser.error(f"Run git lfs pull to download {binary.name}")

    sys.path.insert(0, str(repository))
    import numpy as np
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from models.t5_reranker.predict_photo import predict_indexed_photo

    torch.set_num_threads(4)
    processor = CLIPImageProcessor.from_pretrained(encoder_dir, local_files_only=True)
    encoder = CLIPVisionModelWithProjection.from_pretrained(encoder_dir, local_files_only=True).eval()
    with Image.open(args.image) as image, torch.inference_mode():
        pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        feature = encoder(pixel_values=pixels).image_embeds.cpu().numpy().astype(np.float16)
    del encoder

    with TemporaryDirectory() as tmp:
        feature_file = Path(tmp) / "query.npy"
        np.save(feature_file, feature, allow_pickle=False)
        year = str(args.year)
        prediction = predict_indexed_photo(model_path=model, gallery_path=gallery, feature=feature_file,
                                           date_min=year, date_max=year, device="cpu")
    print(json.dumps(prediction, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
