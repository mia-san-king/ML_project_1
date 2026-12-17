from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.photo_random import train_clip as clip


def test_layout_trains_on_training_sites_only():
    xy = np.array([[0., 0.], [100., 0.], [200., 0.], [30000., 0.], [40000., 0.]])
    train = np.array([True, True, True, False, False])
    labels, centers, names, children = clip.build_layout(xy, np.array(["A","A","A","B","A"]), train)
    assert names == ["A"] and children == [1]
    assert labels.tolist() == [0, 0, 0, -1, 0]
    assert centers.tolist() == [[100., 0.]]


def test_input_rejects_substituted_roles_and_incomplete_availability(tmp_path):
    splits = pd.DataFrame({"id":[1,2,3,-1],"split":["train","val","test_in","train"]})
    manifest = tmp_path/"split.csv"
    splits.to_csv(manifest,index=False)
    av = tmp_path/"avail.csv"
    rows = pd.DataFrame({"id":[1,2,3],"split":["train","val","test_in"],"status":["shared","private","corrupt"],"path":["a.jpg","b.jpg",None]})
    rows.to_csv(av,index=False)
    assert clip.available_rows(manifest,av).id.tolist() == [1,2]
    rows.loc[1,"split"]="train"
    rows.to_csv(av,index=False)
    with pytest.raises(ValueError,match="role"):
        clip.available_rows(manifest,av)
    rows.iloc[:2].to_csv(av,index=False)
    with pytest.raises(ValueError,match="IDs"):
        clip.available_rows(manifest,av)


def test_cpu_refit_export_extract_and_resume_use_only_new_train_val(tmp_path, monkeypatch):
    import json
    import sys

    import geopandas as gpd
    from PIL import Image
    from shapely.geometry import box
    from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection

    # Small public-base fixture with the real projection dimension and two tunable blocks.
    base = tmp_path/clip.BASE_REVISION
    cfg = CLIPVisionConfig(hidden_size=16, intermediate_size=32, projection_dim=768,
                           num_hidden_layers=2, num_attention_heads=2, image_size=16, patch_size=8)
    CLIPVisionModelWithProjection(cfg).save_pretrained(base)
    CLIPImageProcessor(size={"shortest_edge":16}, crop_size={"height":16,"width":16}).save_pretrained(base)
    ids = np.arange(1, 6)
    roles = ["train","train","val","test_in","train"]
    splits = pd.DataFrame({"id":ids,"split":roles})
    splits.to_csv(tmp_path/"split.csv", index=False)
    imgs = []
    for i in ids:
        photo = tmp_path/f"{i}.jpg"
        Image.new("RGB",(18,18),(10*int(i),20,60)).save(photo)
        imgs.append(str(photo))
    pd.DataFrame({"id":ids,"split":roles,"status":"shared","path":imgs}).to_csv(tmp_path/"av.csv",index=False)
    pd.DataFrame({"id":ids, "longitude":[6.85,7.9,7.8,5.9,8.2],
                  "latitude":[46.9]*5}).to_parquet(tmp_path/"metadata.parquet")
    # id 5 falls outside both mapped cantons, and is assigned to the nearer canton.
    gpd.GeoDataFrame({"name":["A","B"]},geometry=[box(6.5,46.5,7.2,47.2),box(7.3,46.5,8.1,47.2)],
                     crs=4326).to_file(tmp_path/"cantons.gpkg")
    np.save(tmp_path/"grid.npy",np.array([[46.9,6.85]]))
    cmd = ["train_clip","--split-csv",str(tmp_path/"split.csv"),"--availability",str(tmp_path/"av.csv"),
           "--metadata",str(tmp_path/"metadata.parquet"),"--cantons",str(tmp_path/"cantons.gpkg"),
           "--base-snapshot",str(base),"--run-dir",str(tmp_path/"run"),"--data-root",str(tmp_path/"dataset"),
           "--grid-source",str(tmp_path/"grid.npy"),"--epochs","1","--device","cpu","--workers","0",
           "--batch-size","2","--microbatch-size","1","--checkpoint-steps","1"]
    monkeypatch.setattr(sys,"argv",cmd)
    clip.main()
    index = tmp_path/"dataset/features"
    rec = json.loads((index/"refit_receipt.json").read_text())
    assert rec["fit_train_ids_sha256"] == clip.id_hash([1,2,5])
    assert rec["validation_ids_sha256"] == clip.id_hash([3])
    assert rec["encoder_sha256"] == clip.file_hash(tmp_path/"run/encoder/model.safetensors")
    assert rec["features_sha256"] == clip.file_hash(index/"clip_vitl14.npy")
    assert np.load(index/"clip_vitl14.npy").shape == (5,768)
    assert np.load(index/"clip_vitl14_ids.npy").tolist() == [1,2,3,4,5]
    config = json.loads((tmp_path/"run/config.json").read_text())
    assert config["border_train_nearest_canton"] == 1
    before = (index/"refit_receipt.json").read_text()
    clip.main()
    assert (index/"refit_receipt.json").read_text() == before


def test_full_clip_base_restores_every_visual_tensor(tmp_path):
    import torch
    from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig
    from safetensors.torch import load_file, save_file

    text = CLIPTextConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                          num_attention_heads=2, vocab_size=30)
    vision = CLIPVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                              num_attention_heads=2, image_size=16, patch_size=8)
    cfg = CLIPConfig(text_config=text.to_dict(), vision_config=vision.to_dict(), projection_dim=768)
    full = CLIPModel(cfg)
    full.save_pretrained(tmp_path)
    restored = clip.load_pretrained_vision(tmp_path)
    source = full.state_dict()
    assert all(torch.equal(value, source[key]) for key, value in restored.state_dict().items())
    path = tmp_path/"model.safetensors"
    damaged = load_file(path)
    del damaged["visual_projection.weight"]
    save_file(damaged, path, metadata={"format":"pt"})
    with pytest.raises(ValueError, match="visual_projection"):
        clip.load_pretrained_vision(tmp_path)
