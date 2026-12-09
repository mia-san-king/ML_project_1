import numpy as np
import pandas as pd
from models.t9_reliability import eligibility as e


def test_iiif_canonical_keys_keep_identifiers_and_remove_render_parameters():
    url = "https://volare.vorarlberg.at/api/imageserver?IIIF=o:42.tif/full/200,/0/default.jpg"
    assert e.canonical_image_url(url) == e.canonical_image_url(url.replace("200,", "!512,512"))
    assert e.canonical_image_url(url) != e.canonical_image_url(url.replace("42.tif","43.tif"))
    assert e.canonical_image_url("https://example.ch/resource?id=2") != e.canonical_image_url("https://example.ch/resource?id=7")


def test_near_duplicates_absorb_aliases_of_training_variants_and_holdout():
    # 6 matches the feature of a variant of parent 1; 2/3 are aliases in one fold.
    ids=np.array([1,-1,2,3,4,5,6,7,8])
    vectors=np.eye(9, dtype=np.float32)
    vectors[6]=vectors[1]; vectors[6,6]=0.011
    vectors[7]=vectors[5]; vectors[7,7]=0.011
    meta=pd.DataFrame({'id':ids,'parent_id':[None,1]+[None]*7,
        'owner_id':[1,None,2,2,3,1,1,1,1],
        'original_id':['1',None,'same','same','same','5','6','7','8'],
        'image_url':[None]*len(ids)})
    groups, _ = e.source_groups(meta,ids,vectors)
    fold=pd.DataFrame({'id':[2,3,4,6,7,8],'block':[1,2,1,4,5,6],'region':['X']*6})
    split=pd.DataFrame({'id':ids,'split':['train','train','val','val','val','query','val','val','val']})
    out, counts=e.filter_candidates(fold,split,groups)
    assert out.id.tolist()==[2,4,8]
    assert counts['external_source_rows']==2 and counts['repeated_development_source_rows']==1
    assert out.group.is_unique
