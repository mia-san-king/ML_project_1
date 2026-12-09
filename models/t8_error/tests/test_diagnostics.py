import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from models.geoclip_time.lib.temporal_model import TemporalGeoCLIP
from models.t5_reranker import predict_photo as t5
from models.t8_error import diagnostics as diag


def shortlist():
    ids = np.arange(1,51).reshape(1,-1)
    gps = np.zeros((1,50,2))
    gps[:,10:30,1]=0.15
    gps[:,30:,1]=1.
    scores=np.linspace(1, .51, 50).reshape(1,-1)
    return ids,gps,scores


def test_score_distribution_and_distances_relative_to_winner():
    ids,gps,scores=shortlist()
    row=diag.shortlist_diagnostics(ids,gps,scores,np.array([2]),np.array([2])).iloc[0]
    assert list(row.index)==list(diag.DIAGNOSTIC_COLUMNS)
    np.testing.assert_allclose(row, [1,.01,.49,scores.std(),.99,16.679262,111.19508,.2,.6],rtol=2e-6,atol=1e-7)


def test_rank_change_only_allowed_for_indistinguishable_visual_scores():
    ids,gps,scores=shortlist()
    with pytest.raises(ValueError,match="rank"):
        diag.shortlist_diagnostics(ids,gps,scores,np.array([2]),np.array([1]))
    scores[0,1]=scores[0,0]-2e-7
    row=diag.shortlist_diagnostics(ids,gps,scores,np.array([2]),np.array([1]))
    assert row.t5_winner_visual_score.iloc[0]==scores[0,1]
    with pytest.raises(ValueError,match="winner"):
        diag.shortlist_diagnostics(ids,gps,scores,np.array([101]),np.array([1]))
    ids[0,2]=ids[0,1]
    with pytest.raises(ValueError,match="distinct"):
        diag.shortlist_diagnostics(ids,gps,scores,np.array([2]),np.array([1]))


def mock_study(tmp_path,monkeypatch):
    from models.t5_reranker import rerank
    from models.geoclip_time.scripts.rerank_references import _ids_hash, _sha256
    dataset=tmp_path/'dataset';foldroot=tmp_path/'folds';fold=foldroot/'f'
    experts=fold/'experts';splits=tmp_path/'splits'
    for p in (dataset/'features',dataset/'meta',experts,splits):
        p.mkdir(parents=True)
    ids=np.array([999,998,*range(1,51),-1],dtype=np.int64)
    features=np.zeros((len(ids),768),dtype=np.float16)
    features[:,:2]=[.8,1.]
    features[ids==1,:2]=[0.,1.]
    features[np.isin(ids,[-1,999,998]),:2]=[1.,0.]
    files={"metadata":dataset/"meta/smapshot.parquet","features":dataset/"features/clip_vitl14.npy",
           "feature_ids":dataset/"features/clip_vitl14_ids.npy","split":splits/"f.csv.gz"}
    np.save(files['features'],features);np.save(files['feature_ids'],ids)
    lat=np.where(abs(ids)==1,46.6,47.)
    dates=np.where(abs(ids)==1,'1900-01-01','2000-01-01')
    pd.DataFrame(dict(id=ids,latitude=lat,longitude=7.,date_shot_min=dates,date_shot_max=dates)).to_parquet(files['metadata'],index=False)
    pd.DataFrame(dict(id=ids,split=np.where(ids>=998,'query','train'),block=1,region=np.where(ids>=998,'f',''))).to_csv(files['split'],index=False)
    proj=nn.Linear(768,2,bias=False)
    with torch.no_grad():
        proj.weight.zero_();proj.weight[:,:2]=torch.eye(2)
    towers={m:TemporalGeoCLIP(proj,nn.Identity(),embed_dim=2,mode=m).eval() for m in ('none','both')}
    restore=lambda s,d:towers[s['mode']].to(d)
    monkeypatch.setattr(t5,'restore_tower',restore)
    monkeypatch.setattr(rerank,'restore_tower',restore)
    bundle={"model":"T5","format_version":1,"t0":{"mode":"none","time_config":{}},"t1":{"mode":"both","time_config":{}},
            "input_sha256":{n:_sha256(p) for n,p in files.items()},"gallery_ids_sha256":_ids_hash(ids[(ids<998)&(ids>0)]),
            "parent_grouping":True,"top_k":50,"gamma":1.,"weight":0.,"t0_source_sha256":'frozen-t0',"t1_source_sha256":"frozen-t1"}
    torch.save(bundle,experts/'T5.pt')
    gallery=t5.prepare_gallery(bundle,dataset,files['split']);np.savez(experts/'t5_gallery.npz',**gallery)
    parquet=experts/'predictions.parquet'
    preds=pd.DataFrame(dict(id=[998,999],T5_neighbor_id=[1,1],t5_visual_rank=[1,1],T5_lat_pred=[46.6]*2,T5_lon_pred=[7.]*2))
    preds.to_parquet(parquet,index=False)
    receipt={'inputs':{'T0':'frozen-t0','T1':'frozen-t1','split_sha256':_sha256(files['split'])}, 'top_k':50,
             'query_count':2,'query_ids_sha256':_ids_hash(preds.id),'predictions_sha256':_sha256(parquet),
             'gallery_ids_sha256':bundle['gallery_ids_sha256'],'unique_train_parents':50,'train_count':51,
             'gamma':1.,'weight':0.}
    (experts/'summary.json').write_text(json.dumps(receipt))
    return dataset,fold,features[0]


def test_single_and_batch_use_the_same_real_parent_shortlist_and_cache(tmp_path,monkeypatch):
    dataset,fold,feature=mock_study(tmp_path,monkeypatch); experts=fold/'experts'
    q=tmp_path/'q.npy';np.save(q,feature)
    opts=dict(feature=q,model_path=experts/'T5.pt',gallery_path=experts/'t5_gallery.npz')
    prev=t5.predict_indexed_photo(**opts)
    count=[]
    standard=t5.exact_parent_cosine_topk
    def track(*args,**kwargs):
        count.append(1)
        return standard(*args,**kwargs)
    monkeypatch.setattr(t5,'exact_parent_cosine_topk',track)
    result=diag.predict_t5_with_diagnostics(**opts)
    assert len(count)==1
    assert {k:result[k] for k in prev}==prev
    assert result['neighbor_id']==1 and result['t5_candidate_within5_frac']==.02
    cache=tmp_path/'cache'
    diag.extract_fold(fold,dataset,cache,device='cpu')
    saved=pd.read_parquet(cache/fold.name/'diagnostics.parquet')
    assert saved.id.tolist()==[998,999]
    np.testing.assert_allclose(saved.loc[:,list(diag.DIAGNOSTIC_COLUMNS)].iloc[0], [result[c] for c in diag.DIAGNOSTIC_COLUMNS], atol=1e-6)
    assert set(saved.columns)=={'id',*diag.DIAGNOSTIC_COLUMNS}
    diag.extract_fold(fold,dataset,cache,device='cpu')
    (experts/'t5_gallery.npz').unlink()
    other=tmp_path/'fallback'
    diag.extract_fold(fold,dataset,other,device='cpu')
    pd.testing.assert_frame_equal(saved,pd.read_parquet(other/fold.name/'diagnostics.parquet'))
    parquet=experts/'predictions.parquet';parquet.write_bytes(parquet.read_bytes()+b'changed')
    with pytest.raises(ValueError,match="fingerprint|hash"):
        diag.extract_fold(fold,dataset,cache,device='cpu')


@pytest.mark.parametrize("field,changed",[("gamma",0.),("weight",.25),("t1_source_sha256","another model")])
def test_replay_rejects_winners_produced_by_different_t5_parameters(tmp_path,monkeypatch,field,changed):
    dataset,fold,_=mock_study(tmp_path,monkeypatch)
    path=fold/'experts/T5.pt'
    bundle=t5._load_bundle(path)
    bundle[field]=changed
    torch.save(bundle,path)
    with pytest.raises(ValueError,match="provenance"):
        diag.extract_fold(fold,dataset,tmp_path/'cache',device='cpu')
