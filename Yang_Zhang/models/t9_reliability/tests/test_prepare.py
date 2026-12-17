import numpy as np
import pandas as pd
import pytest
from models.t9_reliability import prepare
from models.t8_error.model import INPUT_COLUMNS


def test_query_must_be_in_both_distinct_holdouts():
    query = pd.DataFrame({'id': [1, 2], 'block': [5, 7]})
    official = pd.DataFrame({'id': [1, 2], 'block': [5, 7], 'split': ['val', 'val']}).set_index('id')
    fold = pd.DataFrame({'id': [1, 2], 'split': ['query', 'train']}).set_index('id')
    with pytest.raises(ValueError, match='query'):
        prepare.check_queries(query, official, fold)
    fold['split'] = 'query'
    prepare.check_queries(query, official, fold)
    official.loc[1, 'split'] = 'test_in'
    with pytest.raises(ValueError, match='validation'):
        prepare.check_queries(query, official, fold)


def test_reliability_rows_use_frozen_fusion_and_truth_only_for_error():
    q = pd.DataFrame({'id':[801,802], 'latitude':[46.,46.], 'longitude':[7.,7.]})
    ids = np.arange(1,51)
    coords = np.column_stack([np.full(50,46.),np.linspace(7.,8.,50)])
    idx = np.tile(np.arange(50), (2,1))
    visual = np.tile(np.linspace(.9,.0,50), (2,1))
    location = np.zeros_like(visual)
    location[0,2]=1.
    years=np.full(50,1940.)
    frame=prepare.score_rows(q, ids, coords, idx, visual, years, np.array([1940.,1950.]),location, gamma=1.,weight=.5)
    assert frame.T5_neighbor_id.tolist() == [3,1]
    assert frame.t5_visual_rank.tolist() == [3,1]
    np.testing.assert_allclose(frame.t5_t3_score.values, [visual[0,2],.7])
    assert frame.T5_error_km.tolist()[0] > 0
    assert frame.T5_error_km.tolist()[1] == 0
    q['latitude'] = 47.
    changed = prepare.score_rows(q,ids,coords,idx,visual,years,np.array([1940.,1950.]),location,gamma=1.,weight=.5)
    pd.testing.assert_frame_equal(frame[list(INPUT_COLUMNS)],changed[list(INPUT_COLUMNS)])
    assert changed.T5_error_km.min() > 100
