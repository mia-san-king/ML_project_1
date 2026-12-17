import numpy as np
import pandas as pd
import pytest

from compare_reserved import embargo_window


def fixture(ids, roles, region):
    return pd.DataFrame({"id":ids,"block":np.arange(len(ids)),"split":roles,
                         "region":[region if r=="query" else "" for r in roles]})


def test_shared_embargo_excludes_core_buffer_and_their_children_from_all_window_roles():
    ids = [1,-1,2,-2,3,4,5,6,7,8,9,10,11]
    window = fixture(ids,["train","train","train","train","val","val","query","query","query","ignore","query","train","query"],"dev1")
    reserve = fixture(ids,["train","train","query","ignore","val","ignore","train","ignore","query","train","val","ignore","ignore"],"canton_gr")
    rows = embargo_window(window,reserve,"dev1")
    assert rows.query("split=='train'").id.tolist()==[1,-1]
    assert rows.query("split=='val'").id.tolist()==[3]
    assert rows.query("split=='query'").id.tolist()==[5,9]
    assert rows.loc[rows.split.eq("query"),"region"].tolist()==["dev1","dev1"]
    assert rows.loc[~rows.split.eq("query"),"region"].eq("").all()


def test_misaligned_ids_are_rejected():
    window=fixture([1,2,3],["train","val","query"],"dev1")
    reserve=fixture([2,1,3],["train","val","query"],"gr")
    with pytest.raises(AssertionError):
        embargo_window(window,reserve,"dev1")
