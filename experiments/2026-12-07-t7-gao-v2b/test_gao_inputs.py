"""Regression checks for mixing original photo features and generated photo rows."""
import unittest
import numpy as np

class DiffusionRows(unittest.TestCase):
    def test_reorder_by_parent_in_canonical_cache(self):
        from gao_inputs import ordered_variant_features
        a = np.full((2,768),1,dtype=np.float16)
        a[1] = 9
        ids = np.array([-3,-8])
        got = ordered_variant_features(np.array([-8,-3]),[(ids,a)])
        np.testing.assert_array_equal(got[:,0], [9,1])

    def test_duplicate_or_missing_variant_fails(self):
        from gao_inputs import ordered_variant_features
        a = np.ones((2,768),dtype=np.float16)
        for ids in ((-3,-3),(-3,-9),(3,-8)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                ordered_variant_features(np.array([-3,-8]),[(np.array(ids),a)])
