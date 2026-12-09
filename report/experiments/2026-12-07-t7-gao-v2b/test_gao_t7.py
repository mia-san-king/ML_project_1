import unittest

import numpy as np
import pandas as pd

from run_gao_t7 import official_roles


class OfficialRolesTest(unittest.TestCase):
    def test_gallery_and_query_membership(self):
        real = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6, 7], "block": [4]*7,
                             "split": ["train","val","test_in","test_city","test_region","buffer","nadir"]})
        roles = official_roles(real, np.array([4, 1, -1, 2, 3, 5, 6, 7]))
        self.assertEqual(roles.split.tolist(), ["query","train","train","val","query","query","ignore","ignore"])
        self.assertEqual(roles.loc[roles.split.eq("query"),"official_split"].tolist(),
                         ["test_city","test_in","test_region"])

    def test_variant_of_test_photo_fails(self):
        real = pd.DataFrame({"id":[2], "block":[4], "split":["test_in"]})
        with self.assertRaises(ValueError):
            official_roles(real, np.array([2,-2]))
