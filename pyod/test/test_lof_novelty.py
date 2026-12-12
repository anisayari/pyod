"""Public LOF score semantics on unseen data and degenerate training scores."""
import unittest

import numpy as np

from pyod.models.lof import LOF


class TestNovelty(unittest.TestCase):

    def test_scores_new_points(self):
        model = LOF(n_neighbors=3).fit(np.arange(12).reshape(-1, 1))
        points = np.array([[6.5], [100.0]])
        scores = model.decision_function(points)
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(model.predict(points).tolist(), [0, 1])
        np.testing.assert_allclose(model.predict_proba(points).sum(axis=1), 1)

    def test_normalized_rank_is_batch_independent(self):
        model = LOF(n_neighbors=2).fit(np.ones((10, 1)))
        batch = model._predict_rank(np.array([[1], [4]]), normalized=True)
        single = model._predict_rank(np.array([[1]]), normalized=True)
        np.testing.assert_array_equal(single, [0.0])
        np.testing.assert_array_equal(single, batch[:1])

    def test_parameters_and_feature_count_are_checked(self):
        model = LOF(n_neighbors=2)
        with self.assertRaises(ValueError):
            model.set_params(contamination=0.9).fit(np.ones((10, 1)))
        model.set_params(contamination=0.1).fit(np.ones((10, 1)))
        self.assertEqual(model.n_features_in_, 1)
        with self.assertRaises(ValueError):
            model.decision_function(np.ones((1, 2)))

    def test_unified_probability_for_constant_scores(self):
        model = LOF(n_neighbors=2).fit(np.ones((10, 1)))
        probabilities = model.predict_proba(np.array([[1], [5]]), method='unify')
        np.testing.assert_array_equal(probabilities, [[1, 0], [0, 1]])
