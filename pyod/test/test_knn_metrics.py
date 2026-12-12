"""Regression cases for training and scoring with the configured KNN metric."""

import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.base import clone

from pyod.models.knn import KNN


class TestKNNMetrics(unittest.TestCase):
    def setUp(self):
        self.train = np.array([[0., 1.], [8., 8.], [20., 0.], [14., 7.], [1., 20.]])
        self.queries = np.array([[3., 4.], [16., 1.], [11., 9.]])

    def test_manhattan_and_out_of_sample_reductions(self):
        distances = cdist(self.queries, self.train, 'cityblock')
        nearest = np.sort(distances, axis=1)[:, :3]
        for method, reducer in [('largest', np.max), ('mean', np.mean), ('median', np.median)]:
            model = KNN(n_neighbors=3, method=method, p=1).fit(self.train)
            expected = reducer(nearest, axis=1)
            assert_allclose(model.decision_function(self.queries), expected)
            assert_allclose([model.decision_function([row])[0] for row in self.queries], expected)

    def test_sparse_cosine_and_precomputed_distances_agree(self):
        train_distances = cdist(self.train, self.train, 'cosine')
        np.fill_diagonal(train_distances, 0)
        query_distances = cdist(self.queries, self.train, 'cosine')
        expected = np.sort(query_distances, axis=1)[:, 1]
        sparse = KNN(n_neighbors=2, metric='cosine', algorithm='brute').fit(csr_matrix(self.train))
        precomputed = KNN(n_neighbors=2, metric='precomputed').fit(train_distances)
        assert_allclose(sparse.decision_function(csr_matrix(self.queries)), expected)
        assert_allclose(precomputed.decision_function(query_distances), expected)
        assert_allclose(sparse.decision_scores_, precomputed.decision_scores_)

    def test_fit_excludes_self_and_refit_honors_updated_parameters(self):
        model = KNN(n_neighbors=1).fit(self.train)
        self.assertTrue((model.decision_scores_ > 0).all())
        assert_allclose(model.decision_function(self.train), 0)
        model.set_params(n_neighbors=2, p=1, algorithm='ball_tree')
        expected = np.sort(cdist(self.train, self.train, 'cityblock'), axis=1)[:, 2]
        for detector in (model, clone(model)):
            detector.fit(self.train)
            assert_allclose(detector.decision_scores_, expected)
            self.assertEqual(detector.neigh_.p, 1)
            with self.assertRaises(ValueError):
                detector.decision_function([[1., 2., 3.]])

    def test_unsupported_method_and_updated_contamination_fail_on_fit(self):
        for params in ({'method': 'invalid'}, {'contamination': 0.8}):
            with self.assertRaises(ValueError):
                KNN(n_neighbors=1).set_params(**params).fit(self.train)

    def test_probabilities_remain_binary_for_list_input_and_ignored_targets(self):
        model = KNN(n_neighbors=2)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            model.fit(self.train, y=[0, 1, 2, 0, 2])
        self.assertTrue(any('unsupervised' in str(item.message) for item in captured))
        for method in ('linear', 'unify'):
            probabilities = model.predict_proba(self.queries.tolist(), method=method)
            self.assertEqual(probabilities.shape, (3, 2))
            assert_allclose(probabilities.sum(axis=1), 1)

    def test_feature_weights_are_shared_by_training_and_prediction(self):
        weights = np.array([3., 1.])
        model = KNN(n_neighbors=2, p=3, metric_params={'w': weights},
                    algorithm='brute').fit(self.train)
        expected = cdist(self.queries, self.train, 'minkowski', p=3, w=weights)
        assert_allclose(model.decision_function(self.queries), np.sort(expected, axis=1)[:, 1])
