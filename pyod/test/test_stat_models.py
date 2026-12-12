# -*- coding: utf-8 -*-

from __future__ import division
from __future__ import print_function

import os
import sys

import unittest
from numpy.testing import assert_allclose, assert_equal, assert_raises

import numpy as np

# temporary solution for relative imports in case pyod is not installed
# if pyod is installed, no need to use the following line
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pyod.utils.stat_models import pairwise_distances_no_broadcast
from pyod.utils.stat_models import wpearsonr
from pyod.utils.stat_models import pearsonr_mat


class TestStatModels(unittest.TestCase):
    def setUp(self):
        self.a = [1, 2, 3, 2, 3, 1, 0, 5]
        self.b = [1, 2, 1, 2, 2, 1, 0, 2]
        self.w = [2, 2, 1, 2, 4, 1, 0, 2]

        rng = np.random.RandomState(221)
        self.mat = rng.uniform(size=(10, 20))
        self.w_mat = rng.uniform(size=20)

        self.X = np.array([[1, 2, 3],
                           [3, 4, 5],
                           [3, 6, 7],
                           [4, 1, 1]])
        self.Y = np.array([[2, 2, 2],
                           [3, 3, 3],
                           [4, 4, 3],
                           [0, 1, 2]])

    def test_pairwise_distances_no_broadcast(self):
        assert_allclose(pairwise_distances_no_broadcast(self.X, self.Y),
                        [1.41421356, 2.23606798, 4.58257569, 4.12310563])

        with assert_raises(ValueError):
            pairwise_distances_no_broadcast([1, 2, 3], [6])

    def test_wpearsonr(self):
        # TODO: if unweight version changes, wp[0] format should be changed
        wp = wpearsonr(self.a, self.b)
        assert_allclose(wp[0], 0.6956083, atol=0.01)

        wp = wpearsonr(self.a, self.b, w=self.w)
        assert_allclose(wp, 0.5477226, atol=0.01)

    def test_pearsonr_mat(self):
        pear_mat = pearsonr_mat(self.mat)
        assert_equal(pear_mat.shape, (10, 10))

        pear_mat = pearsonr_mat(self.mat, self.w_mat)
        assert_equal(pear_mat.shape, (10, 10))

        self.assertGreaterEqual(np.min(pear_mat), -1)
        self.assertLessEqual(np.max(pear_mat), 1)

    def test_tall_and_wide_matrices_match_numpy_row_correlations(self):
        for matrix in (self.mat, self.mat.T):
            expected = np.corrcoef(matrix)
            assert_allclose(pearsonr_mat(matrix), expected, atol=1e-14)
            assert_allclose(pearsonr_mat(matrix, np.ones(matrix.shape[1])), expected, atol=1e-14)
        opposite = np.array([[1., 2.], [1., 2.], [1., 2.], [2., 1.]])
        assert_allclose(pearsonr_mat(opposite)[-2, -1], -1.)

    def test_frequency_weights_match_repeated_observations(self):
        weights = np.arange(self.mat.shape[1]) % 4
        expected = np.corrcoef(np.repeat(self.mat, weights, axis=1))
        assert_allclose(pearsonr_mat(self.mat, weights), expected, atol=1e-14)
        assert_allclose(pearsonr_mat(self.mat, weights[:, None]), expected, atol=1e-14)
        assert_allclose(wpearsonr(self.mat[1], self.mat[2], weights), expected[1, 2])
        assert_allclose(pearsonr_mat(self.mat * 1e230, weights * 1e250), expected, atol=1e-14)

    def test_invalid_weights_are_not_silently_broadcast(self):
        for weights in ([1], [-1, 1], [0, 0], [1, np.inf], [1, np.nan], [[1, 2]]):
            with assert_raises(ValueError):
                wpearsonr([1, 2], [2, 1], weights)
            with assert_raises(ValueError):
                pearsonr_mat([[1, 2], [2, 1]], weights)
        with assert_raises(ValueError):
            wpearsonr([1, 2], [1], [1, 2])

    def test_constant_rows_are_only_undefined_off_the_diagonal(self):
        result = pearsonr_mat([[1., 1., 1.], [1., 2., 3.]], [1, 2, 3])
        self.assertTrue(np.isnan(result[0, 1]))
        self.assertTrue(np.isnan(result[1, 0]))
        assert_equal(result.diagonal(), np.ones(2))

    def test_no_unsigned_wraparound_or_squaring_overflow(self):
        pixels = np.array([[255, 0], [0, 255]], dtype=np.uint8)
        assert_allclose(pairwise_distances_no_broadcast(pixels, np.zeros_like(pixels)), [255., 255.])
        assert_allclose(pairwise_distances_no_broadcast([[3e250, 4e250]], [[0., 0.]]), [5e250])

    def tearDown(self):
        pass


if __name__ == '__main__':
    unittest.main()
