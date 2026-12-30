
from unittest import TestCase, main

import numpy as np


from iterstrat.ml_stratifiers import MultilabelStratifiedKFold, \
    MultilabelStratifiedShuffleSplit


class TestMultilabelStratifiedKFold(TestCase):

    def test_integration(self):

        def _test(n_labels, n_samples, n_splits):
            x = np.zeros((n_samples, 2))  # This is not used in the split
            y = np.random.randint(0, 2, size=(n_samples, n_labels))
            mskf = MultilabelStratifiedKFold(n_splits=n_splits)

            for train_index, test_index in mskf.split(x, y):
                self.assertEqual(len(set(train_index) & set(test_index)), 0)
                y_train = np.sum(y[train_index], axis=0)
                y_train = y_train / np.sum(y_train)
                y_test = np.sum(y[test_index], axis=0)
                y_test = y_test / np.sum(y_test)
                for i, (r1, r2) in enumerate(zip(y_train, y_test)):
                    self.assertAlmostEqual(r1, r2, delta=0.07,
                                           msg="n_labels={}, n_samples={}, n_splits={}\n"
                                           .format(n_labels, n_samples, n_splits) +
                                               "i={}: {} vs {}\n".format(i, r1, r2))
        np.random.seed(12345)
        _test(3, 500, n_splits=7)
        _test(5, 500, n_splits=7)
        _test(10, 500, n_splits=7)


class TestMultilabelStratifiedShuffleSplit(TestCase):

    def setUp(self):
        # Every label combination occurs equally often, so that the requested
        # sizes can be met exactly
        self.y = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (600, 1))
        self.x = np.zeros((len(self.y), 2))  # This is not used in the split

    def _test_sizes(self, train_size, test_size, n_train, n_test):
        msss = MultilabelStratifiedShuffleSplit(
            n_splits=3, train_size=train_size, test_size=test_size,
            random_state=0)

        for train_index, test_index in msss.split(self.x, self.y):
            self.assertEqual(len(train_index), n_train)
            self.assertEqual(len(test_index), n_test)
            self.assertEqual(len(set(train_index) & set(test_index)), 0)
            np.testing.assert_allclose(self.y[train_index].mean(axis=0), 0.5,
                                       atol=0.02)
            np.testing.assert_allclose(self.y[test_index].mean(axis=0), 0.5,
                                       atol=0.02)

    def test_subset_of_samples(self):
        self._test_sizes(200, 1000, n_train=200, n_test=1000)
        self._test_sizes(0.125, 0.375, n_train=300, n_test=900)

    def test_subset_of_samples_with_rare_labels(self):
        y = np.repeat(np.eye(50, dtype=int), 2, axis=0)
        msss = MultilabelStratifiedShuffleSplit(
            n_splits=3, train_size=10, test_size=10, random_state=0)

        for train_index, test_index in msss.split(y, y):
            self.assertEqual(len(train_index), 10)
            self.assertEqual(len(test_index), 10)
            self.assertEqual(len(set(train_index) & set(test_index)), 0)

    def test_all_samples(self):
        self._test_sizes(1400, 1000, n_train=1400, n_test=1000)
        self._test_sizes(None, 1000, n_train=1400, n_test=1000)


if __name__ == "__main__":
    main()
