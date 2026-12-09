import unittest

from knn_outlier import euclidean, knn_scores, load_csv, outlier_labels


class KNNOutlierTests(unittest.TestCase):
    def test_euclidean(self):
        self.assertAlmostEqual(euclidean((0, 0), (3, 4)), 5.0)

    def test_isolated_point_has_high_score(self):
        points = [(0, 0), (0.1, 0), (0, 0.1), (0.1, 0.1), (5, 5)]
        scores = knn_scores(points, k=2)
        labels = outlier_labels(scores, contamination=0.2)
        self.assertEqual(labels[-1], True)
        self.assertGreater(scores[-1], max(scores[:-1]))

    def test_loader(self):
        identifiers, points = load_csv("data/points.csv")
        self.assertEqual(len(identifiers), 10)
        self.assertEqual(len(points[0]), 2)

    def test_validation(self):
        with self.assertRaises(ValueError): knn_scores([(0, 0)], 1)
        with self.assertRaises(ValueError): knn_scores([(0, 0), (1,)], 1)
        with self.assertRaises(ValueError): outlier_labels([], 0.2)
        with self.assertRaises(ValueError): outlier_labels([1, 2], 1.0)


if __name__ == "__main__": unittest.main()
