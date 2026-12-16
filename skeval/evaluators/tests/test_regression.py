# Authors: The scikit-autoeval developers
# SPDX-License-Identifier: BSD-3-Clause

import unittest
from unittest.mock import patch
from sklearn.datasets import load_iris, load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split

from skeval.evaluators.regression import RegressionEvaluator


class TestRegressionBasedEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = load_iris()
        cancer = load_breast_cancer()
        cls.X_list = [iris.data, cancer.data]
        cls.y_list = [iris.target, cancer.target]

    def test_fit_and_estimate_with_single_scorer(self):
        model = LogisticRegression(max_iter=2000)
        evaluator = RegressionEvaluator(
            model=model, scorer=accuracy_score, verbose=False
        )
        evaluator.fit(self.X_list, self.y_list, n_splits=3)

        final_model = LogisticRegression(max_iter=2000).fit(
            self.X_list[1], self.y_list[1]
        )
        evaluator.model = final_model

        estimated_scores = evaluator.estimate(self.X_list[1])
        self.assertIn("score", estimated_scores)
        self.assertIsInstance(estimated_scores["score"], float)

    def test_fit_and_estimate_with_multiple_scorers(self):
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        scorers = {
            "accuracy": accuracy_score,
            "f1_macro": lambda y, p: f1_score(y, p, average="macro"),
        }
        evaluator = RegressionEvaluator(model=model, scorer=scorers, verbose=False)
        evaluator.fit(self.X_list, self.y_list, n_splits=2)

        final_model = RandomForestClassifier(n_estimators=50, random_state=42).fit(
            self.X_list[0], self.y_list[0]
        )
        evaluator.model = final_model

        estimated_scores = evaluator.estimate(self.X_list[0])
        self.assertIn("accuracy", estimated_scores)
        self.assertIn("f1_macro", estimated_scores)
        for v in estimated_scores.values():
            self.assertIsInstance(v, float)

    def test_estimate_without_fit_raises_error(self):
        X, y = make_classification(n_samples=100, n_features=5, random_state=42)
        model = LogisticRegression(max_iter=200)
        evaluator = RegressionEvaluator(model=model, scorer=accuracy_score)

        with self.assertRaises(NotFittedError):
            evaluator.estimate(X)

    def test_extract_metafeatures_shape(self):
        model = LogisticRegression(max_iter=500)
        model.fit(self.X_list[0], self.y_list[0])

        evaluator = RegressionEvaluator(model=model)
        feats = evaluator._extract_metafeatures(model, self.X_list[0])
        self.assertEqual(
            feats.shape, (1, 4)
        )  # mean_conf, std_conf, mean_entropy, std_entropy

    def test_random_state_controls_splits_and_default_meta_regressor(self):
        evaluator = RegressionEvaluator(
            model=LogisticRegression(max_iter=2000),
            scorer=accuracy_score,
            random_state=17,
        )

        self.assertEqual(evaluator.meta_regressor.random_state, 17)
        with patch(
            "skeval.evaluators.regression.train_test_split",
            wraps=train_test_split,
        ) as split_mock:
            evaluator.fit([self.X_list[0]], [self.y_list[0]], n_splits=2)

        split_seeds = [
            call.kwargs["random_state"] for call in split_mock.call_args_list
        ]
        self.assertEqual(split_seeds, [17, 18])

    def test_default_random_state_preserves_existing_seed(self):
        evaluator = RegressionEvaluator(model=LogisticRegression(max_iter=2000))

        self.assertEqual(evaluator.random_state, 42)
        self.assertEqual(evaluator.meta_regressor.random_state, 42)


if __name__ == "__main__":
    unittest.main()
