import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat
import numpy as np
import pandas as pd

from my_first_machine_learning_project import (
    my_first_machine_learning_programm_script as demo,
)


class TitanicTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.read_csv(demo.INPUT / "train.csv")
        self.test = pd.read_csv(demo.INPUT / "test.csv")

    def test_features_are_row_local_and_exclude_the_target(self):
        before = self.train.copy()
        train, _ = demo.features_engineering(self.train)
        test, _ = demo.features_engineering(self.test)
        pd.testing.assert_frame_equal(before, self.train)
        self.assertListEqual(list(train), list(test))
        self.assertNotIn("Survived", train)
        self.assertNotIn("PassengerId", train)
        self.assertTrue(train.Age.isna().any())
        self.assertFalse(np.isinf(train).any().any())
        self.assertTrue(train.loc[self.train.Fare.eq(0), "LogFare"].eq(0).all())
        self.assertTrue(train.loc[self.train.SibSp.gt(0), "Alone"].eq(0).all())

    def test_validation_medians_come_from_training_rows(self):
        features, _ = demo.features_engineering(self.train)
        train = features.iloc[:100]
        model = demo.build_model().fit(train, self.train.Survived.iloc[:100])
        imputer = model.steps[0][1]
        age = features.columns.get_loc("Age")
        self.assertEqual(imputer.statistics_[age], train.Age.median())
        self.assertTrue(np.isfinite(imputer.transform(features)).all())

    def test_notebook_is_runnable_python_with_saved_outputs(self):
        path = next(Path(demo.__file__).parent.glob("*.ipynb"))
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        for cell in code:
            compile(cell.source, str(path), "exec")
            self.assertFalse(any(o.output_type == "error" for o in cell.outputs))
        self.assertTrue(
            any("image/png" in o.get("data", {}) for c in code for o in c.outputs)
        )

    def test_bad_input_and_overwriting_source_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Cabin"):
            demo.features_engineering(self.test.drop(columns="Cabin"))
        with self.assertRaisesRegex(ValueError, "PassengerId"):
            demo.features_engineering(self.test.assign(PassengerId=1))
        with self.assertRaisesRegex(ValueError, "output path"):
            demo.run(output=demo.INPUT / "train.csv")

    def test_reproducible_holdout_and_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new" / "predictions.csv"
            first, submission = demo.run(output=output)
            second, repeated = demo.run(output=output)
            pd.testing.assert_frame_equal(first, second)
            pd.testing.assert_frame_equal(submission, repeated)
            pd.testing.assert_frame_equal(pd.read_csv(output), submission)
            pd.testing.assert_series_equal(
                submission.PassengerId, self.test.PassengerId
            )
            self.assertEqual(list(submission.columns), ["PassengerId", "Survived"])
            self.assertEqual(set(submission.Survived), {0, 1})
            self.assertGreater(first.XGBoost.mean(), first.Majority.mean())


class InputAndExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "input"
        self.source.mkdir()
        self.path = self.root / "submission.csv"
        self.predictions = pd.DataFrame({"PassengerId": [13, 12], "Survived": [1, 0]})
        self.train = pd.DataFrame(
            {
                "PassengerId": range(1, 11),
                "Pclass": 2,
                "Age": 24,
                "SibSp": 1,
                "Parch": 0,
                "Fare": 12,
                "Sex": "female",
                "Embarked": "C",
                "Cabin": 100,
                "Survived": [0, 1] * 5,
            }
        )
        self.test = (
            self.train.iloc[:2].drop(columns="Survived").assign(PassengerId=[13, 12])
        )
        self.train.to_csv(self.source / "train.csv", index=False)

    def test_bad_test_rows_fail_before_cross_validation(self):
        examples = [
            (self.test.assign(PassengerId=[1.0, 11.0]), "PassengerId"),
            (self.test.assign(PassengerId=[" ", "12"]), "PassengerId"),
            (self.test.assign(Age=[np.inf, 30]), "Age"),
            (self.test.assign(Fare=["invalid", "0"]), "Fare"),
            (self.test.assign(Survived=0), "Survived"),
            (self.test.iloc[:0], "passengers"),
        ]
        for frame, message in examples:
            frame.to_csv(self.source / "test.csv", index=False)
            with (
                self.subTest(message=message),
                patch.object(demo, "evaluate", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, message),
            ):
                demo.run(self.source, self.path)
        self.assertFalse(self.path.exists())

    def test_notebook_split_and_refit_reject_overlapping_ids(self):
        test = self.test.assign(PassengerId=[" 001 ", "12"])
        with self.assertRaisesRegex(ValueError, "PassengerId"):
            demo.prepare_split(self.train, test)
        with self.assertRaisesRegex(ValueError, "PassengerId"):
            demo.fit_and_predict(self.train, test)

    def test_numeric_cabins_and_fares(self):
        features, ids = demo.features_engineering(self.test.assign(Fare=["0", "12"]))
        self.assertTrue(features.HasCabin.eq(1).all())
        np.testing.assert_allclose(features.LogFare, [0, np.log1p(12)])
        self.assertEqual(ids.tolist(), [13, 12])

    def test_failed_write_preserves_previous_predictions_and_retry(self):
        self.path.write_bytes(b"previous")

        def fail(path, **kwargs):
            path.write_bytes(b"partial")
            raise OSError("interrupted")

        with (
            patch.object(pd.DataFrame, "to_csv", side_effect=fail),
            self.assertRaises(OSError),
        ):
            demo.write_submission(self.predictions, self.path, self.source)
        self.assertEqual(self.path.read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob(".submission-*")))
        demo.write_submission(self.predictions, self.path, self.source)
        pd.testing.assert_frame_equal(pd.read_csv(self.path), self.predictions)

    def test_input_link_cannot_be_overwritten(self):
        source = self.source / "train.csv"
        previous = source.read_bytes()
        try:
            self.path.hardlink_to(source)
        except OSError:
            self.skipTest("Hard links are unavailable")
        with self.assertRaisesRegex(ValueError, "output path"):
            demo.write_submission(self.predictions, self.path, self.source)
        self.assertEqual(source.read_bytes(), previous)

    def test_symlinked_source_outside_input_directory_remains_protected(self):
        self.path.write_bytes(b"external source")
        try:
            (self.source / "test.csv").symlink_to(self.path)
        except OSError:
            self.skipTest("Symbolic links are unavailable")
        with self.assertRaisesRegex(ValueError, "output path"):
            demo.write_submission(self.predictions, self.path, self.source)
        self.assertEqual(self.path.read_bytes(), b"external source")

    def test_compressed_csv_uses_final_suffix(self):
        path = self.path.with_suffix(".csv.gz")
        demo.write_submission(self.predictions, path, self.source)
        pd.testing.assert_frame_equal(pd.read_csv(path), self.predictions)


if __name__ == "__main__":
    unittest.main()
