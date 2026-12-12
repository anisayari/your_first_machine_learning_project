import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
