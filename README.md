# Your first machine learning project

Build a binary classifier for the [Kaggle Titanic challenge](https://www.kaggle.com/competitions/titanic). The repository includes all the data needed for this lesson. After installing the packages, training and prediction work offline.

![Everyday uses of machine learning](images/machine-learning-everywhere.jpg)

## Run the project

Use Python 3.11 or 3.12. From the repository root, create a virtual environment and activate it. On Windows PowerShell, use `.venv\\Scripts\\Activate.ps1` for the activation step.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python my_first_machine_learning_project/my_first_machine_learning_programm_script.py
```

Look for `outputs/submission.csv`. It contains the 418 test passengers in their original order with columns `PassengerId` and `Survived`. The inputs and the historical example submission remain unchanged. Use `--output predictions.csv` to choose another destination, `--input-dir` to point to a compatible dataset or `--seed` to try another split.

Keep the output in a separate directory from the input CSVs. The notebook and script replace the previous predictions only after a complete export. Both reject links to other files. To write a compressed submission, use `--output outputs/submission.csv.gz`.

For custom input, include the `Survived` column only in `train.csv`. Each class needs at least five labeled examples. Passenger IDs must be present, unique within each file and disjoint between files. The split check treats decimal integer spellings such as `1`, `001` and `1.0` as the same ID. Invalid test rows fail before cross-validation.

## Follow the notebook

Open the [worked example](my_first_machine_learning_project/my_first_machine_learning_programm_notebook.ipynb) in your notebook editor and select the environment above. For a local JupyterLab installation, run `python -m pip install jupyterlab` and `python -m jupyter lab`. Restart the kernel and run all cells in order.

1. Inspect the 891 labeled passengers in `input/train.csv`. The target is 1 for survival and 0 otherwise.
2. Explore missing ages and fares, look at outliers by ticket class, and read the correlation heatmap.
3. Build the same features for both files. Keep passenger identifiers out of the model. Fit the median imputer separately inside each training fold.
4. Compare XGBoost against a majority-class baseline on the same stratified splits.
5. Refit on all labeled passengers, inspect feature importance, then export predictions for `input/test.csv`.

The included run with seed 42 reached **83.4% mean validation accuracy** over five folds, compared with **61.6%** for the baseline. The test passengers have no labels in this repository. Do not use the example `input/gender_submission.csv` as ground truth.

## Check your changes

```sh
python -m unittest discover -s tests -v
```

Try removing a feature or changing tree depth. Keep the validation folds fixed while comparing runs. For a broader introduction, read [The complete guide to start your data science and AI journey](https://towardsdatascience.com/the-complete-guide-to-start-your-datascience-ai-journey-c3d867215934).
