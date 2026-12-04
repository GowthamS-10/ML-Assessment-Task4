# Assessment Task 4: Metrics, Tuning, and Regression

Install dependencies with `py -m pip install -r requirements.txt`, then run `py "Assessment Task4.py"`.

Classification uses a stratified 60/20/20 split of an imbalanced synthetic dataset. The test set is held aside while Random Forest GridSearchCV and XGBoost RandomizedSearchCV run on the training set; validation data is used for model comparison, ROC curves, and threshold selection. Only the validation-selected model is evaluated on the test set.

Regression uses scikit-learn's diabetes dataset and compares Linear Regression with a mean baseline. Generated metric tables and the validation ROC plot are saved in `outputs/`.
