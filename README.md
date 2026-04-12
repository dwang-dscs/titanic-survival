# Titanic — Survival Prediction

The classic Kaggle intro competition. Everyone uses Random Forest or gradient boosting here — I deliberately went with TensorFlow/Keras instead to practice building a neural net on tabular data. Accuracy is a bit lower than a tuned tree model would get, but that was fine — the goal was learning the framework.

## What I did differently

**Age imputation by group median, not overall median.** A first-class passenger missing an age is probably older than a third-class one. Grouping by `Pclass + Title` and using group medians gives a better fill than the dataset-wide median.

**Title extraction from Name.** The Name column contains titles (Mr, Mrs, Miss, Master, Dr etc.) which are a useful proxy for age, gender, and social status — all of which matter for survival. Extracting these with a simple regex gives a clean categorical feature.

## Kaggle submission history

| Version | Score (accuracy) | Notes |
|---|---|---|
| v1 | 0.7775 | Neural network — TensorFlow/Keras |

Single submission — the score is reasonable for a basic neural net. Most tree-based approaches sit around 0.80–0.83 on Titanic. Next step would be adding dropout layers and comparing against a gradient boosting baseline.

## Model

Three-layer fully connected network: 64→32→1 with ReLU activations and a sigmoid output. Binary crossentropy loss, Adam optimizer, 50 epochs with batch size 32. StandardScaler on all inputs — neural nets need this in a way tree models don't.

## Files

| File | Description |
|---|---|
| `titanic_notebook.ipynb` | Full walkthrough — EDA, preprocessing, training, curves |
| `titanic_v1.py` | Script version |
| `train.csv` / `test.csv` | Competition data |
| `submission.csv` | Final submission |

## How to run

```bash
pip install pandas numpy scikit-learn tensorflow
python titanic_v1.py
```
