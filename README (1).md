# California Housing Price Prediction

Predicting median house values in California districts with regression models
(Linear, Polynomial, Ridge) on the scikit-learn California Housing dataset
(20,640 samples, 8 numeric features, 1990 US census).

## Results

| Model | MAE | R² |
|---|---|---|
| Linear Regression | 0.5332 | 0.5758 |
| Polynomial Regression | 0.5162 | 0.5387 |
| Polynomial + Ridge | 0.4715 | 0.6625 |
| Polynomial + Scaler + Ridge (GridSearchCV) | 0.4670 | 0.6666 |
| Clipped outliers + Polynomial + Scaler + Ridge (GridSearchCV) | **0.4292** | **0.7162** |

The target is in units of $100,000, so the best model's MAE is about $42,900.
 
![Model comparison](model_comparison.png)

![Actual vs predicted](actual_vs_predicted.png)

## Key finding

Cross-validation scores of the polynomial models were unstable (R² per fold
ranged from -11.9 to 0.69). A few extreme rows (for example `AveOccup` up to
1243) blew up the degree-2 features. Clipping `AveRooms`, `AveBedrms`,
`AveOccup` and `Population` at the 99th percentile of the training set made
all folds consistent (R² between 0.71 and 0.75).

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Housing_California_analysis.ipynb
```

The dataset is downloaded automatically by scikit-learn on the first run.

## Files

- `Housing_California_analysis.ipynb` – the full analysis
- `requirements.txt` – Python dependencies
- `model_comparison.png` – MAE and R² of all models
- `actual_vs_predicted.png` – predictions of the final model
