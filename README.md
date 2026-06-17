# House Price Prediction

This project analyzes a housing price dataset and builds regression models to
predict property prices from features such as area, number of rooms, amenities,
parking, preferred location, and furnishing status.

The work is contained in `analysis.ipynb`, with the source dataset in
`Housing.csv`, generated charts in `charts/`, and a summary report in
`summary.pdf`.

## Project Overview

The notebook follows an end-to-end machine learning workflow:

1. Load and inspect the housing dataset.
2. Check data quality, missing values, duplicates, and feature types.
3. Encode categorical variables into numeric form.
4. Split the data into training and test sets.
5. Train and evaluate regression models.
6. Generate charts for exploratory analysis and model interpretation.
7. Summarize key findings and recommendations.

## Dataset

The project uses the Housing Prices Dataset referenced in the notebook:

https://www.kaggle.com/datasets/yasserh/housing-prices-dataset

Dataset summary from the executed notebook:

- Records: 545
- Columns: 13
- Target variable: `price`
- Price range: INR 1,750,000 to INR 13,300,000
- Average price: INR 4,766,729
- Missing values: none
- Duplicate rows: 0

Main columns:

- `price`
- `area`
- `bedrooms`
- `bathrooms`
- `stories`
- `mainroad`
- `guestroom`
- `basement`
- `hotwaterheating`
- `airconditioning`
- `parking`
- `prefarea`
- `furnishingstatus`

## Methods Used

Data preprocessing:

- Binary encoding for yes/no categorical columns.
- One-hot encoding for multi-category columns such as furnishing status.
- Feature scaling with `StandardScaler` for Linear Regression.
- 80/20 train-test split with `random_state=42`.

Models trained:

- Linear Regression
- Random Forest Regressor

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R2 score
- 5-fold cross-validation R2

## Results

Model performance from the executed notebook:

| Metric | Linear Regression | Random Forest |
| --- | ---: | ---: |
| MAE | INR 970,043 | INR 1,048,343 |
| RMSE | INR 1,324,507 | INR 1,424,994 |
| R2 Score | 0.6529 | 0.5983 |
| Cross-validation R2 | 0.6470 | 0.6096 |

In this run, Linear Regression performed better than Random Forest across the
main evaluation metrics.

Top Random Forest feature importances:

| Rank | Feature | Importance |
| ---: | --- | ---: |
| 1 | `area` | 0.4876 |
| 2 | `bathrooms` | 0.1615 |
| 3 | `airconditioning` | 0.0653 |
| 4 | `stories` | 0.0515 |
| 5 | `parking` | 0.0486 |

The analysis indicates that property area is the strongest predictor of price,
followed by bathrooms, air conditioning, stories, and parking.

## Visualizations

The notebook generates the following charts:

- `charts/chart1_price_distribution.png`
- `charts/chart2_correlation_heatmap.png`
- `charts/chart3_actual_vs_predicted.png`
- `charts/chart4_feature_importance.png`
- `charts/chart5_price_vs_area.png`
- `charts/chart6_model_comparison.png`
- `charts/chart7_residual_analysis.png`

## Repository Structure

```text
.
|-- Housing.csv
|-- README.md
|-- analysis.ipynb
|-- summary.pdf
`-- charts/
    |-- chart1_price_distribution.png
    |-- chart2_correlation_heatmap.png
    |-- chart3_actual_vs_predicted.png
    |-- chart4_feature_importance.png
    |-- chart5_price_vs_area.png
    |-- chart6_model_comparison.png
    `-- chart7_residual_analysis.png
```

## Requirements

Install the required Python packages before running the notebook:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to Run

Start Jupyter Notebook or JupyterLab from the project directory:

```bash
jupyter notebook
```

Then open and run:

```text
analysis.ipynb
```

The notebook reads `Housing.csv` and writes chart images into the `charts/`
directory.

## Notes and Future Improvements

The dataset is small, with 545 rows, so model generalization may be limited.
Possible improvements include:

- Hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`.
- Additional models such as Ridge, Lasso, XGBoost, or Gradient Boosting.
- Feature engineering such as price per square foot or amenity counts.
- More robust validation with repeated cross-validation.
- Saving the best trained model with `joblib` for reuse.
