# Task 6: House Price Prediction

**Intern:** Junaid Ahmad

**Internship:** DevelopersHub Corporation — AI/ML Engineering Internship

## Objective

Predict house prices using property features such as size, bedrooms, bathrooms, and location.

## Dataset

- **Source:** House Price Prediction dataset (King County, WA — Seattle area house sales, originally distributed on Kaggle), loaded directly from a public CSV mirror — no Kaggle account or manual download needed.
- **Records:** ~21,600 home sales
- **Missing values:** None found

## Features Used

| Feature | Description |
|---|---|
| `sqft_living` | Living area (size, sq ft) |
| `sqft_lot` | Lot size (sq ft) |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `floors` | Number of floors |
| `condition` | Condition rating |
| `grade` | Construction/design quality grade |
| `yr_built` | Year built |
| `lat`, `long` | Latitude / longitude (location) |
| `zipcode` (encoded) | Top 10 most common zipcodes one-hot encoded; remaining zipcodes grouped as "Other" (location) |

**Target:** `price`

## Preprocessing

- **Location handling:** Latitude/longitude were used directly as numeric features, and `zipcode` was one-hot encoded — keeping the 10 most frequent zipcodes as their own categories and grouping the remaining ~60 into a single "Other" category, so location information is retained without exploding the feature space.
- **Feature scaling:** All features were standardized with `StandardScaler` (fit on the training set, applied to the test set) before training. This matters most for Linear Regression, since features like `sqft_living` (thousands) and `bathrooms` (small integers) are on very different scales; Gradient Boosting doesn't require scaling but isn't hurt by it.
- **Train/test split:** 80% train / 20% test, `random_state=42` for reproducibility.

## Models

Two regression models were trained and compared on the same data:

1. **Linear Regression** — simple, interpretable baseline.
2. **Gradient Boosting Regressor** (`n_estimators=200`, `learning_rate=0.1`, `max_depth=4`, `random_state=42`) — tree-based, captures non-linear relationships between features and price.

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | $135,222 | $229,925 | 0.6503 |
| Gradient Boosting | $80,431 | $163,228 | 0.8238 |

**Gradient Boosting clearly outperforms Linear Regression** on this dataset — roughly 40% lower MAE and notably higher R². This is expected: house prices don't scale linearly with size/location (e.g. diminishing returns on extra bedrooms, sharp neighborhood premiums), which a tree-based model captures better than a straight-line fit.

## Visualizations

- **Price distribution** — histogram showing the (right-skewed) spread of sale prices.
- **Size vs. price** — scatter plot of living area against price.
- **Price by bedroom count** — box plots showing how price varies across common bedroom counts.
- **Actual vs. predicted price** — side-by-side scatter plots for both models against a "perfect prediction" diagonal, making the accuracy gap between models visually clear.
- **Feature importance** — bar chart of the Gradient Boosting model's top contributing features.

## Key Findings

- **Top predictors (Gradient Boosting):** `grade` (≈35% importance) and `sqft_living` (≈32%) dominate, followed by `lat` (≈17%) and `long` (≈8%) — meaning **size and location together explain the large majority of price variation**, with construction/design quality (`grade`) mattering as much as raw square footage.
- `yr_built`, `sqft_lot`, and `bathrooms` contribute modestly; `condition` and bedroom count contribute the least on their own.
- Linear Regression's lower R² (0.65 vs. 0.82) confirms that price isn't a simple linear function of these features — supporting the choice to compare against a non-linear model.

## Files

- `task6_house_price_prediction.ipynb` — full notebook (preprocessing, both models, evaluation, visualizations) — pre-executed with outputs included
- `README_Task6_House_Price_Prediction.md` — this file

## How to Run

1. Open the notebook in Jupyter, VS Code, or Kaggle Notebooks.
2. Run all cells top to bottom. The dataset downloads automatically from a public URL — no Kaggle API key or local file needed.
3. No special setup required beyond standard libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.

## Possible Improvements

- Use full zipcode one-hot encoding (or target/frequency encoding) instead of "top 10 + Other" if a larger feature space is acceptable.
- Try hyperparameter tuning (grid/random search) on the Gradient Boosting model.
- Add interaction features (e.g. price per sqft by neighborhood) or polynomial terms to help Linear Regression close some of the gap.
- Compare against other tree-based models (Random Forest, XGBoost, LightGBM) for a broader benchmark.
