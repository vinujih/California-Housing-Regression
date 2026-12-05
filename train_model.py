
# ==========================================
# CALIFORNIA HOUSING PRICE PREDICTION
# Decision Tree Regression
# ==========================================

import numpy as np
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# ==========================================
# 1. LOAD THE DATASET
# ==========================================

print("Loading California Housing dataset...")

housing = fetch_california_housing(as_frame=True)

X = housing.data
y = housing.target

print("\nDataset loaded successfully!")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFirst five rows:")
print(X.head())

print("\nTarget variable:")
print(y.head())


# ==========================================
# 2. SPLIT THE DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 3. BUILD PREPROCESSING PIPELINE
# ==========================================

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", DecisionTreeRegressor(random_state=42))
])


# ==========================================
# 4. PERFORM 5-FOLD CROSS-VALIDATION
# ==========================================

print("\nPerforming 5-Fold Cross-Validation...")

scoring = {
    "MSE": "neg_mean_squared_error",
    "MAE": "neg_mean_absolute_error",
    "R2": "r2"
}

cv_results = cross_validate(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring=scoring,
    n_jobs=-1
)

mse_scores = -cv_results["test_MSE"]
mae_scores = -cv_results["test_MAE"]
rmse_scores = np.sqrt(mse_scores)
r2_scores = cv_results["test_R2"]

print("\n5-Fold Cross-Validation Results")

print("Average MSE:", np.mean(mse_scores))
print("Average RMSE:", np.mean(rmse_scores))
print("Average MAE:", np.mean(mae_scores))
print("Average R2:", np.mean(r2_scores))


# ==========================================
# 5. PERFORM GRID SEARCH CV
# ==========================================

print("\nStarting GridSearchCV...")

param_grid = {
    "regressor__max_depth": [None, 10, 20],
    "regressor__min_samples_split": [2, 10, 20],
    "regressor__min_samples_leaf": [1, 2, 5]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation RMSE:")
print(-grid_search.best_score_)


# ==========================================
# 6. EVALUATE THE BEST MODEL
# ==========================================

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nFinal Test Set Evaluation")

print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)
print("R2 Score:", r2)


# ==========================================
# 7. TRAIN FINAL MODEL ON FULL DATASET
# ==========================================

print("\nTraining final model on full dataset...")

final_model = grid_search.best_estimator_

final_model.fit(X, y)


# ==========================================
# 8. SAVE THE MODEL USING JOBLIB
# ==========================================

joblib.dump(final_model, "model.joblib")

print("\nModel saved successfully as model.joblib")

print("\nPROJECT TRAINING COMPLETED!")
