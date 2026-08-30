# ============================================================
# 🏠 HOUSE PRICE PREDICTION - MACHINE LEARNING
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

DATA_PATH = "house_data.csv"
IMAGE_DIR = "images"
MODEL_DIR = "models"

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("🏠 HOUSE PRICE PREDICTION")
print("=" * 70)

print("\n📂 Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())


# ============================================================
# 3. DATA QUALITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("🔍 DATA QUALITY CHECK")
print("=" * 70)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicates
df.drop_duplicates(inplace=True)

print("Shape After Removing Duplicates:", df.shape)


# ============================================================
# 4. HANDLE MISSING VALUES
# ============================================================

numeric_columns = df.select_dtypes(include=np.number).columns

categorical_columns = df.select_dtypes(
    exclude=np.number
).columns

# Numeric → Median
for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# Categorical → Mode
for column in categorical_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].mode()[0])


print("\nMissing Values After Handling:")
print(df.isnull().sum())


# ============================================================
# 5. OUTLIER REMOVAL USING IQR
# ============================================================

print("\n" + "=" * 70)
print("📊 OUTLIER DETECTION")
print("=" * 70)

numeric_features = df.select_dtypes(include=np.number).columns

Q1 = df[numeric_features].quantile(0.25)
Q3 = df[numeric_features].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

before_outliers = len(df)

df = df[
    ~(
        (df[numeric_features] < lower_bound)
        | (df[numeric_features] > upper_bound)
    ).any(axis=1)
]

after_outliers = len(df)

print("Rows Before Outlier Removal:", before_outliers)
print("Rows After Outlier Removal:", after_outliers)
print("Outliers Removed:", before_outliers - after_outliers)


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 70)
print("⚙️ FEATURE ENGINEERING")
print("=" * 70)


# Size per room
if "Size" in df.columns and "Rooms" in df.columns:

    df["Size_per_Room"] = (
        df["Size"] /
        df["Rooms"].replace(0, np.nan)
    )

    df["Size_per_Room"] = df["Size_per_Room"].fillna(
        df["Size_per_Room"].median()
    )


# Age groups
if "Age" in df.columns:

    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[-1, 5, 15, 30, np.inf],
        labels=[
            "New",
            "Modern",
            "Old",
            "Very Old"
        ]
    )


# Distance category
if "Distance" in df.columns:

    df["Distance_Category"] = pd.cut(
        df["Distance"],
        bins=[-np.inf, 5, 15, 30, np.inf],
        labels=[
            "Very Near",
            "Near",
            "Far",
            "Very Far"
        ]
    )


# Luxury indicator
if "Size" in df.columns:

    size_threshold = df["Size"].median()

    df["Large_House"] = (
        df["Size"] > size_threshold
    ).astype(int)


# Parking + rooms interaction
if "Rooms" in df.columns and "Parking" in df.columns:

    df["Rooms_Parking"] = (
        df["Rooms"] * df["Parking"]
    )


# School + size interaction
if "School_Nearby" in df.columns and "Size" in df.columns:

    df["School_Size"] = (
        df["School_Nearby"] * df["Size"]
    )


print("\nNew Features Created:")

for column in df.columns:
    print("✔", column)


# ============================================================
# 7. TARGET & FEATURES
# ============================================================

TARGET = "Price"

if TARGET not in df.columns:
    raise ValueError(
        "❌ Target column 'Price' was not found in dataset."
    )

X = df.drop(columns=[TARGET])
y = df[TARGET]


print("\n" + "=" * 70)
print("🎯 FEATURE / TARGET SPLIT")
print("=" * 70)

print("Features:", list(X.columns))
print("Target:", TARGET)

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)


# ============================================================
# 8. IDENTIFY NUMERIC & CATEGORICAL FEATURES
# ============================================================

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()


print("\nNumeric Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)


# ============================================================
# 9. PREPROCESSING PIPELINE
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 10. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\n" + "=" * 70)
print("✂️ TRAIN / TEST SPLIT")
print("=" * 70)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ============================================================
# 11. MACHINE LEARNING MODELS
# ============================================================

models = {

    "Linear Regression":
        LinearRegression(),

    "Decision Tree":
        DecisionTreeRegressor(
            random_state=42,
            max_depth=10
        ),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42
        )
}


# ============================================================
# 12. MODEL TRAINING & EVALUATION
# ============================================================

results = []

trained_models = {}

print("\n" + "=" * 70)
print("🤖 MODEL TRAINING")
print("=" * 70)


for name, algorithm in models.items():

    print(f"\n🔄 Training {name}...")

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                algorithm
            )
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred
        )
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    # Cross Validation
    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    cv_mean = cv_scores.mean()

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "CV R2": cv_mean
    })

    trained_models[name] = pipeline

    print(f"MAE      : {mae:,.2f}")
    print(f"RMSE     : {rmse:,.2f}")
    print(f"R² Score : {r2:.4f}")
    print(f"CV R²    : {cv_mean:.4f}")


# ============================================================
# 13. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)


print("\n" + "=" * 70)
print("🏆 MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# 14. BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[
    best_model_name
]


print("\n" + "=" * 70)
print("🏆 BEST MODEL")
print("=" * 70)

print("Best Model:", best_model_name)

best_r2 = results_df.iloc[0]["R2 Score"]

print(f"Best R² Score: {best_r2:.4f}")


# ============================================================
# 15. BEST MODEL PREDICTIONS
# ============================================================

best_predictions = best_model.predict(
    X_test
)

final_mae = mean_absolute_error(
    y_test,
    best_predictions
)

final_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_predictions
    )
)

final_r2 = r2_score(
    y_test,
    best_predictions
)


print("\nFinal Model Performance:")
print("MAE :", final_mae)
print("RMSE:", final_rmse)
print("R²  :", final_r2)


# ============================================================
# 16. ACTUAL VS PREDICTED TABLE
# ============================================================

comparison = pd.DataFrame({

    "Actual Price":
        y_test.values,

    "Predicted Price":
        best_predictions,

    "Difference":
        y_test.values - best_predictions

})


print("\n" + "=" * 70)
print("📋 ACTUAL VS PREDICTED")
print("=" * 70)

print(
    comparison.head(20).to_string(
        index=False
    )
)


comparison.to_csv(
    "house_price_predictions.csv",
    index=False
)


# ============================================================
# 17. RESIDUAL ANALYSIS
# ============================================================

residuals = (
    y_test.values -
    best_predictions
)

print("\nResidual Mean:", residuals.mean())
print("Residual Std :", residuals.std())


# ============================================================
# 18. VISUALIZATION - ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.6
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title(
    f"Actual vs Predicted Prices - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    f"{IMAGE_DIR}/actual_vs_pred.png",
    dpi=300
)

plt.show()


# ============================================================
# 19. RESIDUAL PLOT
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.6
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")

plt.title("Residual Analysis")

plt.tight_layout()

plt.savefig(
    f"{IMAGE_DIR}/residual_plot.png",
    dpi=300
)

plt.show()


# ============================================================
# 20. MODEL COMPARISON VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["R2 Score"]
)

plt.xlabel("Models")
plt.ylabel("R² Score")

plt.title("Model Performance Comparison")

plt.xticks(
    rotation=20
)

plt.tight_layout()

plt.savefig(
    f"{IMAGE_DIR}/model_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# 21. FEATURE IMPORTANCE
# ============================================================

if hasattr(
    best_model.named_steps["model"],
    "feature_importances_"
):

    model = best_model.named_steps["model"]

    processor = (
        best_model
        .named_steps["preprocessor"]
    )

    feature_names = (
        processor
        .get_feature_names_out()
    )

    importances = (
        model.feature_importances_
    )

    feature_importance = pd.DataFrame({

        "Feature":
            feature_names,

        "Importance":
            importances

    }).sort_values(
        by="Importance",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("📊 FEATURE IMPORTANCE")
    print("=" * 70)

    print(
        feature_importance
        .head(15)
        .to_string(index=False)
    )


    plt.figure(figsize=(10, 7))

    top_features = (
        feature_importance
        .head(15)
        .sort_values(
            "Importance"
        )
    )

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.xlabel("Importance")
    plt.ylabel("Feature")

    plt.title(
        "Top 15 Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        f"{IMAGE_DIR}/feature_importance.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 22. SAVE BEST MODEL
# ============================================================

model_path = (
    f"{MODEL_DIR}/"
    "best_house_price_model.pkl"
)

joblib.dump(
    best_model,
    model_path
)

print("\n✅ Model saved to:")
print(model_path)


# ============================================================
# 23. SAVE MODEL RESULTS
# ============================================================

results_df.to_csv(
    "model_comparison.csv",
    index=False
)


# ============================================================
# 24. SAMPLE NEW HOUSE PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("🏠 SAMPLE HOUSE PREDICTION")
print("=" * 70)

# Automatically create sample using median/mode values

sample_house = {}

for column in X.columns:

    if column in numeric_features:

        sample_house[column] = (
            X_train[column].median()
        )

    else:

        sample_house[column] = (
            X_train[column].mode()[0]
        )


sample_df = pd.DataFrame(
    [sample_house]
)


sample_prediction = best_model.predict(
    sample_df
)


print("\nSample House:")
print(sample_df.to_string(index=False))

print(
    f"\n💰 Predicted House Price: "
    f"{sample_prediction[0]:,.2f}"
)


# ============================================================
# 25. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("🎉 PROJECT COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"""
Best Model      : {best_model_name}
MAE             : {final_mae:,.2f}
RMSE            : {final_rmse:,.2f}
R² Score        : {final_r2:.4f}

Features Used   : {X.shape[1]}
Training Samples: {len(X_train)}
Testing Samples : {len(X_test)}

Generated Files:
✔ house_price_predictions.csv
✔ model_comparison.csv
✔ models/best_house_price_model.pkl
✔ images/actual_vs_pred.png
✔ images/residual_plot.png
✔ images/model_comparison.png
✔ images/feature_importance.png
""")

print("=" * 70)
print("🚀 House Price Prediction v2.0")
print("=" * 70)