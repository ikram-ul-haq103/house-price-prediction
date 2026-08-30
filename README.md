# 🏠 House Price Prediction

An advanced **Machine Learning regression project** that predicts house prices using property characteristics and engineered features.

## 🚀 Features

* Data cleaning & missing-value handling
* IQR-based outlier detection
* Feature engineering
* Categorical encoding & feature scaling
* 4 regression models
* 5-Fold Cross Validation
* Model comparison
* Feature importance analysis
* Residual analysis
* Trained model saved with Joblib

## 🤖 Models

* Linear Regression
* Decision Tree
* Random Forest
* Gradient Boosting

## 📊 Results

| Model                |       MAE |      RMSE |         R² |
| -------------------- | --------: | --------: | ---------: |
| 🥇 Gradient Boosting | 10,639.61 | 13,635.29 | **98.79%** |
| Random Forest        | 12,676.34 | 15,256.13 |     98.48% |
| Decision Tree        | 16,600.00 | 25,994.23 |     95.60% |
| Linear Regression    | 30,549.11 | 43,987.92 |     87.40% |

**Best Model:** Gradient Boosting
**R² Score:** 0.9879
**5-Fold CV R²:** 0.9195
**Training Samples:** 77
**Testing Samples:** 20
**Features:** 13

## ⚙️ Feature Engineering

Created features including:

* `Size_per_Room`
* `Age_Group`
* `Distance_Category`
* `Large_House`
* `Rooms_Parking`
* `School_Size`

## 📈 Visualizations

* Actual vs Predicted Prices
* Residual Plot
* Model Comparison
* Feature Importance

## 🛠️ Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `Matplotlib` · `Joblib`

## ▶️ Run

```bash
pip install -r requirements.txt
python house_price_prediction.py
```

## 📂 Output

```text
models/best_house_price_model.pkl
house_price_predictions.csv
model_comparison.csv
images/
```

## 👨‍💻 Author

**Ikram Ul Haq**
Machine Learning & AI Engineer
