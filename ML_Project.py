import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

lr = LinearRegression()
df = pd.read_csv("./data/Student Social Media And Mental Health Impact.csv")
# print(df.shape)
# print(df.head(5))
# print(df.isnull().sum())
# print(df.describe())

# === EDA ===
# sns.histplot(df["Mental_Health_Score"], kde=True)

# plt.show()

# sns.heatmap(df.corr(numeric_only=True), annot=True)
# plt.show()

# print(df["Stress_Level"].unique())
# order = ["Low", "Medium", "High", "Very High"]
# sns.boxenplot(x="Stress_Level", y="Mental_Health_Score", data=df, order=order)
# plt.show()

# sns.scatterplot(x="Avg_Daily_Usage_Hours", y="Mental_Health_Score", data=df)
# plt.show()

# sns.scatterplot(x="Sleep_Hours_Per_Night", y="Mental_Health_Score", data=df)
# plt.show()

# sns.countplot(x='Most_Used_Platform',data=df,order=df["Most_Used_Platform"].value_counts().index)
# plt.show()

# CHECKING OUTLIERS
num_features = df.select_dtypes(include="number")
# print(num_features)

# Q1 = num_features.quantile(0.25)
# Q3 = num_features.quantile(0.75)

# IQR = Q3 - Q1

# lower_bound = Q1 - 1.5 * IQR
# upper_bound = Q3 + 1.5 * IQR

# outliers = (num_features < lower_bound) | (num_features > upper_bound)

# print(outliers.sum())

# === cleaning data ===
# 1 drop duplicates
df = df.drop_duplicates()

# 2 converting negative or unrealistic values to realistic values

df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)
# print(df.head(5))

# checking skewness
num_cols = df.select_dtypes(include="number")
# if it's near to zero data is centeralized
# if negative left skewed
# if positive right skewed
# print(num_cols.skew())

# feature engineering
# we went from 111 raw categories to 11 manageable ones
# 10 most frequent countries and 11th other
top_countries = df["Country"].value_counts().index[:10].tolist()


def group_countries(country):
    if country in top_countries:
        return country
    else:
        return "Other"


df["Group_Country"] = df["Country"].apply(group_countries)

# print(df["Group_Country"].value_counts())

# encoding strategy
# train-test split

skewed_col = ["Study_Hours"]
other_numeric_cols = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ordinal_col = ["Stress_Level"]
normal_col = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Group_Country",
]
feature_col = skewed_col + other_numeric_cols + ordinal_col + normal_col
X = df[feature_col]
y = df["Mental_Health_Score"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# pipeline
# skewed features
skew_pipeline = Pipeline(
    steps=[
        ("log_transform", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ]
)

# numeric features
plain_numeric_pipeline = Pipeline(steps=[("scale", StandardScaler())])

# ordinal
ordinal_pipeline = Pipeline(
    steps=[
        ("encode", OrdinalEncoder(categories=[["Low", "Medium", "High", "Very High"]]))
    ]
)

# Nominal Features
nominal_pipeline = Pipeline(steps=[("encode", OneHotEncoder(handle_unknown="ignore"))])


prepocessor = ColumnTransformer(
    transformers=[
        ("Skewed_Pipeline", skew_pipeline, skewed_col),
        ("Plain_Numeric", plain_numeric_pipeline, other_numeric_cols),
        ("Ordinal", ordinal_pipeline, ordinal_col),
        ("Normal", nominal_pipeline, normal_col),
    ]
)

# build a pipeline
lr_pipeline = Pipeline(
    steps=[("preprocessor", prepocessor), ("regressor", LinearRegression())]
)

lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)
lr_preds_train = lr_pipeline.predict(X_train)

lr_r2_testing = r2_score(y_test, lr_preds)
lr_r2_training = r2_score(y_train, lr_preds_train)
lr_mae = mean_absolute_error(y_test, lr_preds)


print(f"Accuracy of training {lr_r2_training}")
print(f"Accuracy of testing {lr_r2_testing}")

# random forest
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", prepocessor),
        ("random forest", RandomForestRegressor(random_state=42)),
    ]
)
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)
rf_preds_train = rf_pipeline.predict(X_train)

rf_r2_testing = r2_score(y_test, rf_preds)
rf_r2_training = r2_score(y_train, rf_preds_train)
rf_mae = mean_absolute_error(y_test, rf_preds)

print(f"Accuracy of training {rf_r2_training}")
print(f"Accuracy of testing {rf_r2_testing}")
print(f"MAE :{rf_mae}")

param_grid = {
    "random forest__n_estimators": [100, 200, 300],
    "random forest__max_depth": [5, 10, 15],
    "random forest__min_samples_split": [2, 5, 10],
    "random forest__min_samples_leaf": [1, 2, 4],
}

random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_grid,
    n_iter=15,
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
)

random_search.fit(X_train, y_train)

# Calculate RMSE for Linear Regression
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))

# Calculate RMSE for default Random Forest
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))

# Calculate RMSE for tuned Random Forest
rf_tuned_preds = random_search.best_estimator_.predict(X_test)
rf_tuned_rmse = np.sqrt(mean_squared_error(y_test, rf_tuned_preds))
rf_tuned_training_preds = random_search.best_estimator_.predict(X_train)
r2_tuned_training = r2_score(y_train, rf_tuned_training_preds)
rf_tuned_mae = mean_absolute_error(y_test, rf_tuned_preds)
rf_tuned_r2 = r2_score(y_test, rf_tuned_preds)


# Create a DataFrame to consolidate results
results = pd.DataFrame(
    {
        "Model": [
            "Linear Regression",
            "Random Forest (default)",
            "Random Forest (tuned)",
        ],
        "R2": [lr_r2_testing, rf_r2_testing, rf_tuned_r2],
        "Training R2": [lr_r2_training, rf_r2_training, r2_tuned_training],
        "MAE": [lr_mae, rf_mae, rf_tuned_mae],
        "RMSE": [lr_rmse, rf_rmse, rf_tuned_rmse],
    }
)

print(results)


joblib.dump(rf_pipeline, "Mental_Health_Model.pkl")
