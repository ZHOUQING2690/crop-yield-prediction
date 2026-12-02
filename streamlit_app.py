import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

st.set_page_config(page_title="Crop Yield Prediction", layout="wide")
st.title("🌾 Crop Yield Prediction")
st.write("Predict crop yield based on area, item, year, rainfall, pesticide usage and average temperature (hg/ha)")

@st.cache_resource
def prepare_all():
    df = pd.read_csv("yield_df.csv")
    target = "hg/ha_yield"
    cat_cols = ["Area", "Item"]
    num_cols = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
    all_cols = cat_cols + num_cols

    df = df.drop_duplicates()
    Q1 = df[target].quantile(0.25)
    Q3 = df[target].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df = df[(df[target] >= lower) & (df[target] <= upper)]

    X = df[all_cols]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    model_dict = {
        "Linear Regression": LinearRegression(),
        "KNN Regressor": KNeighborsRegressor(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "XGBoost": XGBRegressor(random_state=42),
        "LightGBM": LGBMRegressor(random_state=42, verbose=-1)
    }
    result_list = []
    pred_dict = {}
    pipe_dict = {}
    for name, model in model_dict.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        pred_dict[name] = y_pred
        pipe_dict[name] = pipe
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        result_list.append([name, r2, mae, mse, rmse])

    res_df = pd.DataFrame(result_list, columns=["Model", "R2", "MAE", "MSE", "RMSE"])

    # 特征重要性（还是数值特征）
    lgb_simple = LGBMRegressor(random_state=42, verbose=-1)
    lgb_simple.fit(X_train[num_cols], y_train)
    importance = lgb_simple.feature_importances_
    feature_names = num_cols

    return df, res_df, pred_dict, pipe_dict, X_test, y_test, importance, feature_names

df, res_df, pred_dict, pipe_dict, X_test, y_test, importance, feature_names = prepare_all()

st.sidebar.header("📝 Input Parameters")
area_list = sorted(df["Area"].unique())
item_list = sorted(df["Item"].unique())

# 模型下拉选择，默认 Random Forest
model_name = st.sidebar.selectbox(
    "选择预测模型",
    ["Random Forest", "Linear Regression", "KNN Regressor", "XGBoost", "LightGBM"],
    index=0
)

area = st.sidebar.selectbox("Area", area_list, index=area_list.index("Brazil"))
item = st.sidebar.selectbox("Item", item_list, index=item_list.index("Maize"))
year = st.sidebar.number_input("Year", min_value=1990, max_value=2013, value=2010)
rain = st.sidebar.number_input("average_rain_fall_mm_per_year", min_value=200.0, max_value=3500.0, value=1200.0)
pesticide = st.sidebar.number_input("pesticides_tonnes", min_value=0.0, max_value=500000.0, value=5000.0)
temp = st.sidebar.number_input("avg_temp", min_value=-5.0, max_value=35.0, value=24.0)

input_df = pd.DataFrame({
    "Area": [area],
    "Item": [item],
    "Year": [year],
    "average_rain_fall_mm_per_year": [rain],
    "pesticides_tonnes": [pesticide],
    "avg_temp": [temp]
})

selected_pipe = pipe_dict[model_name]
if st.sidebar.button("Predict"):
    with st.spinner("Predicting..."):
        pred = selected_pipe.predict(input_df)
    st.sidebar.success(f"✅【{model_name}】Predicted yield: {pred[0]:.2f} hg/ha")

st.subheader("📊 Model Evaluation Table")
st.dataframe(res_df, use_container_width=True)

st.subheader("📈 Model Metrics Comparison")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(res_df["Model"], res_df["R2"], color="#4472C4")
ax1.set_title("R2 of each model")
ax1.set_ylim(0, 1)
ax2.bar(res_df["Model"], res_df["RMSE"], color="#ED7D31")
ax2.set_title("RMSE of each model")
plt.tight_layout()
st.pyplot(fig)

# 根据选中模型切换真实vs预测图
st.subheader(f"📉 {model_name}: True vs Predicted")
fig2, ax = plt.subplots(figsize=(6, 5))
y_pred_sel = pred_dict[model_name]
ax.scatter(y_test, y_pred_sel, alpha=0.5)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
ax.set_xlabel("True yield")
ax.set_ylabel("Predicted yield")
ax.set_title(f"{model_name}: True vs Predicted")
st.pyplot(fig2)

st.subheader("📊 Yield Distribution Histogram")
fig3, ax3 = plt.subplots(figsize=(6, 4))
ax3.hist(df["hg/ha_yield"], bins=30, color="#5B9BD5", alpha=0.7)
ax3.set_title("Crop Yield Distribution")
ax3.set_xlabel("Yield hg/ha")
st.pyplot(fig3)

st.subheader("📊 Feature Importance (Numeric Features)")
fig4, ax4 = plt.subplots(figsize=(10, 5))
sorted_idx = np.argsort(importance)
ax4.barh(np.array(feature_names)[sorted_idx], importance[sorted_idx], color="#3498db")
ax4.set_xlabel("Importance Score")
ax4.set_title("Feature importance for crop yield")
plt.tight_layout()
st.pyplot(fig4)
