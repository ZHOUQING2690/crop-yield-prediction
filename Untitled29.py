#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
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
from pyecharts.charts import Bar
from pyecharts import options as opts

# 中文：Windows 本地可用；部署 streamlit 时这两行注释掉
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 读取数据 =====================
df = pd.read_csv("yield_df.csv")
print("原始数据形状：", df.shape)
print(df.info())
print(df.describe())

# ===================== 2. 预处理：缺失值、去重、IQR异常值 =====================
print("\n缺失值统计：")
print(df.isnull().sum())
df = df.drop_duplicates()
print("去重后形状：", df.shape)

target = "hg/ha_yield"
cat_cols = ["Area", "Item"]
num_cols = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]

# IQR 剔除产量异常值
Q1 = df[target].quantile(0.25)
Q3 = df[target].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
df = df[(df[target] >= lower) & (df[target] <= upper)]
print("剔除产量异常值后：", df.shape)

X = df[cat_cols + num_cols]
y = df[target]

# 划分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 数值流水线：中位数填充 + 标准化
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
# 类别流水线：众数填充 + 独热编码
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])

# ===================== 3. 5 个模型 =====================
models = {
    "线性回归": LinearRegression(),
    "KNN回归": KNeighborsRegressor(),
    "随机森林": RandomForestRegressor(random_state=42),
    "XGBoost": XGBRegressor(random_state=42),
    "LightGBM": LGBMRegressor(random_state=42, verbose=-1)
}

result_list = []
pred_dict = {}

for name, model in models.items():
    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", model)
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    pred_dict[name] = y_pred

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    result_list.append([name, r2, mae, mse, rmse])
    print(f"\n【{name}】")
    print(f"R2: {r2:.4f}, MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}")

res_df = pd.DataFrame(result_list, columns=["模型", "R2", "MAE", "MSE", "RMSE"])
print("\n===== 全部模型汇总 =====")
print(res_df)

# ===================== 4. Matplotlib 绘图 =====================
# 图1：R2、RMSE 对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(res_df["模型"], res_df["R2"], color="#4472C4")
ax1.set_title("各模型 R2 对比")
ax1.set_ylim(0, 1)
ax2.bar(res_df["模型"], res_df["RMSE"], color="#ED7D31")
ax2.set_title("各模型 RMSE 对比")
plt.tight_layout()
plt.savefig("model_compare.png", dpi=300)
plt.show()

# 图2：LightGBM 真实 vs 预测
best_pred = pred_dict["LightGBM"]
plt.figure(figsize=(6, 5))
plt.scatter(y_test, best_pred, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("真实产量")
plt.ylabel("预测产量")
plt.title("LightGBM：真实值 vs 预测值")
plt.savefig("true_pred.png", dpi=300)
plt.show()

# 图3：产量分布直方图
plt.figure(figsize=(6, 4))
plt.hist(df[target], bins=30, color="#5B9BD5", alpha=0.7)
plt.title("农作物产量分布")
plt.xlabel("产量 hg/ha")
plt.savefig("yield_dist.png", dpi=300)
plt.show()

# ===================== 5. Pyecharts 交互式图 =====================
bar = Bar()
bar.add_xaxis(list(res_df["模型"]))
bar.add_yaxis("R2", list(res_df["R2"]))
bar.add_yaxis("RMSE", list(res_df["RMSE"]))
bar.set_global_opts(
    title_opts=opts.TitleOpts(title="模型指标对比"),
    yaxis_opts=opts.AxisOpts(name="数值")
)
bar.render("model_compare.html")
print("已生成交互式网页 model_compare.html")

# ===================== 6，随机森林特征重要性 =======================
rf_pipe = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestRegressor(random_state=42))
])
rf_pipe.fit(X_train, y_train)
rf_model = rf_pipe.named_steps["model"]

# 拿到预处理之后全部特征名
cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
cat_feature_names = cat_encoder.get_feature_names_out(cat_cols)
all_feature_names = np.concatenate([num_cols, cat_feature_names])

importances = rf_model.feature_importances_

# 打包成 (名称, 重要性)，排序，取前15
feat_importance = pd.DataFrame({
    "feature": all_feature_names,
    "importance": importances
}).sort_values("importance", ascending=False).head(15)

plt.figure(figsize=(10, 5))
plt.barh(feat_importance["feature"], feat_importance["importance"], color="#5B9BD5")
plt.gca().invert_yaxis()  # 最重要的放最上面
plt.title("随机森林 - 前15个特征重要性")
plt.xlabel("重要性")
plt.tight_layout()
plt.savefig("feature_importance_top15.png", dpi=300)
plt.show()


# In[ ]:




