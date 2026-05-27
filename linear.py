'''
糖尿病进展预测

(1) 任务描述：根据患者的年龄、性别、BMI、血压等生理指标，预测一年后糖尿病疾病的进展指数。

(2) 数据集：Diabetes Dataset(在 sklearn.datasets 中) 

(3) 学习目标：

① 数据标准化/归一化：了解为什么对于回归问题，特别是使用基于距离的模型时，需要标准化特征（使用 StandardScaler）。

② 实现并训练线性回归模型。

③ 可视化结果：绘制“真实值”与“预测值”的散点图。理想情况下，点应分布在一条对角线附近。

④ 使用 均方误差（MSE） 和 R² 分数 评估模型性能。

⑤ 进阶：尝试使用岭回归（Ridge） 或拉索回归（Lasso），并观察正则化对模型的影响。


要求：完整的实验报告记录，涵盖算法原理介绍、伪代码、以及实验结果与分析，同时代码及结果运行记录截图附后。
'''

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score


# 1. 加载数据
data = load_diabetes()
X = data.data
y = data.target

# 划分训练集和测试集（80% / 20%）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 2. 数据标准化（非常重要）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 3. 线性回归训练
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_linear = lr.predict(X_test_scaled)

# 性能评估
mse_lr = mean_squared_error(y_test, y_pred_linear)
r2_lr = r2_score(y_test, y_pred_linear)

print("===== Linear Regression =====")
print("MSE:", mse_lr)
print("R2:", r2_lr)

# 可视化
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred_linear)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linewidth=2)
plt.xlabel("true value")
plt.ylabel("predicted value")
plt.title("linear regression")
plt.show()


# 4. 岭回归 Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)

mse_ridge = mean_squared_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)

print("\n===== Ridge Regression =====")
print("MSE:", mse_ridge)
print("R2:", r2_ridge)

# 可视化
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred_ridge)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linewidth=2)
plt.xlabel("true value")
plt.ylabel("predicted value")
plt.title("Ridge regression")
plt.show()


# 5. Lasso 回归
lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)

mse_lasso = mean_squared_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)

print("\n===== Lasso Regression =====")
print("MSE:", mse_lasso)
print("R2:", r2_lasso)

# 可视化
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred_lasso)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         linewidth=2)
plt.xlabel("true value")
plt.ylabel("predicted value")
plt.title("lasso regression")
plt.show()