'''
鸢尾花分类

(1) 任务描述：根据鸢尾花的花萼和花瓣的长度与宽度，自动识别其种类（Setosa, Versicolour, Virginica）。

(2) 数据集：Iris Dataset (在 sklearn.datasets 中)。

(3) 学习目标：

① 数据探索和可视化：尝试使用散点图矩阵或箱线图，观察不同类别的花在特征上的差异。

② 实现并训练一个分类模型。

③ 使用 准确率（Accuracy）、混淆矩阵（Confusion Matrix） 来评估模型。

④ 进阶：尝试使用 K近邻（K-NN） 和 支持向量机（SVM）等，比较不同分类器的性能。

要求：完整的实验报告记录，涵盖算法原理介绍、伪代码、以及实验结果与分析，同时代码及结果运行记录截图附后。'''


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import pandas as pd


# 1. 加载数据
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names


# 2. 可视化：散点图矩阵
df = pd.DataFrame(X, columns=feature_names)
df["target"] = y
df["species"] = df["target"].map({0: "Setosa", 1: "Versicolour", 2: "Virginica"})
sns.pairplot(df, hue="species")
plt.show()


# 3. 箱线图可视化
df.boxplot(by="target", figsize=(12, 6))
plt.title("Boxplot by Class")
plt.suptitle("")
plt.show()


# 4. 划分训练集与测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# 5. 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 6. KNN 分类
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
y_pred_knn = knn.predict(X_test_scaled)

acc_knn = accuracy_score(y_test, y_pred_knn)
cm_knn = confusion_matrix(y_test, y_pred_knn)

print("===== KNN =====")
print("Accuracy:", acc_knn)
print("Confusion Matrix:\n", cm_knn)


# 7. SVM 分类
svm = SVC(kernel='rbf')
svm.fit(X_train_scaled, y_train)
y_pred_svm = svm.predict(X_test_scaled)

acc_svm = accuracy_score(y_test, y_pred_svm)
cm_svm = confusion_matrix(y_test, y_pred_svm)

print("\n===== SVM =====")
print("Accuracy:", acc_svm)
print("Confusion Matrix:\n", cm_svm)
