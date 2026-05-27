# -*- coding: utf-8 -*-
"""
高维数据维数约简实验脚本（改为使用真实高维数据集）
本版本使用三类实际常用高维数据：
1. MNIST（784 维）
2. CIFAR-10（3072 维）
3. 20 Newsgroups 文本数据（TF-IDF 特征，维度 10,000~100,000）
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml, fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist, cifar10
# 设置随机种子

RANDOM_STATE = 42

# -------------------------
# 1. 加载高维数据集
# -------------------------

def load_mnist(max_samples=None):
    """
    加载MNIST数据集
    """ 
    print("Loading MNIST (784 dims)...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.reshape((X_train.shape[0], -1))
    X_test = X_test.reshape((X_test.shape[0], -1))
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    if max_samples is not None:
        X_train,X_test ,y_train,y_test = X_train[:max_samples],X_test[:max_samples], y_train[:max_samples], y_test[:max_samples]
    name='mnist'
    X=np.concatenate((X_train,X_test))
    y=np.concatenate((y_train,y_test))
    X = StandardScaler().fit_transform(X)
    return X, y


def load_cifar10(max_samples=None):
    """
    加载CIFAR10数据集
    """
    print("Loading CIFAR-10 (3072 dims)...")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    X_train = X_train.reshape((X_train.shape[0], -1))
    X_test = X_test.reshape((X_test.shape[0], -1))
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    if max_samples is not None:
        X_train, y_train = X_train[:max_samples], y_train[:max_samples]
        X_test, y_test = X_test[:max_samples], y_test[:max_samples]
    name='cifar10'
    X=np.concatenate((X_train,X_test))
    y=np.concatenate((y_train,y_test))
    X = StandardScaler().fit_transform(X)
    return X, y


# -------------------------
# 2. 降维方法封装（适用于稠密与稀疏）
# -------------------------

def apply_pca(X, n_components):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(X.toarray() if hasattr(X, 'toarray') else X)
    return Xp, pca


def apply_select_kbest(X, y, k):
    sel = SelectKBest(score_func=f_classif, k=k)
    Xs = sel.fit_transform(X, y)
    return Xs, sel

# -------------------------
# 3. 分类实验
# -------------------------

def experiment_classification(X, y, dims=[50,100,200], n_neighbors=5):
    results = {}
    times = {}

    clf_knn = KNeighborsClassifier(n_neighbors=n_neighbors)

    print("Evaluating original data...")
    X_small = X #if X.shape[1] <= 5000 else X[:, :5000]  # 文本数据太高维，限制维度以避免过长时间
    t0 = time.time()
    orig = cross_val_score(clf_knn, X_small, y, cv=3).mean()
    t1 = time.time()
    print(f"Time elapsed: {t1-t0:.2f}s")
    results['original acc'] = orig
    times['original'] = t1 - t0
    #print("Original acc =", orig)

    for k in dims:
        print(f"PCA {k} dims...")
        t0 = time.time()
        Xp, _ = apply_pca(X_small, k)
        t1 = time.time()
        acc = cross_val_score(clf_knn, Xp, y, cv=3).mean()
        t2 = time.time()
        print(f"PCA Time elapsed: {t1-t0:.2f}s")
        print(f"cvs Time elapsed: {t2-t1:.2f}s")
        results[f'pca_{k} acc'] = acc
        times[f'pca_{k}'] = t2 - t1
        #print(f" PCA{k} acc =", acc)


    from sklearn.feature_selection import VarianceThreshold
    selector = VarianceThreshold()
    X_filtered = selector.fit_transform(X_small)
    for k in dims:
        print(f"SelectKBest {k} dims...")
        t0 = time.time()
        Xs, _ = apply_select_kbest(X_filtered, y, k)
        t1 = time.time()
        acc = cross_val_score(clf_knn, Xs, y, cv=3).mean()
        t2 = time.time()
        print(f"SelectKBest Time elapsed: {t1-t0:.2f}s")
        print(f"cvs Time elapsed: {t2-t1:.2f}s")
        results[f'sel_{k}'] = acc
        times[f'sel_{k}'] = t2 - t1
        #print(f" Sel{k} acc =", acc)

    return results, times


# -------------------------
# 4. 主流程
# -------------------------
if __name__ == '__main__':
    # 选择一个真实高维数据集
    X, y = load_mnist()            # 784 维
    res_mnist , t_mnist = experiment_classification(X, y, dims=[50,100,200], n_neighbors=11)

    print("=== MNIST Results ===")
    for k,v in res_mnist.items():
        print(k, ":", v)

    X, y = load_cifar10()          # 3072 维
    res_cifar10, t_cifar10 = experiment_classification(X, y, dims=[50,100,200], n_neighbors=11)

    print("=== CIFAR-10 Results ===")
    for k,v in res_cifar10.items():
        print(k, ":", v)
    
    # 绘制结果
    import matplotlib.pyplot as plt

    def plot_accuracy(results, data_name):
        dems = []
        accs = []

        # 遍历 items，按顺序添加
        for k, v in results.items():
            dems.append(k)
            accs.append(v)

        plt.figure(figsize=(10, 5))
        plt.plot(dems, accs, marker='o')
        for i in range(len(dems)):
            plt.text(dems[i], accs[i], f"{accs[i]:.4f}",
                ha='center', va='bottom', fontsize=10)

        plt.xlabel("method and dimensions")
        plt.ylabel("accuracy")
        plt.title("dimensionality reduction accuracy of {}".format(data_name))
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_time(times, data_name):
        dems = []
        ts = []

        for k, v in times.items():
            dems.append(k)
            ts.append(v)

        plt.figure(figsize=(10, 5))
        plt.plot(dems, ts, marker='o')
        for i in range(len(dems)):
            plt.text(dems[i], ts[i], f"{ts[i]:.4f}",
                    ha='center', va='bottom', fontsize=10)
        plt.xlabel("method and dimensions")
        plt.ylabel("time (s)")
        plt.title("dimensionality reduction time of {}".format(data_name))
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    plot_accuracy(res_mnist, "MNIST")
    plot_time(t_mnist, "MNIST")
    plot_accuracy(res_cifar10, "CIFAR-10")
    plot_time(t_cifar10, "CIFAR-10")


