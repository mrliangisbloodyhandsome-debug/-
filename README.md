# 机器学习基础算法实验集


本项目整理了四个基于 Python 的机器学习实验脚本。项目内容覆盖分类、回归、聚类和高维数据降维。代码主要使用 `scikit-learn`、`matplotlib`、`seaborn`、`tensorflow.keras.datasets`、`scikit-fuzzy` 和 `scikit-image` 完成数据加载、特征处理、模型训练、指标评估和结果可视化。

本项目目前更像一个机器学习基础实验集合。项目没有提供统一的命令行入口，也没有封装成生产环境中的模型服务。项目的价值在于展示多个常见机器学习任务的完整实验流程。

## 项目文件说明

| 文件 | 作用 |
| --- | --- |
| `knn.py` | 该脚本使用 `sklearn.datasets` 中的 Iris 数据集完成鸢尾花分类实验。脚本先使用散点图矩阵和箱线图观察花萼、花瓣特征与类别之间的关系。脚本随后对特征进行标准化，并分别训练 KNN 分类器和 RBF 核 SVM 分类器。脚本最后使用准确率和混淆矩阵评估两个模型。 |
| `linear.py` | 该脚本使用 `sklearn.datasets` 中的 Diabetes 数据集完成糖尿病进展预测实验。脚本将数据划分为训练集和测试集，并使用 `StandardScaler` 处理特征。脚本分别训练线性回归、岭回归和 Lasso 回归模型。脚本使用 MSE 和 R² 分数评估模型，并绘制真实值与预测值的散点图。 |
| `kmeans&fcm.py` | 该脚本使用 Iris 数据集比较 K-Means 和 FCM 模糊 C 均值聚类。脚本使用轮廓系数评估聚类结果，并绘制三组聚类结果对比图。脚本还包含一个图像分割验证部分。该部分会读取本地 `image.png`，但是当前仓库没有包含这个图片文件，所以这部分默认会触发文件缺失错误。 |
| `pca.py` | 该脚本比较高维图像数据上的降维效果。脚本在主流程中加载 MNIST 和 CIFAR-10 数据集，并将图像展平成向量。脚本比较原始特征、PCA 降维特征和 SelectKBest 特征选择后的 KNN 分类效果。脚本记录分类准确率和交叉验证耗时，并绘制折线图。脚本中导入了 20 Newsgroups 文本数据相关工具，但是当前主流程没有实际运行文本数据实验。 |

## 结果图片说明

| 图片 | 内容 |
| --- | --- |
| `knn result1.png` | 该图片展示 Iris 数据集的散点图矩阵。图片用不同颜色区分 Setosa、Versicolour 和 Virginica 三类鸢尾花。 |
| `knn result2.png` | 该图片展示 Iris 数据集不同类别下各特征的箱线图。图片可以帮助观察不同类别在花萼和花瓣特征上的分布差异。 |
| `linear1.png` | 该图片展示线性回归模型在 Diabetes 测试集上的真实值与预测值关系。图片中的对角线表示理想预测位置。 |
| `pca.png` | 该图片记录 `pca.py` 的一次终端运行结果。图片中包含 MNIST 和 CIFAR-10 上原始特征、PCA 和 SelectKBest 的准确率与耗时信息。 |
| `pca_mnist_acc.png` | 该图片展示 MNIST 上不同降维方式对应的 KNN 分类准确率。该次结果中，PCA 50 维、100 维和 200 维的准确率分别约为 0.9515、0.9507 和 0.9467。 |
| `pca_mnist_time.png` | 该图片展示 MNIST 上不同特征处理方式对应的交叉验证耗时。该次结果中，原始特征耗时约为 15.3650 秒。 |
| `pca_cifar10_acc.png` | 该图片展示 CIFAR-10 上不同降维方式对应的 KNN 分类准确率。该次结果中，PCA 50 维的准确率约为 0.3936，原始特征的准确率约为 0.3310。 |
| `pca_cifar10_time.png` | 该图片展示 CIFAR-10 上不同特征处理方式对应的交叉验证耗时。该次结果中，原始特征耗时约为 36.7395 秒。 |

## 可以展示的能力

本项目可以展示一个基础但完整的机器学习实验流程。项目代码覆盖数据加载、数据标准化、特征可视化、模型训练、模型评估和实验结果记录。

本项目可以展示对监督学习和无监督学习的练习。分类脚本使用 KNN 和 SVM，回归脚本使用线性回归、岭回归和 Lasso，聚类脚本使用 K-Means 和 FCM。

本项目可以展示对高维数据处理的初步探索。降维脚本比较 PCA 和 SelectKBest 对 KNN 分类准确率与运行时间的影响。

## 运行方式

本项目需要 Python 环境。项目代码依赖以下常见库：

```bash
pip install numpy matplotlib seaborn pandas scikit-learn tensorflow scikit-fuzzy scikit-image
```

用户可以分别运行每个实验脚本：

```bash
python knn.py
python linear.py
python "kmeans&fcm.py"
python pca.py
```

`pca.py` 会加载 MNIST 和 CIFAR-10 数据集。该脚本的运行时间会受到网络、硬件和本地缓存状态影响。

`kmeans&fcm.py` 的图像分割部分需要本地存在 `image.png`。用户如果只想运行 Iris 聚类对比，可以先注释掉图像分割验证部分。

