import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn import datasets
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import skfuzzy as fuzz
from skimage import io, color
import os


# 定义函数：将类别标签转换为软隶属度矩阵
def labels_to_membership(labels, n_clusters):
    n_samples = len(labels)
    membership = np.zeros((n_clusters, n_samples))
    
    for i in range(n_samples):
        membership[labels[i], i] = 1.0
    
    # 添加一些噪声使其变成软隶属度
    membership += 0.1 * np.random.random(membership.shape)
    membership /= membership.sum(axis=0)  # 归一化
    
    return membership


# 1️.选择聚类评价标准：Silhouette Score（轮廓系数）
# 数值范围：[-1, 1]，越接近1表示聚类效果越好


# 加载模拟数据
dataset = datasets.load_iris()
X = dataset.data
y_true = dataset.target
n_clusters = len(np.unique(y_true))

print(f"数据集名称: Iris")
print(f"样本数: {X.shape[0]}, 特征数: {X.shape[1]}, 类别数: {n_clusters}")


# 2️.聚类算法1：K-Means

k = 4
kmeans = KMeans(n_clusters=k, random_state=42)
y_kmeans = kmeans.fit_predict(X)

silhouette_kmeans = silhouette_score(X, y_kmeans)
print(f"KMeans 轮廓系数: {silhouette_kmeans:.4f}")


# 3️.聚类算法2：FCM（模糊C均值）
#    先直接运行一次，然后用 KMeans 初始化中心再运行一次


# ----- FCM without initialization -----
cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
    X.T, c=k, m=2, error=0.005, maxiter=1000, init=None
)
# 将隶属度最高的类作为类别标签
y_fcm = np.argmax(u, axis=0)
silhouette_fcm = silhouette_score(X, y_fcm)
print(f"FCM（随机初始化）轮廓系数: {silhouette_fcm:.4f}")


# ----- FCM with KMeans centers initialization -----
kmeans_init = labels_to_membership(y_kmeans, k)
cntr_init = kmeans_init
cntr2, u2, _, _, _, _, _ = fuzz.cluster.cmeans(
      data=X.T, c=k, m=2, error=0.005, maxiter=1000, init=cntr_init
)
y_fcm_init = np.argmax(u2, axis=0)
silhouette_fcm_init = silhouette_score(X, y_fcm_init)
print(f"FCM（KMeans初始化）轮廓系数: {silhouette_fcm_init:.4f}")


# 4️.可视化结果对比

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='viridis')
plt.title(f"KMeans\nSilhouette={silhouette_kmeans:.3f}")

plt.subplot(1, 3, 2)
plt.scatter(X[:, 0], X[:, 1], c=y_fcm, cmap='viridis')
plt.title(f"FCM Random Init\nSilhouette={silhouette_fcm:.3f}")

plt.subplot(1, 3, 3)
plt.scatter(X[:, 0], X[:, 1], c=y_fcm_init, cmap='viridis')
plt.title(f"FCM KMeans Init\nSilhouette={silhouette_fcm_init:.3f}")

plt.tight_layout()
plt.show()


# 选做部分：图像分割验证


image_path = "image.png"  # 替换成你本地图片路径

if not os.path.exists(image_path):
    raise FileNotFoundError(f"图片文件未找到: {image_path}")

try:
    # 1️.读取图片
    image = io.imread(image_path)
    image = image[:, :, :3]
    # 转灰度并归一化到 [0,1]
    if image.ndim == 3:
        img_gray = color.rgb2gray(image)
    else:
        img_gray = image.astype(np.float32)
        img_gray = (img_gray - img_gray.min()) / (img_gray.max() - img_gray.min())

    h, w = img_gray.shape
    X_img = img_gray.reshape(-1, 1)  # 转为样本格式 (n_samples, n_features)

    # 2️.KMeans 图像分割
    n_clusters = 2
    kmeans_img = KMeans(n_clusters=n_clusters, random_state=42)
    labels_km = kmeans_img.fit_predict(X_img)
    seg_km = labels_km.reshape(h, w)

    # 3️.FCM 图像分割
    cntr_img, u_img, _, _, _, _, _ = fuzz.cluster.cmeans(
        data=X_img.T, c=n_clusters, m=2, error=0.005, maxiter=1000, init=None
    )
    labels_fcm = np.argmax(u_img, axis=0)
    seg_fcm = labels_fcm.reshape(h, w)

    # 4️.可视化对比
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img_gray, cmap='gray')
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(seg_km, cmap='viridis')
    axes[1].set_title("KMeans Segmentation")
    axes[1].axis('off')

    axes[2].imshow(seg_fcm, cmap='viridis')
    axes[2].set_title("FCM Segmentation")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

except Exception as e:
    print("⚠ 图像分割执行失败:", e)