# 导入必要的库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============= 1. 加载数据 =============
iris = load_iris()
X = iris.data  # 特征：花萼长度、花萼宽度、花瓣长度、花瓣宽度
y = iris.target  # 标签：山鸢尾(0)、变色鸢尾(1)、维吉尼亚鸢尾(2)

# 转换为DataFrame便于查看
df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y
df['target_name'] = df['target'].apply(lambda x: iris.target_names[x])

print("数据前5行：")
print(df.head())
print(f"\n数据集大小：{df.shape}")
print(f"类别分布：\n{df['target_name'].value_counts()}")

# ============= 2. 划分训练集和测试集 =============
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\n训练集大小：{X_train.shape[0]}")
print(f"测试集大小：{X_test.shape[0]}")

# ============= 3. 训练决策树模型 =============
# 创建模型（使用基尼系数，最大深度限制为3，避免过拟合）
model = DecisionTreeClassifier(
    criterion='gini',  # 也可用'entropy'
    max_depth=3,
    random_state=42
)
model.fit(X_train, y_train)

# ============= 4. 模型预测与评估 =============
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n模型准确率：{accuracy:.4f}")
print("\n详细分类报告：")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# # ============= 5. 可视化决策树 =============
plt.figure(figsize=(20, 10))
plot_tree(
     model,
     feature_names=iris.feature_names,
     class_names=iris.target_names,
     filled=True,
     rounded=True,
     fontsize=12
   )
plt.title("鸢尾花分类决策树", fontsize=16)
plt.show()

# # ============= 6. 特征重要性 =============
feature_importance = pd.DataFrame({
     'feature': iris.feature_names,
     'importance': model.feature_importances_
 }).sort_values('importance', ascending=False)

print("\n特征重要性：")
print(feature_importance)

# # 可视化特征重要性
plt.figure(figsize=(8, 5))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('重要性')
plt.title('决策树特征重要性')
plt.show()
