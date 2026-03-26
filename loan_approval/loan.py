import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV


# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============= 1. 加载数据 =============
df = pd.read_csv('loan_approval.csv')
print("数据预览：")
print(df.head())
print(f"\n数据集大小：{df.shape}")
print(f"\n批准比例：{df['approved'].mean():.2%}")

# ============= 2. 特征与标签分离 =============
X = df.drop('approved', axis=1)
y = df['approved']

# ============= 3. 划分数据集 =============
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ============= 4. 基础模型训练 =============
base_model = DecisionTreeClassifier(random_state=42)
base_model.fit(X_train, y_train)

# 基础模型评估
y_pred_base = base_model.predict(X_test)
print("\n=== 基础模型表现 ===")
print(classification_report(y_test, y_pred_base))

# ============= 5. 尝试不同参数组合 =============
print("\n=== 不同参数组合测试 ===")

# 定义要测试的参数组合
param_combinations = [
    {'max_depth': 3, 'min_samples_leaf': 1, 'min_samples_split': 2, 'criterion': 'gini'},
    {'max_depth': 5, 'min_samples_leaf': 2, 'min_samples_split': 5, 'criterion': 'gini'},
    {'max_depth': 7, 'min_samples_leaf': 4, 'min_samples_split': 10, 'criterion': 'gini'},
    {'max_depth': 3, 'min_samples_leaf': 1, 'min_samples_split': 2, 'criterion': 'entropy'},
    {'max_depth': 5, 'min_samples_leaf': 2, 'min_samples_split': 5, 'criterion': 'entropy'},
    {'max_depth': 7, 'min_samples_leaf': 4, 'min_samples_split': 10, 'criterion': 'entropy'}
]

# 测试不同参数组合
for i, params in enumerate(param_combinations, 1):
    print(f"\n参数组合 {i}: {params}")
    model = DecisionTreeClassifier(random_state=42, **params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_test, y_pred)
    print(f"准确率: {accuracy:.4f}")
    print("分类报告:")
    print(classification_report(y_test, y_pred))
    print("混淆矩阵:")
    print(confusion_matrix(y_test, y_pred))

# ============= 6. 超参数调优（网格搜索）=============
param_grid = {
    'max_depth': [3, 5, 7, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'criterion': ['gini', 'entropy']
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,  # 5折交叉验证
    scoring='f1',  # 用F1分数作为优化目标
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print(f"\n最佳参数：{grid_search.best_params_}")
print(f"最佳交叉验证F1分数：{grid_search.best_score_:.4f}")

# ============= 7. 最优模型评估 =============
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)

print("\n=== 优化后模型表现 ===")
print(classification_report(y_test, y_pred_best))

# ============= 7. 混淆矩阵可视化 =============
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 基础模型混淆矩阵
ConfusionMatrixDisplay.from_estimator(
    base_model, X_test, y_test,
    display_labels=['拒绝', '批准'],
    cmap='Blues',
    ax=axes[0]
)
axes[0].set_title('基础模型混淆矩阵')

# 优化模型混淆矩阵
ConfusionMatrixDisplay.from_estimator(
    best_model, X_test, y_test,
    display_labels=['拒绝', '批准'],
    cmap='Greens',
    ax=axes[1]
)
axes[1].set_title('优化模型混淆矩阵')

plt.tight_layout()
plt.show()

# ============= 8. 特征重要性分析 =============
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n特征重要性排序：")
print(feature_importance)

# 可视化
plt.figure(figsize=(8, 5))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('重要性')
plt.title('信贷审批决策树 - 特征重要性')
plt.show()

# ============= 9. 决策树可视化 =============
plt.figure(figsize=(20, 10))
plot_tree(
    best_model,
    feature_names=X.columns,
    class_names=['拒绝', '批准'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title('信贷审批决策树（优化后）', fontsize=16)
plt.show()

# # ============= 10. 业务规则提取 =============
# print("\n=== 业务规则提取 ===")
# # 从树中提取第一条路径的规则
# from sklearn.tree import _tree
#
# def tree_to_code(tree, feature_names):
#     tree_ = tree.tree_
#     feature_name = [
#         feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
#         for i in tree_.feature
#     ]
#     print("决策规则示例：")
#
#     def recurse(node, depth):
#         indent = "  " * depth
#         if tree_.feature[node] != _tree.TREE_UNDEFINED:
#             name = feature_name[node]
#             threshold = tree_.threshold[node]
#             print(f"{indent}如果 {name} <= {threshold:.2f}:")
#             recurse(tree_.children_left[node], depth + 1)
#             print(f"{indent}否则:")
#             recurse(tree_.children_right[node], depth + 1)
#         else:
#             class_name = ['拒绝', '批准'][np.argmax(tree_.value[node])]
#             samples = tree_.n_node_samples[node]
#             print(f"{indent}预测: {class_name} (样本数: {samples})")
#
#     recurse(0, 1)
#
# tree_to_code(best_model, X.columns)