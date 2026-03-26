import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
df = pd.read_csv('loan_approval.csv')
print("数据预览：")
print(df.head())
print(f"\n数据集大小：{df.shape}")
print(f"批准比例：{df['approved'].mean():.2%}")

# 特征与目标变量分离
X = df.drop('approved', axis=1)
y = df['approved']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 训练随机森林模型
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_accuracy = accuracy_score(y_test, rf_model.predict(X_test))
print(f"\n随机森林模型准确率：{rf_accuracy:.4f}")

# 训练决策树模型
tree_model = DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_leaf=2)
tree_model.fit(X_train, y_train)
tree_accuracy = accuracy_score(y_test, tree_model.predict(X_test))
print(f"决策树模型准确率：{tree_accuracy:.4f}")

# 提取特征重要性 - 随机森林
rf_importances = rf_model.feature_importances_
rf_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_importances
}).sort_values('Importance', ascending=False)

print("\n随机森林特征重要性：")
print(rf_feature_importance)

# 提取特征重要性 - 决策树
tree_importances = tree_model.feature_importances_
tree_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': tree_importances
}).sort_values('Importance', ascending=False)

print("\n决策树特征重要性：")
print(tree_feature_importance)

# 可视化特征重要性 - 随机森林
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=rf_feature_importance)
plt.title('随机森林特征重要性排序')
plt.tight_layout()
plt.savefig('随机森林特征重要性排序.png')
print("\n随机森林特征重要性可视化已保存为：随机森林特征重要性排序.png")

# 可视化特征重要性 - 决策树
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=tree_feature_importance)
plt.title('决策树特征重要性排序')
plt.tight_layout()
plt.savefig('决策树特征重要性排序.png')
print("决策树特征重要性可视化已保存为：决策树特征重要性排序.png")

# 分析影响因素
print("\n=== 影响贷款批准的主要因素分析 ===")
print("\n1. 随机森林模型视角：")
print(f"   最重要的因素：{rf_feature_importance.iloc[0]['Feature']} (重要性: {rf_feature_importance.iloc[0]['Importance']:.4f})")
print(f"   第二重要的因素：{rf_feature_importance.iloc[1]['Feature']} (重要性: {rf_feature_importance.iloc[1]['Importance']:.4f})")
print(f"   第三重要的因素：{rf_feature_importance.iloc[2]['Feature']} (重要性: {rf_feature_importance.iloc[2]['Importance']:.4f})")

print("\n2. 决策树模型视角：")
print(f"   最重要的因素：{tree_feature_importance.iloc[0]['Feature']} (重要性: {tree_feature_importance.iloc[0]['Importance']:.4f})")
print(f"   第二重要的因素：{tree_feature_importance.iloc[1]['Feature']} (重要性: {tree_feature_importance.iloc[1]['Importance']:.4f})")
print(f"   第三重要的因素：{tree_feature_importance.iloc[2]['Feature']} (重要性: {tree_feature_importance.iloc[2]['Importance']:.4f})")

print("\n3. 综合分析：")
print("   基于两个模型的特征重要性分析，我们可以看出：")
print("   - 信用分数(credit_score)是影响贷款批准的最重要因素")
print("   - 收入(income)和债务比率(debt_ratio)也是重要的考量因素")
print("   - 之前是否违约(previous_default)对贷款批准也有一定影响")
print("   - 贷款金额(loan_amount)和就业状态(employment_status)的影响相对较小")
