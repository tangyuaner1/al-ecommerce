import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# 加载数据
df = pd.read_csv('loan_approval.csv')
print("数据加载成功！")
print(f"数据形状: {df.shape}")
print(f"批准比例: {df['approved'].mean():.2%}")

# 特征与目标变量分离
X = df.drop('approved', axis=1)
y = df['approved']
print("特征和目标变量分离成功！")

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("数据集划分成功！")

# 定义模型
models = {
    '决策树': DecisionTreeClassifier(random_state=42),
    '随机森林': RandomForestClassifier(n_estimators=100, random_state=42),
    'GBDT': GradientBoostingClassifier(random_state=42),
    'AdaBoost': AdaBoostClassifier(random_state=42)
}

# 训练和评估模型
results = {}
print("\n开始训练和评估模型...")
for model_name, model in models.items():
    print(f"训练 {model_name} 模型...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    results[model_name] = accuracy
    print(f"{model_name} 准确率: {accuracy:.4f}")

# 模型性能排名
print("\n=== 模型性能排名 ===")
sorted_models = sorted(results.items(), key=lambda x: x[1], reverse=True)
for i, (model_name, accuracy) in enumerate(sorted_models, 1):
    print(f"{i}. {model_name}: {accuracy:.4f}")

# 特征重要性分析
print("\n=== 特征重要性分析 ===")
for model_name, model in models.items():
    if hasattr(model, 'feature_importances_'):
        print(f"\n{model_name} 特征重要性:")
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        print(feature_importance)

print("\n分析完成！")
