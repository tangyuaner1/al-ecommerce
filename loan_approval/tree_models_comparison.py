import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 尝试导入XGBoost和LightGBM
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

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

# 定义模型字典
models = {
    '决策树': DecisionTreeClassifier(random_state=42),
    '随机森林': RandomForestClassifier(n_estimators=100, random_state=42),
    'GBDT': GradientBoostingClassifier(random_state=42),
    'AdaBoost': AdaBoostClassifier(random_state=42)
}

# 添加XGBoost和LightGBM（如果可用）
if XGBClassifier is not None:
    models['XGBoost'] = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')

if LGBMClassifier is not None:
    models['LightGBM'] = LGBMClassifier(random_state=42)

# 训练和评估所有模型
results = {}
for model_name, model in models.items():
    print(f"\n训练 {model_name} 模型...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    results[model_name] = {
        'model': model,
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm
    }
    
    print(f"{model_name} 准确率: {accuracy:.4f}")
    print(f"{model_name} 分类报告:")
    print(report)
    print(f"{model_name} 混淆矩阵:")
    print(cm)

# 模型性能排名
print("\n=== 模型性能排名 ===")
sorted_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
for i, (model_name, result) in enumerate(sorted_models, 1):
    print(f"{i}. {model_name}: {result['accuracy']:.4f}")

# 可视化模型性能
plt.figure(figsize=(12, 6))
model_names = [name for name, _ in sorted_models]
accuracies = [result['accuracy'] for _, result in sorted_models]
sns.barplot(x=model_names, y=accuracies)
plt.title('不同树模型性能比较')
plt.xlabel('模型')
plt.ylabel('准确率')
plt.ylim(0.5, 0.7)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('树模型性能比较.png')
print("\n模型性能对比图已保存为：树模型性能比较.png")

# 特征重要性分析
print("\n=== 特征重要性分析 ===")
for model_name, result in results.items():
    model = result['model']
    if hasattr(model, 'feature_importances_'):
        print(f"\n{model_name} 特征重要性:")
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        print(feature_importance)
        
        # 可视化特征重要性
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=feature_importance)
        plt.title(f'{model_name} 特征重要性排序')
        plt.tight_layout()
        plt.savefig(f'{model_name}_特征重要性.png')
        print(f"{model_name} 特征重要性图已保存为：{model_name}_特征重要性.png")

print("\n分析完成！")
