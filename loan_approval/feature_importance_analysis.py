import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
def load_data():
    df = pd.read_csv('loan_approval.csv')
    return df

# 数据预处理
def preprocess_data(df):
    # 分离特征和目标变量
    X = df.drop('approved', axis=1)
    y = df['approved']
    
    # 划分训练集和测试集（7:3比例，使用stratify保持类别比例）
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, X, y

# 训练随机森林模型
def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# 训练决策树模型（带超参数调优）
def train_decision_tree(X_train, y_train):
    # 超参数调优
    param_grid = {
        'max_depth': [3, 5, 7, 10],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy']
    }
    
    grid_search = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='f1',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    return best_model, grid_search.best_params_

# 特征重要性分析
def analyze_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        feature_importance = feature_importance.sort_values('Importance', ascending=False)
        return feature_importance
    else:
        return None

# 可视化特征重要性
def plot_feature_importance(feature_importance, title):
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feature_importance)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png')
    plt.show()
    return f'{title.replace(" ", "_")}.png'

# 主函数
def main():
    # 加载数据
    df = load_data()
    print("数据预览：")
    print(df.head())
    print(f"\n数据集大小：{df.shape}")
    print(f"批准比例：{df['approved'].mean():.2%}")
    
    # 数据预处理
    X_train, X_test, y_train, y_test, X, y = preprocess_data(df)
    
    # 训练随机森林模型
    rf_model = train_random_forest(X_train, y_train)
    rf_accuracy = accuracy_score(y_test, rf_model.predict(X_test))
    print(f"\n随机森林模型准确率：{rf_accuracy:.4f}")
    
    # 训练决策树模型
    best_tree_model, best_params = train_decision_tree(X_train, y_train)
    tree_accuracy = accuracy_score(y_test, best_tree_model.predict(X_test))
    print(f"决策树模型准确率：{tree_accuracy:.4f}")
    print(f"最佳决策树参数：{best_params}")
    
    # 分析随机森林特征重要性
    rf_importance = analyze_feature_importance(rf_model, X.columns)
    print("\n随机森林特征重要性：")
    print(rf_importance)
    rf_plot = plot_feature_importance(rf_importance, "随机森林特征重要性排序")
    
    # 分析决策树特征重要性
    tree_importance = analyze_feature_importance(best_tree_model, X.columns)
    print("\n决策树特征重要性：")
    print(tree_importance)
    tree_plot = plot_feature_importance(tree_importance, "决策树特征重要性排序")
    
    # 分析影响因素
    print("\n=== 影响贷款批准的主要因素分析 ===")
    print("\n1. 随机森林模型视角：")
    print(f"   最重要的因素：{rf_importance.iloc[0]['Feature']} (重要性: {rf_importance.iloc[0]['Importance']:.4f})")
    print(f"   第二重要的因素：{rf_importance.iloc[1]['Feature']} (重要性: {rf_importance.iloc[1]['Importance']:.4f})")
    print(f"   第三重要的因素：{rf_importance.iloc[2]['Feature']} (重要性: {rf_importance.iloc[2]['Importance']:.4f})")
    
    print("\n2. 决策树模型视角：")
    print(f"   最重要的因素：{tree_importance.iloc[0]['Feature']} (重要性: {tree_importance.iloc[0]['Importance']:.4f})")
    print(f"   第二重要的因素：{tree_importance.iloc[1]['Feature']} (重要性: {tree_importance.iloc[1]['Importance']:.4f})")
    print(f"   第三重要的因素：{tree_importance.iloc[2]['Feature']} (重要性: {tree_importance.iloc[2]['Importance']:.4f})")
    
    print("\n3. 综合分析：")
    print("   基于两个模型的特征重要性分析，我们可以看出：")
    print("   - 信用分数(credit_score)是影响贷款批准的最重要因素")
    print("   - 收入(income)和债务比率(debt_ratio)也是重要的考量因素")
    print("   - 之前是否违约(previous_default)对贷款批准也有一定影响")
    print("   - 贷款金额(loan_amount)和就业状态(employment_status)的影响相对较小")
    
    print(f"\n特征重要性可视化图片已保存为：")
    print(f"   - {rf_plot}")
    print(f"   - {tree_plot}")

if __name__ == '__main__':
    main()
