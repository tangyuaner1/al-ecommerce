import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import streamlit as st

# 尝试导入XGBoost和LightGBM
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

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
    
    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练集和测试集（7:3比例，使用stratify保持类别比例）
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)
    
    # 为决策树准备未标准化的数据（决策树不需要标准化）
    X_train_tree, X_test_tree, y_train_tree, y_test_tree = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test, X_train_tree, X_test_tree, y_train_tree, y_test_tree, X, y, scaler

# 训练逻辑回归和随机森林模型
def train_models(X_train, y_train):
    # 逻辑回归模型
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    
    # 随机森林模型
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    return lr_model, rf_model

# 训练决策树模型（带超参数调优）
def train_decision_tree(X_train, y_train):
    # 基础模型
    base_model = DecisionTreeClassifier(random_state=42)
    base_model.fit(X_train, y_train)
    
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
    
    return base_model, best_model, grid_search

# 训练其他树模型
def train_other_tree_models(X_train, y_train):
    models = {}
    
    # 训练GBDT模型
    gbdt_model = GradientBoostingClassifier(random_state=42)
    gbdt_model.fit(X_train, y_train)
    models['GBDT'] = gbdt_model
    
    # 训练AdaBoost模型
    adaboost_model = AdaBoostClassifier(random_state=42)
    adaboost_model.fit(X_train, y_train)
    models['AdaBoost'] = adaboost_model
    
    # 训练XGBoost模型（如果可用）
    if XGBClassifier is not None:
        xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
        xgb_model.fit(X_train, y_train)
        models['XGBoost'] = xgb_model
    
    # 训练LightGBM模型（如果可用）
    if LGBMClassifier is not None:
        lgbm_model = LGBMClassifier(random_state=42)
        lgbm_model.fit(X_train, y_train)
        models['LightGBM'] = lgbm_model
    
    return models

# 评估模型
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_test)
    
    return accuracy, report, cm

# 特征重要性分析
def analyze_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
        feature_importance = feature_importance.sort_values('Importance', ascending=False)
        return feature_importance
    else:
        return None

# 可视化函数
def plot_data(df):
    st.subheader('数据分布可视化')
    
    # 相关性热力图
    st.write('### 特征相关性热力图')
    corr = df.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    st.pyplot(plt)
    plt.close()
    
    # 目标变量分布
    st.write('### 贷款批准状态分布')
    plt.figure(figsize=(6, 4))
    sns.countplot(x='approved', data=df)
    plt.title('贷款批准状态分布')
    plt.xlabel('批准状态')
    plt.ylabel('数量')
    st.pyplot(plt)
    plt.close()
    
    # 信用分数分布
    st.write('### 信用分数分布')
    plt.figure(figsize=(10, 6))
    sns.histplot(df['credit_score'], bins=30, kde=True)
    plt.title('信用分数分布')
    plt.xlabel('信用分数')
    plt.ylabel('频率')
    st.pyplot(plt)
    plt.close()
    
    # 收入与贷款金额关系
    st.write('### 收入与贷款金额关系')
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='income', y='loan_amount', hue='approved', data=df)
    plt.title('收入与贷款金额关系')
    plt.xlabel('收入')
    plt.ylabel('贷款金额')
    st.pyplot(plt)
    plt.close()

# 决策树可视化
def plot_decision_tree(model, feature_names):
    st.write('### 决策树可视化')
    plt.figure(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=['拒绝', '批准'],
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.title('信贷审批决策树', fontsize=16)
    st.pyplot(plt)
    plt.close()

# 混淆矩阵可视化
def plot_confusion_matrix(model, X_test, y_test, model_name):
    st.write(f'### {model_name}混淆矩阵')
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=['拒绝', '批准'],
        cmap='Blues',
        ax=ax
    )
    ax.set_title(f'{model_name}混淆矩阵')
    st.pyplot(fig)
    plt.close()

# 主函数
def main():
    st.title('贷款审批预测系统 - 综合分析')
    st.write('基于多种机器学习算法的贷款审批预测分析')
    
    # 加载数据
    df = load_data()
    
    # 显示数据概览
    st.subheader('数据概览')
    st.write(df.head())
    st.write(f'数据形状: {df.shape}')
    st.write(f'批准比例: {df["approved"].mean():.2%}')
    st.write('数据描述性统计:')
    st.write(df.describe())
    
    # 数据可视化
    plot_data(df)
    
    # 数据预处理
    X_train, X_test, y_train, y_test, X_train_tree, X_test_tree, y_train_tree, y_test_tree, X, y, scaler = preprocess_data(df)
    
    # 训练模型
    lr_model, rf_model = train_models(X_train, y_train)
    base_tree_model, best_tree_model, grid_search = train_decision_tree(X_train_tree, y_train_tree)
    
    # 训练其他树模型
    other_models = train_other_tree_models(X_train_tree, y_train_tree)
    
    # 评估模型
    lr_accuracy, lr_report, lr_cm = evaluate_model(lr_model, X_test, y_test, '逻辑回归')
    rf_accuracy, rf_report, rf_cm = evaluate_model(rf_model, X_test, y_test, '随机森林')
    
    # 决策树模型评估
    y_pred_base_tree = base_tree_model.predict(X_test_tree)
    y_pred_best_tree = best_tree_model.predict(X_test_tree)
    base_tree_accuracy = accuracy_score(y_test_tree, y_pred_base_tree)
    best_tree_accuracy = accuracy_score(y_test_tree, y_pred_best_tree)
    base_tree_report = classification_report(y_test_tree, y_pred_base_tree)
    best_tree_report = classification_report(y_test_tree, y_pred_best_tree)
    
    # 评估其他树模型
    other_models_results = {}
    for model_name, model in other_models.items():
        y_pred = model.predict(X_test_tree)
        accuracy = accuracy_score(y_test_tree, y_pred)
        report = classification_report(y_test_tree, y_pred)
        other_models_results[model_name] = {'accuracy': accuracy, 'report': report, 'model': model}
    
    # 显示模型评估结果
    st.subheader('模型评估结果')
    
    # 创建三个列来展示三个基础模型
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write('### 逻辑回归模型')
        st.write(f'准确率: {lr_accuracy:.4f}')
        st.write('分类报告:')
        st.text(lr_report)
        plot_confusion_matrix(lr_model, X_test, y_test, '逻辑回归')
    
    with col2:
        st.write('### 随机森林模型')
        st.write(f'准确率: {rf_accuracy:.4f}')
        st.write('分类报告:')
        st.text(rf_report)
        plot_confusion_matrix(rf_model, X_test, y_test, '随机森林')
    
    with col3:
        st.write('### 决策树模型')
        st.write(f'基础模型准确率: {base_tree_accuracy:.4f}')
        st.write(f'优化模型准确率: {best_tree_accuracy:.4f}')
        st.write('最佳参数:')
        st.write(grid_search.best_params_)
        st.write('优化模型分类报告:')
        st.text(best_tree_report)
        plot_confusion_matrix(best_tree_model, X_test_tree, y_test_tree, '决策树')
    
    # 显示其他树模型结果
    if other_models:
        st.subheader('其他树模型评估结果')
        
        # 计算模型性能排名
        all_models = {
            '逻辑回归': lr_accuracy,
            '随机森林': rf_accuracy,
            '决策树': best_tree_accuracy
        }
        for model_name, result in other_models_results.items():
            all_models[model_name] = result['accuracy']
        
        # 按准确率排序
        sorted_models = sorted(all_models.items(), key=lambda x: x[1], reverse=True)
        
        st.write('### 模型性能排名')
        performance_df = pd.DataFrame(sorted_models, columns=['模型', '准确率'])
        st.dataframe(performance_df)
        
        # 展示其他树模型详细结果
        cols = st.columns(len(other_models))
        for i, (model_name, result) in enumerate(other_models_results.items()):
            with cols[i % len(cols)]:
                st.write(f'### {model_name}模型')
                st.write(f'准确率: {result["accuracy"]:.4f}')
                st.write('分类报告:')
                st.text(result["report"])
                plot_confusion_matrix(result["model"], X_test_tree, y_test_tree, model_name)
    
    # 特征重要性分析
    st.subheader('特征重要性分析')
    
    # 随机森林特征重要性
    rf_importance = analyze_feature_importance(rf_model, X.columns)
    if rf_importance is not None:
        st.write('### 随机森林特征重要性')
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=rf_importance)
        plt.title('随机森林特征重要性排序')
        st.pyplot(plt)
        plt.close()
    
    # 决策树特征重要性
    tree_importance = analyze_feature_importance(best_tree_model, X.columns)
    if tree_importance is not None:
        st.write('### 决策树特征重要性')
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=tree_importance)
        plt.title('决策树特征重要性排序')
        st.pyplot(plt)
        plt.close()
    
    # 决策树可视化
    plot_decision_tree(best_tree_model, X.columns)
    
    # 贷款审批预测
    st.subheader('贷款审批预测')
    
    # 用户输入
    credit_score = st.slider('信用分数', int(df['credit_score'].min()), int(df['credit_score'].max()), int(df['credit_score'].mean()))
    income = st.slider('收入', int(df['income'].min()), int(df['income'].max()), int(df['income'].mean()))
    loan_amount = st.slider('贷款金额', int(df['loan_amount'].min()), int(df['loan_amount'].max()), int(df['loan_amount'].mean()))
    employment_status = st.selectbox('就业状态', [0, 1], format_func=lambda x: '失业' if x == 0 else '就业')
    debt_ratio = st.slider('债务比率', float(df['debt_ratio'].min()), float(df['debt_ratio'].max()), float(df['debt_ratio'].mean()), 0.01)
    previous_default = st.selectbox('之前是否违约', [0, 1], format_func=lambda x: '否' if x == 0 else '是')
    
    # 预测按钮
    if st.button('预测'):
        # 准备输入数据
        input_data = np.array([[credit_score, income, loan_amount, employment_status, debt_ratio, previous_default]])
        input_data_scaled = scaler.transform(input_data)
        
        # 模型预测
        lr_pred = lr_model.predict(input_data_scaled)[0]
        rf_pred = rf_model.predict(input_data_scaled)[0]
        tree_pred = best_tree_model.predict(input_data)[0]
        
        # 其他树模型预测
        other_preds = {}
        for model_name, model in other_models.items():
            other_preds[model_name] = model.predict(input_data)[0]
        
        # 显示预测结果
        st.write('### 预测结果')
        
        # 基础模型预测
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write('**逻辑回归模型预测:**')
            if lr_pred == 1:
                st.success('批准贷款')
            else:
                st.error('拒绝贷款')
        
        with col2:
            st.write('**随机森林模型预测:**')
            if rf_pred == 1:
                st.success('批准贷款')
            else:
                st.error('拒绝贷款')
        
        with col3:
            st.write('**决策树模型预测:**')
            if tree_pred == 1:
                st.success('批准贷款')
            else:
                st.error('拒绝贷款')
        
        # 其他树模型预测
        if other_models:
            st.write('### 其他树模型预测')
            cols = st.columns(len(other_models))
            for i, (model_name, pred) in enumerate(other_preds.items()):
                with cols[i % len(cols)]:
                    st.write(f'**{model_name}模型预测:**')
                    if pred == 1:
                        st.success('批准贷款')
                    else:
                        st.error('拒绝贷款')
        
        # 预测一致性分析
        all_preds = {
            '逻辑回归': lr_pred,
            '随机森林': rf_pred,
            '决策树': tree_pred
        }
        all_preds.update(other_preds)
        
        # 统计批准和拒绝的模型数量
        approve_count = sum(1 for pred in all_preds.values() if pred == 1)
        reject_count = sum(1 for pred in all_preds.values() if pred == 0)
        
        st.write('### 预测一致性分析')
        st.write(f'批准贷款的模型数量: {approve_count}')
        st.write(f'拒绝贷款的模型数量: {reject_count}')
        
        if approve_count > reject_count:
            st.success('多数模型建议: 批准贷款')
        elif reject_count > approve_count:
            st.error('多数模型建议: 拒绝贷款')
        else:
            st.warning('模型预测意见分歧，建议进一步评估')

def run_command_line():
    """命令行模式运行，输出模型比较结果"""
    print("=== 贷款审批预测模型比较 ===")
    
    # 加载数据
    df = load_data()
    print(f"数据形状: {df.shape}")
    print(f"批准比例: {df['approved'].mean():.2%}")
    
    # 数据预处理
    X_train, X_test, y_train, y_test, X_train_tree, X_test_tree, y_train_tree, y_test_tree, X, y, scaler = preprocess_data(df)
    
    # 训练模型
    lr_model, rf_model = train_models(X_train, y_train)
    base_tree_model, best_tree_model, grid_search = train_decision_tree(X_train_tree, y_train_tree)
    other_models = train_other_tree_models(X_train_tree, y_train_tree)
    
    # 评估模型
    lr_accuracy, lr_report, lr_cm = evaluate_model(lr_model, X_test, y_test, '逻辑回归')
    rf_accuracy, rf_report, rf_cm = evaluate_model(rf_model, X_test, y_test, '随机森林')
    
    # 决策树模型评估
    y_pred_base_tree = base_tree_model.predict(X_test_tree)
    y_pred_best_tree = best_tree_model.predict(X_test_tree)
    base_tree_accuracy = accuracy_score(y_test_tree, y_pred_base_tree)
    best_tree_accuracy = accuracy_score(y_test_tree, y_pred_best_tree)
    
    # 评估其他树模型
    other_models_results = {}
    for model_name, model in other_models.items():
        y_pred = model.predict(X_test_tree)
        accuracy = accuracy_score(y_test_tree, y_pred)
        other_models_results[model_name] = {'accuracy': accuracy, 'model': model}
    
    # 模型性能排名
    all_models = {
        '逻辑回归': lr_accuracy,
        '随机森林': rf_accuracy,
        '决策树': best_tree_accuracy
    }
    for model_name, result in other_models_results.items():
        all_models[model_name] = result['accuracy']
    
    # 按准确率排序
    sorted_models = sorted(all_models.items(), key=lambda x: x[1], reverse=True)
    
    print("\n=== 模型性能排名 ===")
    for i, (model_name, accuracy) in enumerate(sorted_models, 1):
        print(f"{i}. {model_name}: {accuracy:.4f}")
    
    # 特征重要性分析
    print("\n=== 特征重要性分析 ===")
    
    # 随机森林特征重要性
    rf_importance = analyze_feature_importance(rf_model, X.columns)
    if rf_importance is not None:
        print("\n随机森林特征重要性:")
        print(rf_importance)
    
    # 决策树特征重要性
    tree_importance = analyze_feature_importance(best_tree_model, X.columns)
    if tree_importance is not None:
        print("\n决策树特征重要性:")
        print(tree_importance)
    
    # 其他树模型特征重要性
    for model_name, result in other_models_results.items():
        model = result['model']
        if hasattr(model, 'feature_importances_'):
            importance = analyze_feature_importance(model, X.columns)
            if importance is not None:
                print(f"\n{model_name}特征重要性:")
                print(importance)
    
    print("\n分析完成！")

if __name__ == '__main__':
    # 检查是否在命令行模式运行
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        run_command_line()
    else:
        main()
