import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import streamlit as st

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
    
    return X_train, X_test, y_train, y_test, X, y, scaler

# 训练模型
def train_models(X_train, y_train):
    # 逻辑回归模型
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    
    # 随机森林模型
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    return lr_model, rf_model

# 评估模型
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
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

# 主函数
def main():
    st.title('贷款审批预测系统')
    st.write('基于机器学习的贷款审批预测分析')
    
    # 加载数据
    df = load_data()
    
    # 显示数据概览
    st.subheader('数据概览')
    st.write(df.head())
    st.write(f'数据形状: {df.shape}')
    st.write('数据描述性统计:')
    st.write(df.describe())
    
    # 数据可视化
    plot_data(df)
    
    # 数据预处理
    X_train, X_test, y_train, y_test, X, y, scaler = preprocess_data(df)
    
    # 训练模型
    lr_model, rf_model = train_models(X_train, y_train)
    
    # 评估模型
    lr_accuracy, lr_report, lr_cm = evaluate_model(lr_model, X_test, y_test, '逻辑回归')
    rf_accuracy, rf_report, rf_cm = evaluate_model(rf_model, X_test, y_test, '随机森林')
    
    # 显示模型评估结果
    st.subheader('模型评估结果')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write('### 逻辑回归模型')
        st.write(f'准确率: {lr_accuracy:.4f}')
        st.write('分类报告:')
        st.text(lr_report)
        st.write('混淆矩阵:')
        st.dataframe(pd.DataFrame(lr_cm, columns=['预测拒绝', '预测批准'], index=['实际拒绝', '实际批准']))
    
    with col2:
        st.write('### 随机森林模型')
        st.write(f'准确率: {rf_accuracy:.4f}')
        st.write('分类报告:')
        st.text(rf_report)
        st.write('混淆矩阵:')
        st.dataframe(pd.DataFrame(rf_cm, columns=['预测拒绝', '预测批准'], index=['实际拒绝', '实际批准']))
    
    # 特征重要性分析
    st.subheader('特征重要性分析')
    feature_names = X.columns
    rf_importance = analyze_feature_importance(rf_model, feature_names)
    
    if rf_importance is not None:
        st.write('### 随机森林特征重要性')
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=rf_importance)
        plt.title('特征重要性排序')
        st.pyplot(plt)
        plt.close()
    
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
        
        # 显示预测结果
        st.write('### 预测结果')
        col1, col2 = st.columns(2)
        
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

if __name__ == '__main__':
    main()
