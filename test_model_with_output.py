import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# 梯度下降函数
def gradient_descent_multi(X, y, lr, epochs):
    """
    多元线性回归梯度下降
    参数：
        X : numpy数组，形状 (n_samples, n_features)，已标准化
        y : numpy数组，形状 (n_samples,)
        lr : 学习率
        epochs : 迭代次数
    返回：
        w : 权重向量 (n_features,)
        b : 偏置
        loss_history : 每轮损失列表
    """
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    loss_history = []

    for epoch in range(epochs):
        # 预测值
        y_pred = X @ w + b

        # 损失（使用 MSE/2，便于求导）
        loss = (1 / (2 * n_samples)) * np.sum((y_pred - y) ** 2)
        loss_history.append(loss)

        # 梯度计算
        error = y_pred - y
        dw = (1 / n_samples) * (X.T @ error)   # (n_features,)
        db = (1 / n_samples) * np.sum(error)

        # 参数更新
        w -= lr * dw
        b -= lr * db

    return w, b, loss_history

# 测试模型
def test_model():
    with open('test_results.txt', 'w', encoding='utf-8') as f:
        f.write("=== 测试GMV预测模型 ===\n")
        
        # 加载数据
        file_path = "ecommerce_gmv_simple.csv"
        df = pd.read_csv(file_path)
        f.write(f"数据加载完成，共 {len(df)} 条记录\n")
        
        # 特征工程
        df_processed = df.drop(['date', 'product_id'], axis=1)
        category_dummies = pd.get_dummies(df_processed['category'], prefix='category', drop_first=True)
        df_processed = pd.concat([df_processed, category_dummies], axis=1)
        df_processed = df_processed.drop('category', axis=1)
        
        # 提取特征和目标
        X_raw = df_processed.drop('gmv', axis=1).values
        y = df_processed['gmv'].values
        
        # 特征标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
        
        # 划分训练集和测试集
        np.random.seed(42)
        indices = np.random.permutation(len(X_scaled))
        test_size = int(0.2 * len(X_scaled))
        test_indices = indices[:test_size]
        train_indices = indices[test_size:]
        X_train, X_test = X_scaled[train_indices], X_scaled[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        
        f.write(f"训练集: {len(X_train)} 条记录, 测试集: {len(X_test)} 条记录\n")
        
        # 训练模型
        epochs = 500
        learning_rate = 0.01
        f.write(f"开始训练模型，学习率: {learning_rate}, 迭代次数: {epochs}\n")
        
        w, b, loss_history = gradient_descent_multi(X_train, y_train, learning_rate, epochs)
        
        # 评估模型
        y_pred_test = X_test @ w + b
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_r2 = r2_score(y_test, y_pred_test)
        
        f.write(f"模型训练完成！\n")
        f.write(f"RMSE: {test_rmse:.2f} 元\n")
        f.write(f"R²: {test_r2:.4f}\n")
        
        # 特征重要性
        feature_names = df_processed.drop('gmv', axis=1).columns.tolist()
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'coefficient': w,
            'abs_coef': np.abs(w)
        }).sort_values('abs_coef', ascending=False)
        
        f.write("\n特征重要性（Top 10）:\n")
        f.write(feature_importance.head(10).to_string(index=False))
        f.write("\n")
        
        # 测试预测功能
        f.write("\n=== 测试预测功能 ===\n")
        # 示例输入
        sample_input = {
            'ad_exposure': 10000,
            'search_exposure': 8000,
            'add_to_cart': 300,
            'collection': 150,
            'is_promotion': 0,
            'is_holiday': 0,
            'price': 200.0,
            'discount_rate': 0.0,
            'competitor_price': 200.0,
            'category_服装': 0,
            'category_食品': 0
        }
        
        # 转换为数组
        input_array = np.array([list(sample_input.values())])
        input_scaled = scaler.transform(input_array)
        prediction = input_scaled @ w + b
        
        f.write(f"示例输入预测GMV: {prediction[0]:.2f} 元\n")
        f.write("\n测试完成！\n")

if __name__ == "__main__":
    test_model()