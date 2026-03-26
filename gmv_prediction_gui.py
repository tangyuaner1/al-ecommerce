import tkinter as tk
from tkinter import ttk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# 梯度下降函数
def gradient_descent_multi(X, y, lr, epochs, batch_size=None):
    """
    多元线性回归梯度下降（支持批量、随机、小批量）
    参数：
        X : numpy数组，形状 (n_samples, n_features)
        y : numpy数组，形状 (n_samples,)
        lr : 学习率
        epochs : 迭代次数
        batch_size : 每次更新使用的样本数，None或等于n_samples时为批量梯度下降.
    返回：
        w : 权重向量 (n_features,)
        b : 偏置
        loss_history : 每轮损失列表（按epoch记录）
    """
    n_samples, n_features = X.shape
    w = np.zeros(n_features)
    b = 0.0
    loss_history = []

    # 如果未指定 batch_size，则默认使用批量梯度下降
    if batch_size is None or batch_size >= n_samples:
        batch_size = n_samples

    for epoch in range(epochs):
        # 小批量循环
        indices = np.random.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            batch_idx = indices[start:end]
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]

            # 预测值
            y_pred = X_batch @ w + b

            # 梯度计算
            error = y_pred - y_batch
            dw = (1 / len(batch_idx)) * (X_batch.T @ error)
            db = (1 / len(batch_idx)) * np.sum(error)

            # 参数更新
            w -= lr * dw
            b -= lr * db

        # 计算并记录每轮的整体损失（使用全部样本）
        y_pred_full = X @ w + b
        loss = (1 / (2 * n_samples)) * np.sum((y_pred_full - y) ** 2)
        loss_history.append(loss)

    return w, b, loss_history

class GMVPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("电商GMV预测系统")
        self.root.geometry("1000x800")
        
        # 加载数据
        self.load_data()
        
        # 创建主框架
        self.main_frame = ttk.Frame(root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建选项卡
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 数据概览选项卡
        self.data_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.data_tab, text="数据概览")
        
        # 模型训练选项卡
        self.train_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.train_tab, text="模型训练")
        
        # 预测选项卡
        self.predict_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.predict_tab, text="GMV预测")
        
        # 可视化选项卡
        self.visual_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.visual_tab, text="可视化分析")

        # 实验解答选项卡
        self.analysis_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.analysis_tab, text="实验解答")
        
        # 初始化各选项卡
        self.init_data_tab()
        self.init_train_tab()
        self.init_predict_tab()
        self.init_visual_tab()
        self.init_analysis_tab()
        
        # 模型参数
        self.model = None
        self.metrics = None
        self.loss_history = None
        self.X_test = None
        self.y_test = None
        self.y_pred_test = None
    
    def load_data(self):
        """加载和预处理数据"""
        file_path = "ecommerce_gmv_simple.csv"
        self.df = pd.read_csv(file_path)
        
        # 特征工程
        self.df_processed = self.df.drop(['date', 'product_id'], axis=1)
        category_dummies = pd.get_dummies(self.df_processed['category'], prefix='category', drop_first=True)
        self.df_processed = pd.concat([self.df_processed, category_dummies], axis=1)
        self.df_processed = self.df_processed.drop('category', axis=1)
        
        # 提取特征和目标
        self.feature_names = self.df_processed.drop('gmv', axis=1).columns.tolist()
        X_raw = self.df_processed.drop('gmv', axis=1).values
        y = self.df_processed['gmv'].values

        # 特征标准化（用于默认训练）
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(X_raw)
        self.y = y

        # 存储原始特征（用于不标准化训练/对比）
        self.X_raw = X_raw

        # 划分训练集和测试集（使用相同索引，无论是否标准化）
        np.random.seed(42)
        indices = np.random.permutation(len(self.X_scaled))
        test_size = int(0.2 * len(self.X_scaled))
        self.test_indices = indices[:test_size]
        self.train_indices = indices[test_size:]
        self.X_train, self.X_test = self.X_scaled[self.train_indices], self.X_scaled[self.test_indices]
        self.y_train, self.y_test = y[self.train_indices], y[self.test_indices]
    
    def init_data_tab(self):
        """初始化数据概览选项卡"""
        frame = ttk.Frame(self.data_tab, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        # 数据形状
        ttk.Label(frame, text=f"数据形状: {self.df.shape}").pack(anchor=tk.W, pady=5)
        
        # 数据前5行
        ttk.Label(frame, text="数据前5行:").pack(anchor=tk.W, pady=5)
        
        # 创建表格
        tree = ttk.Treeview(frame, columns=list(self.df.columns), show="headings")
        for col in self.df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        # 插入数据
        for i, row in self.df.head().iterrows():
            tree.insert("", tk.END, values=list(row))
        
        tree.pack(fill=tk.BOTH, expand=True)
    
    def init_train_tab(self):
        """初始化模型训练选项卡"""
        frame = ttk.Frame(self.train_tab, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        # 模型参数
        param_frame = ttk.LabelFrame(frame, text="模型参数", padding="10")
        param_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(param_frame, text="迭代次数:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.epochs_var = tk.IntVar(value=500)
        ttk.Entry(param_frame, textvariable=self.epochs_var, width=10).grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(param_frame, text="学习率:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.lr_var = tk.DoubleVar(value=0.01)
        ttk.Entry(param_frame, textvariable=self.lr_var, width=10).grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(param_frame, text="是否标准化:").grid(row=2, column=0, padx=5, pady=5, sticky=tk.W)
        self.use_scaler_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(param_frame, variable=self.use_scaler_var).grid(row=2, column=1, padx=5, pady=5, sticky=tk.W)

        ttk.Label(param_frame, text="梯度下降类型:").grid(row=3, column=0, padx=5, pady=5, sticky=tk.W)
        self.optim_mode_var = tk.StringVar(value="批量")
        ttk.Combobox(param_frame, textvariable=self.optim_mode_var, values=["批量", "小批量", "随机"], width=8).grid(row=3, column=1, padx=5, pady=5, sticky=tk.W)

        ttk.Label(param_frame, text="小批量大小:").grid(row=4, column=0, padx=5, pady=5, sticky=tk.W)
        self.batch_size_var = tk.IntVar(value=32)
        ttk.Entry(param_frame, textvariable=self.batch_size_var, width=10).grid(row=4, column=1, padx=5, pady=5)
        
        # 训练按钮
        ttk.Button(frame, text="训练模型", command=self.train_model).pack(pady=10)
        
        # 训练结果
        self.result_var = tk.StringVar()
        ttk.Label(frame, textvariable=self.result_var).pack(pady=10)
    
    def train_model(self):
        """训练模型"""
        epochs = self.epochs_var.get()
        lr = self.lr_var.get()
        
        # 选择是否使用标准化特征
        use_scaler = self.use_scaler_var.get()
        if use_scaler:
            X_train = self.X_scaled[self.train_indices]
            X_test = self.X_scaled[self.test_indices]
            scaler = self.scaler
        else:
            X_train = self.X_raw[self.train_indices]
            X_test = self.X_raw[self.test_indices]
            scaler = None

        # 训练模型（支持批量/小批量/随机）
        optim_mode = self.optim_mode_var.get()
        batch_size = None
        if optim_mode == "小批量":
            batch_size = max(1, min(self.batch_size_var.get(), len(X_train)))
        elif optim_mode == "随机":
            batch_size = 1

        w, b, loss_history = gradient_descent_multi(X_train, self.y_train, lr, epochs, batch_size=batch_size)

        # 评估模型
        y_pred_test = X_test @ w + b
        test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
        test_r2 = r2_score(self.y_test, y_pred_test)

        # 保存模型参数
        self.model = {'w': w, 'b': b, 'scaler': scaler, 'feature_names': self.feature_names}
        self.metrics = {'rmse': test_rmse, 'r2': test_r2}
        self.loss_history = loss_history
        self.y_pred_test = y_pred_test

        # 显示结果
        scaler_note = "已标准化" if use_scaler else "未标准化"
        self.result_var.set(f"模型训练完成！{scaler_note}，{optim_mode}更新，RMSE: {test_rmse:.2f} 元, R²: {test_r2:.4f}")
    
    def init_predict_tab(self):
        """初始化预测选项卡"""
        frame = ttk.Frame(self.predict_tab, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        # 输入表单
        form_frame = ttk.LabelFrame(frame, text="输入特征", padding="10")
        form_frame.pack(fill=tk.X, pady=10)
        
        # 输入字段
        self.input_vars = {
            'ad_exposure': tk.IntVar(value=10000),
            'search_exposure': tk.IntVar(value=8000),
            'add_to_cart': tk.IntVar(value=300),
            'collection': tk.IntVar(value=150),
            'is_promotion': tk.IntVar(value=0),
            'is_holiday': tk.IntVar(value=0),
            'price': tk.DoubleVar(value=200.0),
            'discount_rate': tk.DoubleVar(value=0.0),
            'competitor_price': tk.DoubleVar(value=200.0),
            'category': tk.StringVar(value='电子产品')
        }
        
        # 创建输入字段
        row = 0
        for key, var in self.input_vars.items():
            if key == 'category':
                ttk.Label(form_frame, text=f"{key}:", width=20).grid(row=row, column=0, padx=5, pady=5, sticky=tk.W)
                ttk.Combobox(form_frame, textvariable=var, values=['电子产品', '服装', '食品']).grid(row=row, column=1, padx=5, pady=5, sticky=tk.W)
            else:
                ttk.Label(form_frame, text=f"{key}:", width=20).grid(row=row, column=0, padx=5, pady=5, sticky=tk.W)
                ttk.Entry(form_frame, textvariable=var, width=20).grid(row=row, column=1, padx=5, pady=5, sticky=tk.W)
            row += 1
        
        # 预测按钮
        ttk.Button(frame, text="预测GMV", command=self.predict_gmv).pack(pady=10)
        
        # 预测结果
        self.prediction_var = tk.StringVar()
        ttk.Label(frame, textvariable=self.prediction_var, font=('Arial', 12, 'bold')).pack(pady=10)
    
    def predict_gmv(self):
        """预测GMV"""
        if not self.model:
            self.prediction_var.set("请先训练模型！")
            return
        
        # 构建输入特征向量
        input_features = {
            'ad_exposure': self.input_vars['ad_exposure'].get(),
            'search_exposure': self.input_vars['search_exposure'].get(),
            'add_to_cart': self.input_vars['add_to_cart'].get(),
            'collection': self.input_vars['collection'].get(),
            'is_promotion': self.input_vars['is_promotion'].get(),
            'is_holiday': self.input_vars['is_holiday'].get(),
            'price': self.input_vars['price'].get(),
            'discount_rate': self.input_vars['discount_rate'].get(),
            'competitor_price': self.input_vars['competitor_price'].get(),
            'category_服装': 1 if self.input_vars['category'].get() == '服装' else 0,
            'category_食品': 1 if self.input_vars['category'].get() == '食品' else 0
        }
        
        # 转换为数组
        input_array = np.array([list(input_features.values())])
        
        # 标准化
        input_scaled = self.model['scaler'].transform(input_array)
        
        # 预测
        prediction = input_scaled @ self.model['w'] + self.model['b']
        
        self.prediction_var.set(f"预测GMV: {prediction[0]:.2f} 元")
    
    def init_visual_tab(self):
        """初始化可视化选项卡"""
        frame = ttk.Frame(self.visual_tab, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        # 可视化按钮
        ttk.Button(frame, text="显示损失曲线", command=self.show_loss_curve).pack(pady=5)
        ttk.Button(frame, text="显示预测vs实际", command=self.show_prediction_scatter).pack(pady=5)
        ttk.Button(frame, text="显示特征重要性", command=self.show_feature_importance).pack(pady=5)
        
        # 图表容器
        self.chart_frame = ttk.Frame(frame)
        self.chart_frame.pack(fill=tk.BOTH, expand=True, pady=10)

    def init_analysis_tab(self):
        """初始化实验解答选项卡：回答题目并提供可视化验证"""
        frame = ttk.Frame(self.analysis_tab, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)

        # 文字说明区域
        text = tk.Text(frame, wrap=tk.WORD, height=18)
        text.pack(fill=tk.BOTH, expand=False, pady=(0, 10))
        text.insert(tk.END,
"""问题1：如果学习率设置过大（如 lr=1.0），训练过程中损失往往会发散或呈震荡，模型无法收敛。

问题2：特征标准化可以让不同量纲的特征在同一数值范围（均值0、方差1），避免某些特征对梯度更新产生过大影响。若不标准化，梯度下降仍可能工作，但收敛会变慢甚至因尺度差异过大而不稳定。

问题3：当前代码为批量梯度下降（每次使用全部样本）。当样本量极大时，可以使用小批量（mini-batch）或随机梯度下降（SGD）来降低每次更新的计算成本，并加快收敛。

问题4：从特征重要性角度，系数绝对值大的特征表明对GMV影响更强。可建议运营在这些高影响特征上投入资源（如提升加购/曝光/促销力度），并对负向特征做优化或抑制。

下方按钮可帮助你验证（1）学习率过大导致发散，（2）标准化与否的效果。（训练后可在“可视化分析”里查看各类曲线）
""")
        text.configure(state=tk.DISABLED)

        # 功能按钮
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=5)
        ttk.Button(btn_frame, text="验证 lr=1.0 发散", command=self.verify_large_lr).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="对比标准化/未标准化", command=self.compare_scaling).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="对比批量/小批量", command=self.compare_batch_methods).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="对比 lr=0.2/0.4", command=self.compare_lr_02_04).pack(side=tk.LEFT, padx=5)

        # 图表容器（复用现有 chart_frame）
        self.analysis_chart_frame = ttk.Frame(frame)
        self.analysis_chart_frame.pack(fill=tk.BOTH, expand=True, pady=10)
    
    def show_loss_curve(self):
        """显示损失曲线"""
        if not self.loss_history:
            self.show_message("请先训练模型！")
            return
        
        # 清空图表容器
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.loss_history)
        ax.set_xlabel('迭代次数')
        ax.set_ylabel('损失 (MSE/2)')
        ax.set_title('训练损失下降曲线')
        ax.grid(alpha=0.3)
        
        # 显示图表
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_prediction_scatter(self):
        """显示预测vs实际散点图"""
        if not self.y_pred_test:
            self.show_message("请先训练模型！")
            return
        
        # 清空图表容器
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(self.y_test, self.y_pred_test, alpha=0.6, color='steelblue')
        ax.plot([self.y_test.min(), self.y_test.max()], 
                 [self.y_test.min(), self.y_test.max()], 
                 'r--', linewidth=2)
        ax.set_xlabel('实际GMV（元）')
        ax.set_ylabel('预测GMV（元）')
        ax.set_title(f"预测效果 (R²={self.metrics['r2']:.4f})")
        ax.grid(alpha=0.3)
        
        # 显示图表
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def show_feature_importance(self):
        """显示特征重要性"""
        if not self.model:
            self.show_message("请先训练模型！")
            return
        
        # 清空图表容器
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        # 计算特征重要性
        feature_importance = pd.DataFrame({
            'feature': self.model['feature_names'],
            'coefficient': self.model['w'],
            'abs_coef': np.abs(self.model['w'])
        }).sort_values('abs_coef', ascending=False)
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(10, 6))
        top_features = feature_importance.head(10)
        ax.barh(top_features['feature'], top_features['abs_coef'])
        ax.set_xlabel('系数绝对值')
        ax.set_ylabel('特征')
        ax.set_title('Top 10 重要特征')
        ax.grid(alpha=0.3)
        
        # 显示图表
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def verify_large_lr(self):
        """验证学习率过大（如 1.0）导致损失发散"""
        # 使用默认标准化数据
        X_train = self.X_scaled[self.train_indices]
        y_train = self.y_train

        w, b, loss_history = gradient_descent_multi(X_train, y_train, lr=1.0, epochs=self.epochs_var.get())

        # 在分析图表区域显示损失曲线
        for widget in self.analysis_chart_frame.winfo_children():
            widget.destroy()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(loss_history)
        ax.set_xlabel('迭代次数')
        ax.set_ylabel('损失 (MSE/2)')
        ax.set_title('lr=1.0 时的损失曲线（可能发散/震荡）')
        ax.grid(alpha=0.3)
        canvas = FigureCanvasTkAgg(fig, master=self.analysis_chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def compare_scaling(self):
        """比较标准化与非标准化下的训练损失"""
        epochs = self.epochs_var.get()
        lr = self.lr_var.get()

        # 标准化训练
        X_scaled_train = self.X_scaled[self.train_indices]
        w_s, b_s, loss_s = gradient_descent_multi(X_scaled_train, self.y_train, lr, epochs)

        # 非标准化训练
        X_raw_train = self.X_raw[self.train_indices]
        w_r, b_r, loss_r = gradient_descent_multi(X_raw_train, self.y_train, lr, epochs)

        for widget in self.analysis_chart_frame.winfo_children():
            widget.destroy()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(loss_s, label='标准化')
        ax.plot(loss_r, label='未标准化')
        ax.set_xlabel('迭代次数')
        ax.set_ylabel('损失 (MSE/2)')
        ax.set_title('标准化 vs 未标准化 的训练损失比较')
        ax.legend()
        ax.grid(alpha=0.3)
        canvas = FigureCanvasTkAgg(fig, master=self.analysis_chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def compare_batch_methods(self):
        """比较批量梯度下降和小批量的损失曲线"""
        epochs = self.epochs_var.get()
        lr = self.lr_var.get()

        X_train = self.X_scaled[self.train_indices]
        y_train = self.y_train

        # 批量
        _, _, loss_batch = gradient_descent_multi(X_train, y_train, lr, epochs, batch_size=len(X_train))
        # 小批量
        batch_size = max(1, min(self.batch_size_var.get(), len(X_train)))
        _, _, loss_mini = gradient_descent_multi(X_train, y_train, lr, epochs, batch_size=batch_size)

        for widget in self.analysis_chart_frame.winfo_children():
            widget.destroy()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(loss_batch, label=f'批量 (batch={len(X_train)})')
        ax.plot(loss_mini, label=f'小批量 (batch={batch_size})')
        ax.set_xlabel('迭代次数')
        ax.set_ylabel('损失 (MSE/2)')
        ax.set_title('批量 vs 小批量 梯度下降损失比较')
        ax.legend()
        ax.grid(alpha=0.3)
        canvas = FigureCanvasTkAgg(fig, master=self.analysis_chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def compare_lr_02_04(self):
        """对比学习率0.2和0.4的损失曲线"""
        epochs = self.epochs_var.get()
        X_train = self.X_scaled[self.train_indices]
        y_train = self.y_train
        X_test = self.X_scaled[self.test_indices]

        # 训练lr=0.2的模型
        w_02, b_02, loss_02 = gradient_descent_multi(X_train, y_train, 0.2, epochs)
        
        # 训练lr=0.4的模型
        w_04, b_04, loss_04 = gradient_descent_multi(X_train, y_train, 0.4, epochs)

        # 计算性能指标
        y_pred_02 = X_test @ w_02 + b_02
        rmse_02 = np.sqrt(mean_squared_error(self.y_test, y_pred_02))
        r2_02 = r2_score(self.y_test, y_pred_02)
        
        y_pred_04 = X_test @ w_04 + b_04
        rmse_04 = np.sqrt(mean_squared_error(self.y_test, y_pred_04))
        r2_04 = r2_score(self.y_test, y_pred_04)

        # 显示对比结果
        for widget in self.analysis_chart_frame.winfo_children():
            widget.destroy()
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # 损失曲线对比
        ax1.plot(loss_02, label='学习率 0.2', linewidth=2, color='blue')
        ax1.plot(loss_04, label='学习率 0.4', linewidth=2, color='red')
        ax1.set_xlabel('迭代次数')
        ax1.set_ylabel('损失 (MSE/2)')
        ax1.set_title('不同学习率的损失下降曲线对比')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # 性能对比
        metrics = ['RMSE', 'R²']
        lr_02_values = [rmse_02, r2_02]
        lr_04_values = [rmse_04, r2_04]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax2.bar(x - width/2, lr_02_values, width, label='学习率 0.2', color='blue', alpha=0.7)
        bars2 = ax2.bar(x + width/2, lr_04_values, width, label='学习率 0.4', color='red', alpha=0.7)
        
        ax2.set_ylabel('数值')
        ax2.set_title('模型性能对比')
        ax2.set_xticks(x)
        ax2.set_xticklabels(metrics)
        ax2.legend()
        ax2.grid(alpha=0.3, axis='y')
        
        # 在柱状图上显示数值
        for i, bar in enumerate(bars1):
            height = bar.get_height()
            label = f'{height:.2f}' if i == 0 else f'{height:.4f}'
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    label, ha='center', va='bottom', fontsize=9)
        
        for i, bar in enumerate(bars2):
            height = bar.get_height()
            label = f'{height:.2f}' if i == 0 else f'{height:.4f}'
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    label, ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.analysis_chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def show_message(self, message):
        """显示消息"""
        # 清空图表容器
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        
        ttk.Label(self.chart_frame, text=message).pack(pady=20)

if __name__ == "__main__":
    root = tk.Tk()
    app = GMVPredictionApp(root)
    root.mainloop()