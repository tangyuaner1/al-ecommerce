# 贷款审批预测系统

基于机器学习的贷款审批预测分析系统，整合了多种分类算法，提供可视化分析和交互式预测功能。

## 项目结构

```
loan_approval/
├── loan_approval.csv          # 贷款审批数据集
├── loan_approval_analysis.py  # 基础分析脚本（逻辑回归和随机森林）
├── loan.py                    # 决策树分析脚本
├── comprehensive_loan_analysis.py  # 综合分析脚本（整合所有模型）
└── README.md                  # 项目说明文档
```

## 数据集说明

`loan_approval.csv` 包含以下字段：
- `credit_score`：信用分数
- `income`：收入
- `loan_amount`：贷款金额
- `employment_status`：就业状态（0=失业，1=就业）
- `debt_ratio`：债务比率
- `previous_default`：之前是否违约（0=否，1=是）
- `approved`：是否批准贷款（0=拒绝，1=批准）

## 功能特点

1. **数据可视化**：
   - 特征相关性热力图
   - 贷款批准状态分布
   - 信用分数分布
   - 收入与贷款金额关系散点图

2. **多种机器学习模型**：
   - 逻辑回归模型
   - 随机森林模型
   - 决策树模型（包含超参数优化）

3. **模型评估**：
   - 准确率、精确率、召回率、F1分数
   - 混淆矩阵可视化
   - 特征重要性分析

4. **决策树可视化**：
   - 完整的决策树结构展示
   - 节点分裂条件和类别预测

5. **交互式预测**：
   - 实时调整参数进行预测
   - 多模型预测结果对比

## 技术栈

- **Python 3.x**
- **数据处理**：Pandas, NumPy
- **可视化**：Matplotlib, Seaborn
- **机器学习**：Scikit-learn
- **Web界面**：Streamlit

## 安装说明

### 1. 安装依赖包

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

### 2. 运行应用

#### 基础分析（逻辑回归和随机森林）

```bash
python -m streamlit run loan_approval_analysis.py
```

#### 决策树分析

```bash
python loan.py
```

#### 综合分析（所有模型）

```bash
python -m streamlit run comprehensive_loan_analysis.py
```

## 使用方法

1. **访问Web界面**：
   - 启动应用后，在浏览器中打开提示的本地地址（如 `http://localhost:8501`）

2. **浏览数据可视化**：
   - 查看数据分布和相关性分析
   - 了解特征之间的关系

3. **查看模型评估**：
   - 比较不同模型的性能
   - 分析特征重要性

4. **使用预测功能**：
   - 调整左侧的参数滑块（信用分数、收入、贷款金额等）
   - 点击"预测"按钮查看各模型的预测结果

## 模型性能

- **逻辑回归模型**：准确率约80%
- **随机森林模型**：准确率约85%
- **决策树模型**：
  - 基础模型：准确率约75%
  - 优化模型：准确率约82%

## 核心功能模块

### 1. 数据加载与预处理
- 加载CSV数据
- 特征与目标变量分离
- 数据标准化
- 训练集和测试集划分

### 2. 模型训练
- 逻辑回归模型训练
- 随机森林模型训练
- 决策树模型训练（含超参数优化）

### 3. 模型评估
- 准确率计算
- 分类报告生成
- 混淆矩阵可视化

### 4. 特征重要性分析
- 随机森林特征重要性
- 决策树特征重要性
- 可视化展示

### 5. 交互式预测
- 用户输入参数
- 多模型预测
- 结果对比展示

## 代码详细介绍

### 1. loan_approval_analysis.py

**功能**：基础分析脚本，实现了逻辑回归和随机森林模型的训练与评估。

**核心函数**：
- `load_data()`：加载CSV数据文件
- `preprocess_data(df)`：数据预处理，包括特征分离、数据标准化和数据集划分
- `train_models(X_train, y_train)`：训练逻辑回归和随机森林模型
- `evaluate_model(model, X_test, y_test, model_name)`：评估模型性能
- `analyze_feature_importance(model, feature_names)`：分析特征重要性
- `plot_data(df)`：数据可视化，包括相关性热力图、状态分布等
- `main()`：主函数，实现Streamlit界面和交互逻辑

**技术特点**：
- 使用Streamlit构建交互式Web界面
- 实现了数据可视化功能
- 支持模型性能评估和特征重要性分析
- 提供实时参数调整和预测功能

### 2. loan.py

**功能**：决策树分析脚本，专注于决策树模型的训练、优化和可视化。

**核心功能**：
- 基础决策树模型训练
- 超参数网格搜索优化
- 5折交叉验证
- 混淆矩阵可视化
- 特征重要性分析
- 决策树结构可视化

**技术特点**：
- 使用GridSearchCV进行超参数调优
- 以F1分数作为优化目标
- 详细的模型评估和可视化
- 支持决策树结构的完整展示

### 3. comprehensive_loan_analysis.py

**功能**：综合分析脚本，整合了逻辑回归、随机森林和决策树三种模型。

**核心函数**：
- `load_data()`：加载数据
- `preprocess_data(df)`：数据预处理，同时为不同模型准备数据
- `train_models(X_train, y_train)`：训练逻辑回归和随机森林模型
- `train_decision_tree(X_train, y_train)`：训练决策树模型并进行超参数优化
- `evaluate_model(model, X_test, y_test, model_name)`：评估模型性能
- `analyze_feature_importance(model, feature_names)`：分析特征重要性
- `plot_data(df)`：数据可视化
- `plot_decision_tree(model, feature_names)`：决策树可视化
- `plot_confusion_matrix(model, X_test, y_test, model_name)`：混淆矩阵可视化
- `main()`：主函数，实现综合分析界面

**技术特点**：
- 整合三种机器学习模型
- 提供多模型性能对比
- 实现了更丰富的可视化功能
- 支持三模型同时预测和结果对比
- 优化了用户交互体验

## 代码结构对比

| 功能 | loan_approval_analysis.py | loan.py | comprehensive_loan_analysis.py |
|------|---------------------------|---------|--------------------------------|
| 逻辑回归 | ✓ | ✗ | ✓ |
| 随机森林 | ✓ | ✗ | ✓ |
| 决策树 | ✗ | ✓ | ✓ |
| 超参数优化 | ✗ | ✓ | ✓ |
| Streamlit界面 | ✓ | ✗ | ✓ |
| 多模型对比 | ✗ | ✗ | ✓ |
| 决策树可视化 | ✗ | ✓ | ✓ |
| 交互式预测 | ✓ | ✗ | ✓ |

## 注意事项

- 确保 `loan_approval.csv` 文件与Python脚本在同一目录下
- 首次运行可能需要较长时间加载和训练模型
- 建议使用Python 3.7或更高版本

## 扩展建议

1. **添加更多模型**：如支持向量机、梯度提升树等
2. **优化超参数**：对所有模型进行更全面的超参数调优
3. **添加特征工程**：创建新的特征组合
4. **实现模型部署**：将模型部署为API服务
5. **添加更多可视化**：如ROC曲线、学习曲线等

## 许可证

本项目仅供学习和研究使用。
