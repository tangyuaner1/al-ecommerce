# 项目文件索引

## 📁 完整文件列表

### 📊 数据文件
| 文件名 | 大小 | 说明 | 用途 |
|--------|------|------|------|
| `ecommerce_gmv_simple.csv` | ~15KB | 历史销售数据 | 模型训练和预测的基础数据 |

### 🖥️ 应用程序
| 文件名 | 大小 | 说明 | 推荐度 |
|--------|------|------|--------|
| `gmv_prediction_gui.py` | ~12KB | tkinter桌面应用 | ⭐⭐⭐⭐⭐ 强烈推荐 |
| `gmv_prediction_app.py` | ~8KB | Streamlit Web应用 | ⭐⭐⭐⭐ 可选 |

### 🧪 测试脚本
| 文件名 | 大小 | 说明 | 用途 |
|--------|------|------|------|
| `test_model.py` | ~4KB | 基础测试脚本 | 验证模型功能 |
| `test_model_with_output.py` | ~4KB | 带输出的测试脚本 | 生成测试报告 |

### 📚 文档文件
| 文件名 | 大小 | 说明 | 推荐阅读顺序 |
|--------|------|------|--------------|
| `README.md` | ~15KB | 完整使用指南 | 1️⃣ 首先阅读 |
| `QUICKSTART.md` | ~5KB | 快速入门指南 | 2️⃣ 快速上手 |
| `PROJECT_INDEX.md` | 本文件 | 项目文件索引 | 3️⃣ 了解项目结构 |

### 🔧 参考代码
| 文件名 | 大小 | 说明 | 用途 |
|--------|------|------|------|
| `ecommerce_manual.py` | ~6KB | 手动实现梯度下降 | 学习模型原理 |

### 📄 输出文件
| 文件名 | 大小 | 说明 | 生成方式 |
|--------|------|------|----------|
| `test_results.txt` | ~1KB | 模型测试结果 | 运行test_model_with_output.py |

---

## 🎯 快速导航

### 我想... 🤔

#### ...快速开始使用系统
1. 阅读 [QUICKSTART.md](QUICKSTART.md)
2. 运行 `python gmv_prediction_gui.py`
3. 按照指南操作

#### ...了解系统详细功能
1. 阅读 [README.md](README.md)
2. 查看各功能模块说明
3. 尝试不同的参数设置

#### ...学习模型原理
1. 查看 [ecommerce_manual.py](ecommerce_manual.py)
2. 理解梯度下降算法
3. 分析特征工程方法

#### ...测试模型性能
1. 运行 `python test_model_with_output.py`
2. 查看 [test_results.txt](test_results.txt)
3. 分析RMSE和R²指标

#### ...进行批量预测
1. 参考 [README.md](README.md) 中的批量预测示例
2. 修改代码实现批量处理
3. 导出预测结果

#### ...优化模型性能
1. 调整学习率和迭代次数
2. 尝试添加新特征
3. 考虑使用更复杂的算法

---

## 📋 文件依赖关系

```
ecommerce_gmv_simple.csv (数据源)
    ↓
gmv_prediction_gui.py (主应用)
    ├─→ test_model.py (测试)
    ├─→ test_model_with_output.py (测试)
    └─→ ecommerce_manual.py (参考)

gmv_prediction_app.py (Web应用)
    └─→ ecommerce_gmv_simple.csv (数据源)

README.md (文档)
QUICKSTART.md (文档)
PROJECT_INDEX.md (文档)
```

---

## 🔍 文件详细说明

### 核心应用文件

#### 1. gmv_prediction_gui.py
**功能**：桌面GUI应用
**技术栈**：Python + tkinter + matplotlib + scikit-learn
**主要模块**：
- 数据加载与预处理
- 模型训练（梯度下降）
- 交互式预测
- 数据可视化
**使用场景**：日常使用、交互式分析

#### 2. gmv_prediction_app.py
**功能**：Web应用
**技术栈**：Python + Streamlit + matplotlib + scikit-learn
**主要模块**：
- 数据加载与缓存
- 侧边栏参数配置
- 实时预测
- 响应式图表
**使用场景**：团队分享、远程访问

### 测试文件

#### 3. test_model.py
**功能**：基础模型测试
**输出**：控制台输出
**用途**：快速验证模型功能

#### 4. test_model_with_output.py
**功能**：带文件输出的测试
**输出**：test_results.txt
**用途**：生成测试报告、性能评估

### 参考文件

#### 5. ecommerce_manual.py
**功能**：手动实现梯度下降
**用途**：教学演示、理解算法原理
**特点**：不使用scikit-learn的线性回归API

### 文档文件

#### 6. README.md
**内容**：
- 项目概述
- 文件说明
- 环境配置
- 使用指南
- 功能说明
- 业务应用
- 常见问题
**适合**：全面了解项目

#### 7. QUICKSTART.md
**内容**：
- 5分钟快速开始
- 常用场景
- 关键指标说明
- 快速技巧
**适合**：快速上手

#### 8. PROJECT_INDEX.md
**内容**：
- 完整文件列表
- 快速导航
- 文件依赖关系
**适合**：了解项目结构

---

## 🚀 推荐使用流程

### 新用户流程
```
1. 阅读 QUICKSTART.md (5分钟)
   ↓
2. 安装依赖 (2分钟)
   ↓
3. 运行 GUI应用 (1分钟)
   ↓
4. 训练模型 (1分钟)
   ↓
5. 进行预测 (1分钟)
   ↓
6. 查看可视化 (2分钟)
```

### 进阶用户流程
```
1. 阅读 README.md (15分钟)
   ↓
2. 理解模型原理 (10分钟)
   ↓
3. 运行测试脚本 (1分钟)
   ↓
4. 分析测试结果 (5分钟)
   ↓
5. 优化模型参数 (10分钟)
   ↓
6. 批量预测 (5分钟)
```

### 开发者流程
```
1. 查看 ecommerce_manual.py (15分钟)
   ↓
2. 理解梯度下降算法 (20分钟)
   ↓
3. 修改代码实现新功能 (30分钟)
   ↓
4. 测试新功能 (10分钟)
   ↓
5. 更新文档 (10分钟)
```

---

## 📊 文件大小统计

```
数据文件：    ~15KB
应用程序：    ~20KB
测试脚本：    ~8KB
文档文件：    ~20KB
参考代码：    ~6KB
输出文件：    ~1KB
─────────────────
总计：        ~70KB
```

---

## 💾 备份建议

### 重要文件（建议备份）
- `ecommerce_gmv_simple.csv` - 原始数据
- `test_results.txt` - 测试结果
- 任何修改后的代码文件

### 可重新生成的文件
- `test_results.txt` - 可通过运行测试脚本重新生成
- 模型参数 - 可通过重新训练生成

---

## 🔐 安全注意事项

1. **数据隐私**：
   - 不要将包含敏感信息的CSV文件上传到公共平台
   - 定期备份原始数据

2. **代码安全**：
   - 不要运行来源不明的Python脚本
   - 定期更新依赖库

3. **系统安全**：
   - 使用虚拟环境隔离项目依赖
   - 定期检查系统安全更新

---

## 📞 获取更多帮助

### 文档资源
- [README.md](README.md) - 完整使用指南
- [QUICKSTART.md](QUICKSTART.md) - 快速入门指南
- [test_results.txt](test_results.txt) - 模型性能报告

### 代码资源
- [gmv_prediction_gui.py](gmv_prediction_gui.py) - 主应用代码
- [ecommerce_manual.py](ecommerce_manual.py) - 算法原理代码

### 在线资源
- Python官方文档：https://docs.python.org/
- scikit-learn文档：https://scikit-learn.org/
- matplotlib文档：https://matplotlib.org/

---

**祝您使用愉快！** 🎉