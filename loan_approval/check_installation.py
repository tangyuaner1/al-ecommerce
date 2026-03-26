try:
    import xgboost
    print("XGBoost 安装成功！版本:", xgboost.__version__)
except ImportError:
    print("XGBoost 安装失败")

try:
    import lightgbm
    print("LightGBM 安装成功！版本:", lightgbm.__version__)
except ImportError:
    print("LightGBM 安装失败")
