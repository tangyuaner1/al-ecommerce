print("Hello World!")
print("Testing Python environment...")

# 导入基本库
try:
    import pandas as pd
    print("pandas imported successfully")
except Exception as e:
    print(f"Error importing pandas: {e}")

try:
    import numpy as np
    print("numpy imported successfully")
except Exception as e:
    print(f"Error importing numpy: {e}")

try:
    from sklearn import tree
    print("scikit-learn imported successfully")
except Exception as e:
    print(f"Error importing scikit-learn: {e}")

print("Test completed!")
