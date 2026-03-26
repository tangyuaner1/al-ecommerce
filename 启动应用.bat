@echo off
chcp 65001 >nul
echo ========================================
echo   电商GMV预测系统 - 启动脚本
echo ========================================
echo.
echo 请选择要启动的应用：
echo   1. tkinter桌面应用（推荐，无需额外安装）
echo   2. Streamlit Web应用（需要安装streamlit）
echo   3. 手动实现模型（教学演示）
echo   4. 测试模型性能
echo.
set /p choice="请输入选项 (1-4): "

if "%choice%"=="1" (
    echo.
    echo 正在启动tkinter桌面应用...
    python gmv_prediction_gui.py
) else if "%choice%"=="2" (
    echo.
    echo 正在启动Streamlit Web应用...
    python -m streamlit run gmv_prediction_app.py
) else if "%choice%"=="3" (
    echo.
    echo 正在运行手动实现模型...
    python ecommerce_manual.py
) else if "%choice%"=="4" (
    echo.
    echo 正在测试模型性能...
    python test_model_with_output.py
    echo.
    echo 测试完成！查看 test_results.txt 获取结果
    pause
) else (
    echo.
    echo 无效选项，请重新运行脚本
    pause
)
