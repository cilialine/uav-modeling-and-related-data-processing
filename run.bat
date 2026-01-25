@echo off
REM YOLOv5自动调参工具 - Windows启动脚本
REM ==========================================

echo ========================================
echo   YOLOv5自动调参工具
echo ========================================
echo.

REM 检查Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

echo [√] Python环境检测通过
echo.

REM 询问用户选择
echo 请选择优化算法:
echo   1. 遗传算法 (GA)
echo   2. 粒子群算法 (PSO)
echo   3. 两者对比
echo.

set /p choice="请输入选择 (1/2/3): "

if "%choice%"=="1" (
    set algorithm=ga
    echo.
    echo [开始] 运行遗传算法优化...
) else if "%choice%"=="2" (
    set algorithm=pso
    echo.
    echo [开始] 运行PSO优化...
) else if "%choice%"=="3" (
    set algorithm=both
    echo.
    echo [开始] 运行GA和PSO对比...
) else (
    echo [错误] 无效选择
    pause
    exit /b 1
)

echo.
echo ========================================
echo   开始优化
echo ========================================
echo.

REM 运行主程序
python main.py --algorithm %algorithm%

echo.
echo ========================================
echo   优化完成
echo ========================================
echo.
echo 结果已保存到:
echo   - 日志: results/logs/
echo   - 图表: results/plots/
echo.

pause
