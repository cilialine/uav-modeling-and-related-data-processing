"""
模块测试脚本 - 验证所有模块是否正确安装和导入
"""
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """测试所有模块导入"""
    print("="*60)
    print("测试模块导入...")
    print("="*60 + "\n")
    
    tests = []
    
    # 测试基础库
    try:
        import numpy as np
        tests.append(("NumPy", "✓", np.__version__))
    except ImportError as e:
        tests.append(("NumPy", "✗", str(e)))
    
    try:
        import pandas as pd
        tests.append(("Pandas", "✓", pd.__version__))
    except ImportError as e:
        tests.append(("Pandas", "✗", str(e)))
    
    try:
        import yaml
        tests.append(("PyYAML", "✓", "OK"))
    except ImportError as e:
        tests.append(("PyYAML", "✗", str(e)))
    
    try:
        import matplotlib
        tests.append(("Matplotlib", "✓", matplotlib.__version__))
    except ImportError as e:
        tests.append(("Matplotlib", "✗", str(e)))
    
    try:
        import seaborn
        tests.append(("Seaborn", "✓", seaborn.__version__))
    except ImportError as e:
        tests.append(("Seaborn", "✗", str(e)))
    
    # 测试项目模块
    try:
        from optimizer import GeneticAlgorithm, ParticleSwarmOptimization
        tests.append(("优化器模块", "✓", "OK"))
    except ImportError as e:
        tests.append(("优化器模块", "✗", str(e)))
    
    try:
        from trainer import YOLOTrainer, FitnessEvaluator
        tests.append(("训练器模块", "✓", "OK"))
    except ImportError as e:
        tests.append(("训练器模块", "✗", str(e)))
    
    try:
        from utils import ExperimentLogger, Visualizer
        tests.append(("工具模块", "✓", "OK"))
    except ImportError as e:
        tests.append(("工具模块", "✗", str(e)))
    
    # 打印结果
    print(f"{'模块':<20} {'状态':<8} {'版本/信息'}")
    print("-"*60)
    for name, status, info in tests:
        print(f"{name:<20} {status:<8} {info}")
    
    print("\n" + "="*60)
    
    # 统计
    success = sum(1 for t in tests if t[1] == "✓")
    total = len(tests)
    
    if success == total:
        print(f"✓ 所有模块测试通过！({success}/{total})")
        print("="*60 + "\n")
        return True
    else:
        print(f"✗ 部分模块测试失败 ({success}/{total})")
        print("="*60 + "\n")
        print("请运行以下命令安装缺失的依赖:")
        print("  pip install -r requirements.txt")
        return False


def test_config_files():
    """测试配置文件"""
    print("\n" + "="*60)
    print("测试配置文件...")
    print("="*60 + "\n")
    
    config_files = [
        'config/param_space.yaml',
        'config/ga_config.yaml',
        'config/pso_config.yaml',
    ]
    
    all_exist = True
    for config_file in config_files:
        if Path(config_file).exists():
            print(f"✓ {config_file}")
        else:
            print(f"✗ {config_file} (不存在)")
            all_exist = False
    
    print("\n" + "="*60)
    if all_exist:
        print("✓ 所有配置文件存在")
    else:
        print("✗ 部分配置文件缺失")
    print("="*60 + "\n")
    
    return all_exist


def test_directory_structure():
    """测试目录结构"""
    print("\n" + "="*60)
    print("测试目录结构...")
    print("="*60 + "\n")
    
    directories = [
        'config',
        'optimizer',
        'trainer',
        'utils',
        'results',
        'results/logs',
        'results/plots',
    ]
    
    all_exist = True
    for directory in directories:
        if Path(directory).exists():
            print(f"✓ {directory}/")
        else:
            print(f"✗ {directory}/ (不存在，将创建)")
            Path(directory).mkdir(parents=True, exist_ok=True)
            all_exist = False
    
    print("\n" + "="*60)
    if all_exist:
        print("✓ 目录结构完整")
    else:
        print("✓ 缺失目录已创建")
    print("="*60 + "\n")
    
    return True


def main():
    print("\n" + "="*60)
    print("YOLOv5自动调参工具 - 环境测试")
    print("="*60 + "\n")
    
    # 运行测试
    test1 = test_imports()
    test2 = test_config_files()
    test3 = test_directory_structure()
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60 + "\n")
    
    if test1 and test2 and test3:
        print("✅ 环境测试全部通过！")
        print("\n可以开始使用工具了:")
        print("  python main.py --algorithm ga")
    else:
        print("❌ 部分测试失败，请检查上述错误信息")
        if not test1:
            print("\n请先安装依赖:")
            print("  pip install -r requirements.txt")
    
    print("\n" + "="*60 + "\n")


if __name__ == '__main__':
    main()
