## YOLOv5自动调参工具


### 运行

**运行遗传算法：**
```bash
python main.py --algorithm ga
```

**运行PSO：**
```bash
python main.py --algorithm pso
```

**运行两种算法对比：**
```bash
python main.py --algorithm both
```

## 项目结构

```
yolo_auto_tuner/
├── config/                      # 配置文件
│   ├── param_space.yaml         # 参数空间定义
│   ├── ga_config.yaml           # 遗传算法配置
│   └── pso_config.yaml          # PSO配置
├── optimizer/                   # 优化算法
│   ├── genetic_algorithm.py     # 遗传算法实现
│   └── pso_algorithm.py         # PSO实现
├── trainer/                     # 训练模块
│   ├── yolo_trainer.py          # YOLOv5训练封装
│   └── evaluator.py             # 适应度评估
├── utils/                       # 工具模块
│   ├── logger.py                # 日志记录
│   └── visualizer.py            # 可视化工具
├── results/                     # 结果目录
│   ├── logs/                    # 训练日志和CSV
│   └── plots/                   # 可视化图表
├── main.py                      # 主程序
├── requirements.txt             # 依赖文件
└── README.md                    # 说明文档
```

## 配置说明

### 参数空间配置 (param_space.yaml)

定义要优化的超参数及其范围：

```yaml
parameters:
  # 批量大小
  batch_size:
    type: 'discrete'
    values: [16, 32, 48, 64]
  
  # 学习率
  lr0:
    type: 'continuous'
    min: 0.0001
    max: 0.01
    log_scale: true  # 对数尺度采样
  
  # 训练轮数
  epochs:
    type: 'integer'
    min: 100
    max: 300
```

**参数类型说明：**
- `continuous`: 连续值（如学习率）
- `integer`: 整数值（如epoch）
- `discrete`: 离散值（如batch_size的几个固定值）
- `categorical`: 类别值（如优化器类型）

### 遗传算法配置 (ga_config.yaml)

```yaml
population:
  size: 12  # 种群大小

evolution:
  generations: 20  # 最大进化代数
  early_stopping: 5  # 连续N代无改进则停止

selection:
  method: 'tournament'  # 选择方法
  elite_size: 2  # 精英保留数量

crossover:
  rate: 0.8  # 交叉概率
  method: 'uniform'  # 交叉方法

mutation:
  rate: 0.2  # 变异概率
  method: 'adaptive'  # 自适应变异
```

### PSO配置 (pso_config.yaml)

```yaml
swarm:
  size: 10  # 粒子数量

pso_params:
  w: 0.7   # 惯性权重
  c1: 1.5  # 个体学习因子
  c2: 1.5  # 全局学习因子
  adaptive_w: true  # 自适应权重
```

### 适应度权重配置

在 `ga_config.yaml` 或 `pso_config.yaml` 中：

```yaml
fitness:
  weights:
    mAP50: 0.5       # mAP@0.5权重 (主要指标)
    mAP50_95: 0.3    # mAP@0.5:0.95权重
    precision: 0.1   # 精确率权重
    recall: 0.1      # 召回率权重
```

## 结果输出

### 日志文件

运行后会在 `results/logs/` 生成：

1. **experiment_YYYYMMDD_HHMMSS.log** - 详细训练日志
2. **results_YYYYMMDD_HHMMSS.json** - JSON格式结果
3. **results_YYYYMMDD_HHMMSS.csv** - CSV表格，可用Excel打开

### 可视化图表

在 `results/plots/` 生成：

1. **fitness_evolution_GA.png** - 适应度进化曲线
2. **parameter_distribution.png** - 参数分布与适应度关系
3. **metrics_comparison.png** - Top 10个体的指标对比
4. **correlation_matrix.png** - 参数-指标相关性热力图
5. **best_vs_worst.png** - 最优vs最差个体对比
