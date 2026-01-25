"""
评估器 - 计算适应度函数
"""
import numpy as np


class FitnessEvaluator:
    """适应度评估器"""
    
    def __init__(self, weights=None, penalties=None):
        """
        初始化评估器
        
        Args:
            weights: 指标权重字典 
                {
                    'mAP50': 0.5,
                    'mAP50_95': 0.3,
                    'precision': 0.1,
                    'recall': 0.1
                }
            penalties: 惩罚项配置（可选）
        """
        self.weights = weights or {
            'mAP50': 0.5,
            'mAP50_95': 0.3,
            'precision': 0.1,
            'recall': 0.1
        }
        
        self.penalties = penalties or {
            'enable': False,
            'long_training_time': 0.0,
            'high_memory': 0.0
        }
        
        # 归一化权重
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v/total_weight for k, v in self.weights.items()}
        
        print(f"✓ 适应度评估器初始化")
        print(f"  权重配置: {self.weights}")
    
    def calculate_fitness(self, metrics):
        """
        计算适应度值
        
        Args:
            metrics: 训练指标字典
                {
                    'mAP50': 0.85,
                    'mAP50_95': 0.60,
                    'precision': 0.88,
                    'recall': 0.82,
                    ...
                }
        
        Returns:
            fitness: 适应度值 (0-1之间)
        """
        if not metrics:
            return 0.0
        
        # 基础适应度：加权求和
        fitness = 0.0
        for metric_name, weight in self.weights.items():
            value = metrics.get(metric_name, 0.0)
            # 确保值在0-1之间
            value = max(0.0, min(1.0, value))
            fitness += weight * value
        
        # 应用惩罚项（如果启用）
        if self.penalties.get('enable', False):
            fitness = self._apply_penalties(fitness, metrics)
        
        # 确保适应度在0-1之间
        fitness = max(0.0, min(1.0, fitness))
        
        return fitness
    
    def _apply_penalties(self, fitness, metrics):
        """应用惩罚项"""
        # 训练时间惩罚
        if 'training_time' in metrics:
            time_penalty = self.penalties.get('long_training_time', 0.0)
            # 假设超过2小时开始惩罚
            if metrics['training_time'] > 7200:  # 秒
                fitness -= time_penalty * (metrics['training_time'] - 7200) / 7200
        
        # 显存惩罚
        if 'memory_usage' in metrics:
            memory_penalty = self.penalties.get('high_memory', 0.0)
            # 假设超过12GB开始惩罚
            if metrics['memory_usage'] > 12:  # GB
                fitness -= memory_penalty * (metrics['memory_usage'] - 12) / 12
        
        return fitness
    
    def evaluate_population(self, metrics_list):
        """
        评估整个种群
        
        Args:
            metrics_list: 指标列表，每个元素是一个metrics字典
        
        Returns:
            fitness_list: 适应度列表
        """
        return [self.calculate_fitness(m) for m in metrics_list]
    
    def get_fitness_breakdown(self, metrics):
        """
        获取适应度分解（用于调试和分析）
        
        Returns:
            breakdown: 各项指标的贡献
        """
        breakdown = {}
        total_fitness = 0.0
        
        for metric_name, weight in self.weights.items():
            value = metrics.get(metric_name, 0.0)
            value = max(0.0, min(1.0, value))
            contribution = weight * value
            breakdown[metric_name] = {
                'value': value,
                'weight': weight,
                'contribution': contribution
            }
            total_fitness += contribution
        
        breakdown['total_fitness'] = total_fitness
        
        return breakdown


class QuickEvaluator:
    """快速评估器 - 用于提前终止表现差的个体"""
    
    def __init__(self, threshold=0.3, quick_epochs=30):
        """
        Args:
            threshold: 适应度阈值，低于此值使用快速评估
            quick_epochs: 快速评估的epoch数
        """
        self.threshold = threshold
        self.quick_epochs = quick_epochs
    
    def should_quick_eval(self, fitness_history, current_generation):
        """
        判断是否应该使用快速评估
        
        Args:
            fitness_history: 历史适应度列表
            current_generation: 当前代数
        
        Returns:
            bool: 是否使用快速评估
        """
        # 第一代不使用快速评估
        if current_generation == 0:
            return False
        
        # 如果有历史记录，判断是否低于阈值
        if fitness_history:
            avg_fitness = np.mean(fitness_history)
            return avg_fitness < self.threshold
        
        return False
    
    def adjust_epochs(self, params, use_quick_eval):
        """
        调整训练epoch数
        
        Args:
            params: 参数字典
            use_quick_eval: 是否使用快速评估
        
        Returns:
            adjusted_params: 调整后的参数
        """
        adjusted_params = params.copy()
        
        if use_quick_eval:
            original_epochs = adjusted_params.get('epochs', 100)
            adjusted_params['epochs'] = min(self.quick_epochs, original_epochs)
            print(f"快速评估模式: epochs {original_epochs} -> {adjusted_params['epochs']}")
        
        return adjusted_params
