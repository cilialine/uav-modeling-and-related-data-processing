"""
训练模块
"""
from .yolo_trainer import YOLOTrainer
from .evaluator import FitnessEvaluator, QuickEvaluator

__all__ = ['YOLOTrainer', 'FitnessEvaluator', 'QuickEvaluator']
