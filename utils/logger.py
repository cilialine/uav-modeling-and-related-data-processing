"""
日志记录和实验追踪工具
"""
import os
import json
import yaml
import pandas as pd
from datetime import datetime
from pathlib import Path
import logging


class ExperimentLogger:
    """实验日志记录器"""
    
    def __init__(self, log_dir='results/logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建时间戳
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 设置日志文件
        self.log_file = self.log_dir / f'experiment_{self.timestamp}.log'
        self.results_file = self.log_dir / f'results_{self.timestamp}.json'
        self.csv_file = self.log_dir / f'results_{self.timestamp}.csv'
        
        # 配置logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # 实验结果存储
        self.results = []
        self.best_result = None
        
    def log_info(self, message):
        """记录信息"""
        self.logger.info(message)
    
    def log_warning(self, message):
        """记录警告"""
        self.logger.warning(message)
    
    def log_error(self, message):
        """记录错误"""
        self.logger.error(message)
    
    def log_experiment_start(self, config):
        """记录实验开始"""
        self.log_info("="*80)
        self.log_info("实验开始")
        self.log_info(f"时间戳: {self.timestamp}")
        self.log_info("配置信息:")
        self.log_info(yaml.dump(config, allow_unicode=True, default_flow_style=False))
        self.log_info("="*80)
    
    def log_generation(self, generation, population, fitness_scores):
        """记录每一代的信息"""
        best_idx = fitness_scores.index(max(fitness_scores))
        avg_fitness = sum(fitness_scores) / len(fitness_scores)
        
        self.log_info(f"\n{'='*60}")
        self.log_info(f"第 {generation} 代")
        self.log_info(f"{'='*60}")
        self.log_info(f"最优适应度: {fitness_scores[best_idx]:.4f}")
        self.log_info(f"平均适应度: {avg_fitness:.4f}")
        self.log_info(f"最优参数: {population[best_idx]}")
    
    def log_individual(self, individual_id, params, metrics, fitness):
        """记录单个个体的训练结果"""
        result = {
            'timestamp': datetime.now().isoformat(),
            'individual_id': individual_id,
            'params': params,
            'metrics': metrics,
            'fitness': fitness
        }
        
        self.results.append(result)
        
        # 更新最优结果
        if self.best_result is None or fitness > self.best_result['fitness']:
            self.best_result = result.copy()
        
        # 保存到文件
        self._save_results()
        
        self.log_info(f"\n个体 {individual_id} 训练完成:")
        self.log_info(f"  适应度: {fitness:.4f}")
        self.log_info(f"  mAP@0.5: {metrics.get('mAP50', 0):.4f}")
        self.log_info(f"  mAP@0.5:0.95: {metrics.get('mAP50_95', 0):.4f}")
    
    def _save_results(self):
        """保存结果到文件"""
        # 保存JSON
        with open(self.results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'all_results': self.results,
                'best_result': self.best_result
            }, f, indent=2, ensure_ascii=False)
        
        # 保存CSV
        if self.results:
            df = self._results_to_dataframe()
            df.to_csv(self.csv_file, index=False, encoding='utf-8-sig')
    
    def _results_to_dataframe(self):
        """将结果转换为DataFrame"""
        rows = []
        for r in self.results:
            row = {
                'individual_id': r['individual_id'],
                'fitness': r['fitness'],
                'timestamp': r['timestamp']
            }
            # 添加参数
            for k, v in r['params'].items():
                row[f'param_{k}'] = v
            # 添加指标
            for k, v in r['metrics'].items():
                row[f'metric_{k}'] = v
            rows.append(row)
        
        return pd.DataFrame(rows)
    
    def log_experiment_end(self):
        """记录实验结束"""
        self.log_info("\n" + "="*80)
        self.log_info("实验结束")
        self.log_info(f"总共评估: {len(self.results)} 个个体")
        
        if self.best_result:
            self.log_info("\n最优结果:")
            self.log_info(f"  适应度: {self.best_result['fitness']:.4f}")
            self.log_info(f"  参数: {self.best_result['params']}")
            self.log_info(f"  指标: {self.best_result['metrics']}")
        
        self.log_info(f"\n结果已保存到:")
        self.log_info(f"  日志: {self.log_file}")
        self.log_info(f"  JSON: {self.results_file}")
        self.log_info(f"  CSV: {self.csv_file}")
        self.log_info("="*80)
    
    def get_results_dataframe(self):
        """获取结果DataFrame"""
        if not self.results:
            return pd.DataFrame()
        return self._results_to_dataframe()
    
    def get_best_result(self):
        """获取最优结果"""
        return self.best_result
