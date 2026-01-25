"""
YOLOv5训练器 - 封装YOLOv5训练过程
"""
import subprocess
import os
import sys
import yaml
import shutil
from pathlib import Path
import re


class YOLOTrainer:
    """YOLOv5训练封装类"""
    
    def __init__(self, yolov5_path, data_yaml, device='0'):
        """
        初始化训练器
        
        Args:
            yolov5_path: YOLOv5 train.py的路径
            data_yaml: 数据集配置文件路径
            device: GPU设备编号
        """
        self.yolov5_path = Path(yolov5_path)
        self.yolov5_dir = self.yolov5_path.parent
        self.data_yaml = data_yaml
        self.device = device
        
        # 验证路径
        if not self.yolov5_path.exists():
            raise FileNotFoundError(f"找不到train.py: {self.yolov5_path}")
        
        print(f"✓ YOLOv5训练器初始化成功")
        print(f"  - YOLOv5路径: {self.yolov5_dir}")
        print(f"  - 数据配置: {self.data_yaml}")
        print(f"  - GPU设备: {self.device}")
    
    def _create_hyp_file(self, params, experiment_name):
        """
        创建超参数配置文件
        
        Args:
            params: 参数字典
            experiment_name: 实验名称
            
        Returns:
            hyp_path: 超参数文件路径
        """
        # 加载默认超参数模板
        default_hyp_path = self.yolov5_dir / 'data' / 'hyps' / 'hyp.scratch-low.yaml'
        
        if default_hyp_path.exists():
            with open(default_hyp_path, 'r') as f:
                hyp = yaml.safe_load(f)
        else:
            # 如果没有默认文件，创建基础配置
            hyp = {
                'lr0': 0.01,
                'lrf': 0.1,
                'momentum': 0.937,
                'weight_decay': 0.0005,
                'warmup_epochs': 3.0,
                'warmup_momentum': 0.8,
                'warmup_bias_lr': 0.1,
                'box': 0.05,
                'cls': 0.5,
                'cls_pw': 1.0,
                'obj': 1.0,
                'obj_pw': 1.0,
                'iou_t': 0.20,
                'anchor_t': 4.0,
                'fl_gamma': 0.0,
                'hsv_h': 0.015,
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 0.0,
                'translate': 0.1,
                'scale': 0.5,
                'shear': 0.0,
                'perspective': 0.0,
                'flipud': 0.0,
                'fliplr': 0.5,
                'mosaic': 1.0,
                'mixup': 0.0,
                'copy_paste': 0.0
            }
        
        # 更新我们要调整的参数
        if 'lr0' in params:
            hyp['lr0'] = float(params['lr0'])
        if 'momentum' in params:
            hyp['momentum'] = float(params['momentum'])
        if 'weight_decay' in params:
            hyp['weight_decay'] = float(params['weight_decay'])
        if 'warmup_epochs' in params:
            hyp['warmup_epochs'] = float(params['warmup_epochs'])
        if 'mosaic' in params:
            hyp['mosaic'] = float(params['mosaic'])
        if 'iou_t' in params:
            hyp['iou_t'] = float(params['iou_t'])
        
        # 创建 hyp 目录
        hyp_dir = self.yolov5_dir / 'runs' / 'hyps'
        hyp_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存超参数文件
        hyp_path = hyp_dir / f'{experiment_name}.yaml'
        with open(hyp_path, 'w') as f:
            yaml.dump(hyp, f, default_flow_style=False)
        
        print(f"✓ 创建超参数文件: {hyp_path}")
        
        return hyp_path
    
    def train(self, params, experiment_name, quick_eval=False):
        """
        执行训练
        
        Args:
            params: 训练参数字典
            experiment_name: 实验名称
            quick_eval: 是否快速评估模式
        
        Returns:
            metrics: 训练指标字典
        """
        # 创建超参数文件
        hyp_path = self._create_hyp_file(params, experiment_name)
        
        # 构建命令
        cmd = self._build_command(params, experiment_name, hyp_path)
        
        print(f"\n{'='*60}")
        print(f"开始训练: {experiment_name}")
        print(f"{'='*60}")
        print(f"命令: {' '.join(cmd)}")
        print(f"{'='*60}\n")
        
        try:
            # 执行训练
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                cwd=str(self.yolov5_dir),
                encoding='utf-8',
                errors='ignore'
            )
            
            # 实时输出训练日志
            last_metrics = {}
            for line in process.stdout:
                print(line, end='')
                # 尝试解析指标
                metrics = self._parse_metrics(line)
                if metrics:
                    last_metrics.update(metrics)
            
            process.wait()
            
            if process.returncode != 0:
                print(f"⚠️  训练进程异常退出，返回码: {process.returncode}")
            
            # 读取最终结果
            final_metrics = self._read_results(experiment_name)
            
            # 合并指标
            if final_metrics:
                last_metrics.update(final_metrics)
            
            print(f"\n✓ 训练完成: {experiment_name}")
            print(f"  最终指标: {last_metrics}\n")
            
            return last_metrics
            
        except Exception as e:
            print(f"❌ 训练过程出错: {e}")
            return self._get_default_metrics()
    
    def _build_command(self, params, experiment_name, hyp_path):
        """构建训练命令 - 使用 hyp 文件"""
        cmd = [
            sys.executable,  # Python解释器
            str(self.yolov5_path),
            '--data', self.data_yaml,
            '--weights', params.get('weights', 'yolov5s.pt'),
            '--hyp', str(hyp_path),  # 使用超参数文件
            '--device', str(self.device),
            '--project', 'runs/train',
            '--name', experiment_name,
            '--exist-ok',
        ]
        
        # 只添加不在 hyp.yaml 中的参数
        # 这些参数直接通过命令行传递
        if 'batch_size' in params:
            cmd.extend(['--batch', str(params['batch_size'])])
        if 'epochs' in params:
            cmd.extend(['--epochs', str(params['epochs'])])
        if 'optimizer' in params:
            cmd.extend(['--optimizer', params['optimizer']])
        if 'imgsz' in params:
            cmd.extend(['--imgsz', str(params['imgsz'])])
        if 'workers' in params:
            cmd.extend(['--workers', str(params['workers'])])
        if 'cache' in params and params['cache']:
            cmd.append('--cache')
        if 'patience' in params:
            cmd.extend(['--patience', str(params['patience'])])
        if 'save_period' in params:
            cmd.extend(['--save-period', str(params['save_period'])])
        
        return cmd
    
    def _parse_metrics(self, line):
        """从训练输出中解析指标"""
        metrics = {}
        
        # 解析mAP等指标
        # 示例输出: "      all        100      0.998      0.995      0.995      0.818"
        # 对应: class, images, precision, recall, mAP@0.5, mAP@0.5:0.95
        
        patterns = [
            (r'all\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', 
             ['precision', 'recall', 'mAP50', 'mAP50_95']),
        ]
        
        for pattern, names in patterns:
            match = re.search(pattern, line)
            if match:
                for i, name in enumerate(names, 1):
                    try:
                        metrics[name] = float(match.group(i))
                    except:
                        pass
        
        return metrics
    
    def _read_results(self, experiment_name):
        """读取训练结果文件"""
        results_file = self.yolov5_dir / 'runs' / 'train' / experiment_name / 'results.csv'
        
        if not results_file.exists():
            print(f"⚠️  找不到结果文件: {results_file}")
            return {}
        
        try:
            import pandas as pd
            df = pd.read_csv(results_file)
            
            # 获取最后一行的结果
            last_row = df.iloc[-1]
            
            metrics = {
                'mAP50': float(last_row.get('metrics/mAP_0.5', 0)),
                'mAP50_95': float(last_row.get('metrics/mAP_0.5:0.95', 0)),
                'precision': float(last_row.get('metrics/precision', 0)),
                'recall': float(last_row.get('metrics/recall', 0)),
                'box_loss': float(last_row.get('train/box_loss', 0)),
                'obj_loss': float(last_row.get('train/obj_loss', 0)),
                'cls_loss': float(last_row.get('train/cls_loss', 0)),
            }
            
            return metrics
            
        except Exception as e:
            print(f"⚠️  读取结果文件失败: {e}")
            return {}
    
    def _get_default_metrics(self):
        """返回默认指标（训练失败时）"""
        return {
            'mAP50': 0.0,
            'mAP50_95': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'box_loss': 999.9,
            'obj_loss': 999.9,
            'cls_loss': 999.9,
        }
    
    def cleanup_experiment(self, experiment_name, keep_best=True):
        """清理实验文件，节省磁盘空间"""
        exp_dir = self.yolov5_dir / 'runs' / 'train' / experiment_name
        
        if not exp_dir.exists():
            return
        
        try:
            # 保留best.pt和results.csv
            keep_files = ['results.csv']
            if keep_best:
                keep_files.append('best.pt')
            
            for item in exp_dir.iterdir():
                if item.name not in keep_files:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
            
            print(f"✓ 清理完成: {experiment_name}")
            
        except Exception as e:
            print(f"⚠️  清理失败: {e}")