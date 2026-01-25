"""
YOLOv5自动调参工具 - 主程序
使用遗传算法(GA)和粒子群算法(PSO)优化YOLOv5超参数
"""
import yaml
import argparse
import sys
from pathlib import Path

# 添加项目路径到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from optimizer import GeneticAlgorithm, ParticleSwarmOptimization
from trainer import YOLOTrainer, FitnessEvaluator, QuickEvaluator
from utils import ExperimentLogger, Visualizer


def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def run_genetic_algorithm(args):
    """运行遗传算法优化"""
    print("\n" + "="*80)
    print("🧬 开始遗传算法优化")
    print("="*80 + "\n")
    
    # 加载配置
    param_config = load_config(args.param_config)
    ga_config = load_config(args.ga_config)
    
    # 初始化组件
    logger = ExperimentLogger(args.log_dir)
    trainer = YOLOTrainer(
        yolov5_path=param_config['yolov5']['train_script'],
        data_yaml=param_config['yolov5']['data_yaml'],
        device=param_config['yolov5']['device']
    )
    evaluator = FitnessEvaluator(
        weights=ga_config['fitness']['weights'],
        penalties=ga_config['fitness']['penalties']
    )
    quick_evaluator = QuickEvaluator(
        threshold=ga_config['acceleration'].get('quick_eval_threshold', 0.3),
        quick_epochs=ga_config['acceleration'].get('quick_eval_epochs', 30)
    )
    
    # 初始化GA
    ga = GeneticAlgorithm(
        param_space=param_config['parameters'],
        config=ga_config
    )
    
    # 记录实验开始
    experiment_config = {
        'algorithm': 'Genetic Algorithm',
        'param_space': param_config['parameters'],
        'ga_config': ga_config
    }
    logger.log_experiment_start(experiment_config)
    
    # 初始化种群
    population = ga.initialize_population()
    
    # 最优结果追踪
    best_fitness_history = []
    no_improvement_count = 0
    
    # 主循环
    for generation in range(ga.generations):
        logger.log_info(f"\n{'='*80}")
        logger.log_info(f"第 {generation + 1}/{ga.generations} 代")
        logger.log_info(f"{'='*80}")
        
        # 评估种群
        fitness_scores = []
        
        for idx, individual in enumerate(population):
            individual_id = f"gen_{generation}_ind_{idx}"
            logger.log_info(f"\n训练个体 {individual_id}...")
            
            # 准备训练参数
            train_params = individual.copy()
            train_params.update(param_config['fixed_params'])
            train_params['weights'] = param_config['yolov5']['weights']
            
            # 快速评估判断
            use_quick_eval = ga_config['acceleration'].get('quick_eval', False)
            if use_quick_eval and generation > 0:
                train_params = quick_evaluator.adjust_epochs(
                    train_params, 
                    quick_evaluator.should_quick_eval(best_fitness_history[-3:], generation)
                )
            
            # 训练
            metrics = trainer.train(
                params=train_params,
                experiment_name=individual_id,
                quick_eval=use_quick_eval
            )
            
            # 计算适应度
            fitness = evaluator.calculate_fitness(metrics)
            fitness_scores.append(fitness)
            
            # 记录结果
            logger.log_individual(individual_id, individual, metrics, fitness)
            
            # 清理中间文件
            trainer.cleanup_experiment(individual_id, keep_best=True)
        
        # 记录当代信息
        logger.log_generation(generation, population, fitness_scores)
        
        # 更新最优
        current_best = max(fitness_scores)
        best_fitness_history.append(current_best)
        
        # Early stopping检查
        if len(best_fitness_history) > 1:
            if current_best <= best_fitness_history[-2]:
                no_improvement_count += 1
            else:
                no_improvement_count = 0
        
        if no_improvement_count >= ga.early_stopping:
            logger.log_info(f"\n⏹️  连续 {ga.early_stopping} 代无改进，提前停止")
            break
        
        # 如果不是最后一代，进行进化
        if generation < ga.generations - 1:
            # 精英保留
            elites, elite_fitness = ga.elitism(population, fitness_scores)
            
            # 选择
            parents = ga.selection(population, fitness_scores)
            
            # 生成子代
            offspring = ga.create_offspring(parents)
            
            # 组合新种群：精英 + 子代
            population = elites + offspring[:ga.pop_size - ga.elite_size]
            
            # 更新变异率（自适应）
            ga.update_mutation_rate(generation)
            
            logger.log_info(f"\n✓ 新种群生成完成，精英数: {len(elites)}")
    
    # 实验结束
    logger.log_experiment_end()
    
    # 生成可视化
    visualizer = Visualizer(args.plot_dir)
    visualizer.create_summary_report(logger, algorithm_name='GA')
    
    return logger


def run_pso(args):
    """运行粒子群优化"""
    print("\n" + "="*80)
    print("开始粒子群优化")
    print("="*80 + "\n")
    
    # 加载配置
    param_config = load_config(args.param_config)
    pso_config = load_config(args.pso_config)
    
    # 初始化组件
    logger = ExperimentLogger(args.log_dir)
    trainer = YOLOTrainer(
        yolov5_path=param_config['yolov5']['train_script'],
        data_yaml=param_config['yolov5']['data_yaml'],
        device=param_config['yolov5']['device']
    )
    evaluator = FitnessEvaluator(
        weights=pso_config['fitness']['weights'],
        penalties=pso_config['fitness']['penalties']
    )
    quick_evaluator = QuickEvaluator(
        threshold=pso_config['acceleration'].get('quick_eval_threshold', 0.3),
        quick_epochs=pso_config['acceleration'].get('quick_eval_epochs', 30)
    )
    
    # 初始化PSO
    pso = ParticleSwarmOptimization(
        param_space=param_config['parameters'],
        config=pso_config
    )
    
    # 记录实验开始
    experiment_config = {
        'algorithm': 'Particle Swarm Optimization',
        'param_space': param_config['parameters'],
        'pso_config': pso_config
    }
    logger.log_experiment_start(experiment_config)
    
    # 初始化粒子群
    particles = pso.initialize_swarm()
    
    # 最优结果追踪
    best_fitness_history = []
    no_improvement_count = 0
    
    # 主循环
    for iteration in range(pso.max_iterations):
        logger.log_info(f"\n{'='*80}")
        logger.log_info(f"第 {iteration + 1}/{pso.max_iterations} 次迭代")
        logger.log_info(f"{'='*80}")
        
        # 评估粒子群
        fitness_scores = []
        
        for idx, particle in enumerate(particles):
            particle_id = f"gen_{iteration}_ind_{idx}"
            logger.log_info(f"\n训练粒子 {particle_id}...")
            
            # 准备训练参数
            train_params = particle.copy()
            train_params.update(param_config['fixed_params'])
            train_params['weights'] = param_config['yolov5']['weights']
            
            # 快速评估判断
            use_quick_eval = pso_config['acceleration'].get('quick_eval', False)
            if use_quick_eval and iteration > 0:
                train_params = quick_evaluator.adjust_epochs(
                    train_params,
                    quick_evaluator.should_quick_eval(best_fitness_history[-3:], iteration)
                )
            
            # 训练
            metrics = trainer.train(
                params=train_params,
                experiment_name=particle_id,
                quick_eval=use_quick_eval
            )
            
            # 计算适应度
            fitness = evaluator.calculate_fitness(metrics)
            fitness_scores.append(fitness)
            
            # 记录结果
            logger.log_individual(particle_id, particle, metrics, fitness)
            
            # 清理中间文件
            trainer.cleanup_experiment(particle_id, keep_best=True)
        
        # 记录当代信息
        logger.log_generation(iteration, particles, fitness_scores)
        
        # 更新粒子群
        pso.update_particles(fitness_scores, iteration)
        
        # 更新最优
        current_best = max(fitness_scores)
        best_fitness_history.append(current_best)
        
        logger.log_info(f"\n全局最优适应度: {pso.global_best_fitness:.4f}")
        logger.log_info(f"全局最优参数: {pso.global_best}")
        
        # Early stopping检查
        if len(best_fitness_history) > 1:
            if current_best <= best_fitness_history[-2]:
                no_improvement_count += 1
            else:
                no_improvement_count = 0
        
        if no_improvement_count >= pso.early_stopping:
            logger.log_info(f"\n⏹️  连续 {pso.early_stopping} 次迭代无改进，提前停止")
            break
        
        # 更新粒子位置
        particles = pso.particles
    
    # 实验结束
    logger.log_experiment_end()
    
    # 生成可视化
    visualizer = Visualizer(args.plot_dir)
    visualizer.create_summary_report(logger, algorithm_name='PSO')
    
    return logger


def main():
    parser = argparse.ArgumentParser(description='YOLOv5自动调参工具')
    
    parser.add_argument('--algorithm', type=str, default='ga',
                       choices=['ga', 'pso', 'both'],
                       help='优化算法选择: ga(遗传算法), pso(粒子群), both(两者都运行)')
    
    parser.add_argument('--param_config', type=str,
                       default='config/param_space.yaml',
                       help='参数空间配置文件')
    
    parser.add_argument('--ga_config', type=str,
                       default='config/ga_config.yaml',
                       help='遗传算法配置文件')
    
    parser.add_argument('--pso_config', type=str,
                       default='config/pso_config.yaml',
                       help='PSO配置文件')
    
    parser.add_argument('--log_dir', type=str,
                       default='results/logs',
                       help='日志保存目录')
    
    parser.add_argument('--plot_dir', type=str,
                       default='results/plots',
                       help='图表保存目录')
    
    args = parser.parse_args()
    
    # 打印欢迎信息
    print("\n" + "="*80)
    print("🚀 YOLOv5自动调参工具")
    print("="*80)
    print(f"算法: {args.algorithm.upper()}")
    print(f"参数配置: {args.param_config}")
    print(f"日志目录: {args.log_dir}")
    print(f"图表目录: {args.plot_dir}")
    print("="*80 + "\n")
    
    # 运行优化
    if args.algorithm == 'ga':
        logger = run_genetic_algorithm(args)
    elif args.algorithm == 'pso':
        logger = run_pso(args)
    elif args.algorithm == 'both':
        print("\n🔥 运行GA和PSO进行对比...\n")
        logger_ga = run_genetic_algorithm(args)
        logger_pso = run_pso(args)
        
        # 对比两种算法的结果
        print("\n" + "="*80)
        print("📊 算法对比")
        print("="*80)
        
        best_ga = logger_ga.get_best_result()
        best_pso = logger_pso.get_best_result()
        
        print("\n遗传算法最优结果:")
        print(f"  适应度: {best_ga['fitness']:.4f}")
        print(f"  mAP@0.5: {best_ga['metrics'].get('mAP50', 0):.4f}")
        
        print("\nPSO最优结果:")
        print(f"  适应度: {best_pso['fitness']:.4f}")
        print(f"  mAP@0.5: {best_pso['metrics'].get('mAP50', 0):.4f}")
        
        if best_ga['fitness'] > best_pso['fitness']:
            print("\n🏆 遗传算法表现更优！")
        else:
            print("\n🏆 PSO表现更优！")
        
        print("="*80 + "\n")
    
    print("\n" + "="*80)
    print("优化完成！")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
