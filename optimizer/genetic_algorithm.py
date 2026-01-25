"""
遗传算法 (Genetic Algorithm) 实现
"""
import numpy as np
import random
from copy import deepcopy


class GeneticAlgorithm:
    """遗传算法优化器"""
    
    def __init__(self, param_space, config):
        """
        初始化遗传算法
        
        Args:
            param_space: 参数空间配置
            config: 遗传算法配置
        """
        self.param_space = param_space
        self.config = config
        
        # 种群参数
        self.pop_size = config['population']['size']
        self.generations = config['evolution']['generations']
        self.early_stopping = config['evolution']['early_stopping']
        
        # 选择参数
        self.selection_method = config['selection']['method']
        self.tournament_size = config['selection'].get('tournament_size', 3)
        self.elite_size = config['selection'].get('elite_size', 2)
        
        # 交叉参数
        self.crossover_rate = config['crossover']['rate']
        self.crossover_method = config['crossover']['method']
        
        # 变异参数
        self.mutation_rate = config['mutation']['rate']
        self.mutation_method = config['mutation']['method']
        
        if self.mutation_method == 'adaptive':
            self.sigma = config['mutation']['adaptive_params']['init_sigma']
            self.min_sigma = config['mutation']['adaptive_params']['min_sigma']
            self.decay_rate = config['mutation']['adaptive_params']['decay_rate']
        
        # 参数边界
        self._setup_bounds()
        
        print(f"✓ 遗传算法初始化完成")
        print(f"  种群大小: {self.pop_size}")
        print(f"  最大代数: {self.generations}")
        print(f"  交叉率: {self.crossover_rate}")
        print(f"  变异率: {self.mutation_rate}")
    
    def _setup_bounds(self):
        """设置参数边界"""
        self.bounds = {}
        self.param_types = {}
        
        for param_name, param_config in self.param_space.items():
            param_type = param_config['type']
            self.param_types[param_name] = param_type
            
            if param_type == 'continuous':
                self.bounds[param_name] = (param_config['min'], param_config['max'])
            elif param_type == 'integer':
                self.bounds[param_name] = (param_config['min'], param_config['max'])
            elif param_type == 'discrete':
                self.bounds[param_name] = param_config['values']
            elif param_type == 'categorical':
                self.bounds[param_name] = param_config['values']
    
    def initialize_population(self):
        """初始化种群"""
        population = []
        
        for i in range(self.pop_size):
            individual = self._random_individual()
            population.append(individual)
        
        print(f"✓ 初始化种群完成，共 {len(population)} 个个体")
        return population
    
    def _random_individual(self):
        """生成随机个体"""
        individual = {}
        
        for param_name, param_type in self.param_types.items():
            if param_type == 'continuous':
                min_val, max_val = self.bounds[param_name]
                # 检查是否使用对数尺度
                param_config = self.param_space[param_name]
                if param_config.get('log_scale', False):
                    log_min = np.log10(min_val)
                    log_max = np.log10(max_val)
                    value = 10 ** np.random.uniform(log_min, log_max)
                else:
                    value = np.random.uniform(min_val, max_val)
                individual[param_name] = value
                
            elif param_type == 'integer':
                min_val, max_val = self.bounds[param_name]
                individual[param_name] = np.random.randint(min_val, max_val + 1)
                
            elif param_type in ['discrete', 'categorical']:
                individual[param_name] = random.choice(self.bounds[param_name])
        
        return individual
    
    def selection(self, population, fitness_scores):
        """选择操作"""
        if self.selection_method == 'tournament':
            return self._tournament_selection(population, fitness_scores)
        elif self.selection_method == 'roulette':
            return self._roulette_selection(population, fitness_scores)
        elif self.selection_method == 'rank':
            return self._rank_selection(population, fitness_scores)
        else:
            return self._tournament_selection(population, fitness_scores)
    
    def _tournament_selection(self, population, fitness_scores):
        """锦标赛选择"""
        selected = []
        
        for _ in range(self.pop_size - self.elite_size):
            # 随机选择tournament_size个个体
            tournament_indices = random.sample(range(len(population)), self.tournament_size)
            # 选择适应度最高的
            best_idx = max(tournament_indices, key=lambda i: fitness_scores[i])
            selected.append(deepcopy(population[best_idx]))
        
        return selected
    
    def _roulette_selection(self, population, fitness_scores):
        """轮盘赌选择"""
        # 处理负适应度
        min_fitness = min(fitness_scores)
        if min_fitness < 0:
            adjusted_scores = [f - min_fitness + 1e-6 for f in fitness_scores]
        else:
            adjusted_scores = [f + 1e-6 for f in fitness_scores]
        
        total_fitness = sum(adjusted_scores)
        probabilities = [f / total_fitness for f in adjusted_scores]
        
        selected = []
        for _ in range(self.pop_size - self.elite_size):
            idx = np.random.choice(len(population), p=probabilities)
            selected.append(deepcopy(population[idx]))
        
        return selected
    
    def _rank_selection(self, population, fitness_scores):
        """排名选择"""
        # 按适应度排序
        ranked_indices = sorted(range(len(fitness_scores)), 
                               key=lambda i: fitness_scores[i])
        
        # 分配选择概率（线性排名）
        n = len(population)
        probabilities = [(i + 1) / (n * (n + 1) / 2) for i in range(n)]
        
        selected = []
        for _ in range(self.pop_size - self.elite_size):
            idx = np.random.choice(ranked_indices, p=probabilities)
            selected.append(deepcopy(population[idx]))
        
        return selected
    
    def crossover(self, parent1, parent2):
        """交叉操作"""
        if random.random() > self.crossover_rate:
            return parent1, parent2
        
        if self.crossover_method == 'uniform':
            return self._uniform_crossover(parent1, parent2)
        elif self.crossover_method == 'single_point':
            return self._single_point_crossover(parent1, parent2)
        elif self.crossover_method == 'two_point':
            return self._two_point_crossover(parent1, parent2)
        else:
            return self._uniform_crossover(parent1, parent2)
    
    def _uniform_crossover(self, parent1, parent2):
        """均匀交叉"""
        child1 = {}
        child2 = {}
        
        for param_name in parent1.keys():
            if random.random() < 0.5:
                child1[param_name] = parent1[param_name]
                child2[param_name] = parent2[param_name]
            else:
                child1[param_name] = parent2[param_name]
                child2[param_name] = parent1[param_name]
        
        return child1, child2
    
    def _single_point_crossover(self, parent1, parent2):
        """单点交叉"""
        params = list(parent1.keys())
        point = random.randint(1, len(params) - 1)
        
        child1 = {}
        child2 = {}
        
        for i, param in enumerate(params):
            if i < point:
                child1[param] = parent1[param]
                child2[param] = parent2[param]
            else:
                child1[param] = parent2[param]
                child2[param] = parent1[param]
        
        return child1, child2
    
    def _two_point_crossover(self, parent1, parent2):
        """两点交叉"""
        params = list(parent1.keys())
        point1 = random.randint(1, len(params) - 2)
        point2 = random.randint(point1 + 1, len(params) - 1)
        
        child1 = {}
        child2 = {}
        
        for i, param in enumerate(params):
            if point1 <= i < point2:
                child1[param] = parent2[param]
                child2[param] = parent1[param]
            else:
                child1[param] = parent1[param]
                child2[param] = parent2[param]
        
        return child1, child2
    
    def mutate(self, individual):
        """变异操作"""
        mutated = deepcopy(individual)
        
        for param_name in mutated.keys():
            if random.random() < self.mutation_rate:
                param_type = self.param_types[param_name]
                
                if param_type == 'continuous':
                    mutated[param_name] = self._mutate_continuous(
                        mutated[param_name], param_name)
                elif param_type == 'integer':
                    mutated[param_name] = self._mutate_integer(
                        mutated[param_name], param_name)
                elif param_type in ['discrete', 'categorical']:
                    mutated[param_name] = self._mutate_discrete(param_name)
        
        return mutated
    
    def _mutate_continuous(self, value, param_name):
        """连续值变异"""
        min_val, max_val = self.bounds[param_name]
        
        if self.mutation_method == 'gaussian':
            # 高斯变异
            new_value = value + np.random.normal(0, self.sigma * (max_val - min_val))
        elif self.mutation_method == 'adaptive':
            # 自适应高斯变异
            new_value = value + np.random.normal(0, self.sigma * (max_val - min_val))
        else:
            # 均匀变异
            new_value = np.random.uniform(min_val, max_val)
        
        # 边界处理
        new_value = np.clip(new_value, min_val, max_val)
        
        return new_value
    
    def _mutate_integer(self, value, param_name):
        """整数变异"""
        min_val, max_val = self.bounds[param_name]
        
        # 在附近范围内变异
        delta = np.random.randint(-2, 3)
        new_value = value + delta
        
        # 边界处理
        new_value = np.clip(new_value, min_val, max_val)
        
        return int(new_value)
    
    def _mutate_discrete(self, param_name):
        """离散值/类别值变异"""
        return random.choice(self.bounds[param_name])
    
    def update_mutation_rate(self, generation):
        """更新变异率（自适应）"""
        if self.mutation_method == 'adaptive':
            self.sigma = max(self.min_sigma, self.sigma * self.decay_rate)
    
    def create_offspring(self, parents):
        """创建子代"""
        offspring = []
        
        # 成对交叉
        for i in range(0, len(parents) - 1, 2):
            parent1 = parents[i]
            parent2 = parents[i + 1]
            
            child1, child2 = self.crossover(parent1, parent2)
            
            # 变异
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)
            
            offspring.extend([child1, child2])
        
        return offspring
    
    def elitism(self, population, fitness_scores):
        """精英保留策略"""
        # 获取最优的elite_size个个体
        elite_indices = sorted(range(len(fitness_scores)), 
                              key=lambda i: fitness_scores[i], 
                              reverse=True)[:self.elite_size]
        
        elites = [deepcopy(population[i]) for i in elite_indices]
        elite_fitness = [fitness_scores[i] for i in elite_indices]
        
        return elites, elite_fitness
