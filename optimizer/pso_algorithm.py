"""
粒子群优化算法 (Particle Swarm Optimization) 实现
"""
import numpy as np
import random
from copy import deepcopy


class ParticleSwarmOptimization:
    """粒子群优化算法"""
    
    def __init__(self, param_space, config):
        """
        初始化PSO
        
        Args:
            param_space: 参数空间配置
            config: PSO配置
        """
        self.param_space = param_space
        self.config = config
        
        # 粒子群参数
        self.swarm_size = config['swarm']['size']
        self.max_iterations = config['iteration']['max_iterations']
        self.early_stopping = config['iteration']['early_stopping']
        
        # PSO核心参数
        self.w = config['pso_params']['w']  # 惯性权重
        self.c1 = config['pso_params']['c1']  # 个体学习因子
        self.c2 = config['pso_params']['c2']  # 全局学习因子
        
        # 自适应权重
        self.adaptive_w = config['pso_params'].get('adaptive_w', False)
        if self.adaptive_w:
            self.w_min = config['pso_params']['w_min']
            self.w_max = config['pso_params']['w_max']
        
        # 速度限制
        self.max_velocity_ratio = config['velocity']['max_velocity_ratio']
        
        # 设置参数边界和速度限制
        self._setup_bounds()
        
        # 初始化粒子群状态
        self.particles = []  # 粒子位置
        self.velocities = []  # 粒子速度
        self.personal_best = []  # 个体最优位置
        self.personal_best_fitness = []  # 个体最优适应度
        self.global_best = None  # 全局最优位置
        self.global_best_fitness = -np.inf  # 全局最优适应度
        
        print(f"✓ PSO算法初始化完成")
        print(f"  粒子数量: {self.swarm_size}")
        print(f"  最大迭代次数: {self.max_iterations}")
        print(f"  惯性权重: {self.w}")
        print(f"  学习因子: c1={self.c1}, c2={self.c2}")
    
    def _setup_bounds(self):
        """设置参数边界和速度限制"""
        self.bounds = {}
        self.param_types = {}
        self.velocity_limits = {}
        
        for param_name, param_config in self.param_space.items():
            param_type = param_config['type']
            self.param_types[param_name] = param_type
            
            if param_type == 'continuous':
                min_val = param_config['min']
                max_val = param_config['max']
                self.bounds[param_name] = (min_val, max_val)
                
                # 设置速度限制
                range_val = max_val - min_val
                self.velocity_limits[param_name] = self.max_velocity_ratio * range_val
                
            elif param_type == 'integer':
                self.bounds[param_name] = (param_config['min'], param_config['max'])
                range_val = param_config['max'] - param_config['min']
                self.velocity_limits[param_name] = self.max_velocity_ratio * range_val
                
            elif param_type == 'discrete':
                self.bounds[param_name] = param_config['values']
                
            elif param_type == 'categorical':
                self.bounds[param_name] = param_config['values']
    
    def initialize_swarm(self):
        """初始化粒子群"""
        self.particles = []
        self.velocities = []
        self.personal_best = []
        self.personal_best_fitness = []
        
        for i in range(self.swarm_size):
            # 初始化位置
            particle = self._random_particle()
            self.particles.append(particle)
            
            # 初始化速度
            velocity = self._initialize_velocity()
            self.velocities.append(velocity)
            
            # 初始化个体最优
            self.personal_best.append(deepcopy(particle))
            self.personal_best_fitness.append(-np.inf)
        
        print(f"✓ 初始化粒子群完成，共 {len(self.particles)} 个粒子")
        return self.particles
    
    def _random_particle(self):
        """生成随机粒子"""
        particle = {}
        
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
                particle[param_name] = value
                
            elif param_type == 'integer':
                min_val, max_val = self.bounds[param_name]
                particle[param_name] = np.random.randint(min_val, max_val + 1)
                
            elif param_type in ['discrete', 'categorical']:
                particle[param_name] = random.choice(self.bounds[param_name])
        
        return particle
    
    def _initialize_velocity(self):
        """初始化速度"""
        velocity = {}
        
        for param_name, param_type in self.param_types.items():
            if param_type in ['continuous', 'integer']:
                # 速度初始化为0或小随机值
                velocity[param_name] = np.random.uniform(
                    -self.velocity_limits[param_name] * 0.1,
                    self.velocity_limits[param_name] * 0.1
                )
            else:
                velocity[param_name] = 0  # 离散/类别参数不使用速度
        
        return velocity
    
    def update_particles(self, fitness_scores, iteration):
        """更新粒子位置和速度"""
        # 更新个体最优和全局最优
        for i, fitness in enumerate(fitness_scores):
            # 更新个体最优
            if fitness > self.personal_best_fitness[i]:
                self.personal_best_fitness[i] = fitness
                self.personal_best[i] = deepcopy(self.particles[i])
            
            # 更新全局最优
            if fitness > self.global_best_fitness:
                self.global_best_fitness = fitness
                self.global_best = deepcopy(self.particles[i])
        
        # 更新惯性权重（如果使用自适应）
        if self.adaptive_w:
            self.w = self.w_max - (self.w_max - self.w_min) * iteration / self.max_iterations
        
        # 更新每个粒子的速度和位置
        for i in range(len(self.particles)):
            self._update_particle(i)
    
    def _update_particle(self, particle_idx):
        """更新单个粒子"""
        particle = self.particles[particle_idx]
        velocity = self.velocities[particle_idx]
        pbest = self.personal_best[particle_idx]
        gbest = self.global_best
        
        new_particle = {}
        new_velocity = {}
        
        for param_name in particle.keys():
            param_type = self.param_types[param_name]
            
            if param_type in ['continuous', 'integer']:
                # PSO速度更新公式
                r1 = random.random()
                r2 = random.random()
                
                # v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
                cognitive = self.c1 * r1 * (pbest[param_name] - particle[param_name])
                social = self.c2 * r2 * (gbest[param_name] - particle[param_name])
                
                new_v = self.w * velocity[param_name] + cognitive + social
                
                # 速度限制
                v_max = self.velocity_limits[param_name]
                new_v = np.clip(new_v, -v_max, v_max)
                
                # 位置更新
                new_x = particle[param_name] + new_v
                
                # 边界处理
                if param_type == 'continuous':
                    min_val, max_val = self.bounds[param_name]
                    new_x = np.clip(new_x, min_val, max_val)
                elif param_type == 'integer':
                    min_val, max_val = self.bounds[param_name]
                    new_x = int(np.clip(np.round(new_x), min_val, max_val))
                
                new_particle[param_name] = new_x
                new_velocity[param_name] = new_v
                
            else:
                # 离散/类别参数：使用概率转移
                # 如果全局最优不同，有一定概率切换
                if random.random() < 0.3 and gbest[param_name] != particle[param_name]:
                    new_particle[param_name] = gbest[param_name]
                elif random.random() < 0.1:
                    # 小概率随机探索
                    new_particle[param_name] = random.choice(self.bounds[param_name])
                else:
                    new_particle[param_name] = particle[param_name]
                
                new_velocity[param_name] = 0
        
        self.particles[particle_idx] = new_particle
        self.velocities[particle_idx] = new_velocity
    
    def get_swarm_state(self):
        """获取粒子群状态"""
        return {
            'particles': deepcopy(self.particles),
            'global_best': deepcopy(self.global_best),
            'global_best_fitness': self.global_best_fitness,
            'personal_best': deepcopy(self.personal_best),
            'personal_best_fitness': self.personal_best_fitness.copy()
        }
    
    def get_best_particle(self):
        """获取最优粒子"""
        return deepcopy(self.global_best), self.global_best_fitness
