"""
Accuracy-Preserving Summation Algorithm - 遗传算法版本

核心思想：
- 使用遗传算法优化精度选择
- 每个个体是一个精度组合方案（染色体）
- 通过选择、交叉、变异操作进化种群
- 最大化得分：Score = D / A

使用方法：
    python solution_genetic.py <input_file> <output_file>
"""
import sys
import struct
import math
import random
import copy

# 常量定义
FP16_MAX = 65504.0  # IEEE 754 binary16 最大正常数
FP16_MIN = 6.103515625e-5  # IEEE 754 binary16 最小正常数

# 精度权重
WEIGHT_H = 1.0  # FP16
WEIGHT_S = 2.0  # FP32
WEIGHT_D = 4.0  # FP64

def float_to_fp16(x):
    """将双精度转换为半精度"""
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

def float_to_fp32(x):
    """将双精度转换为单精度"""
    packed = struct.pack('f', x)
    return struct.unpack('f', packed)[0]

class Node:
    """线段树节点（支持Kahan求和误差补偿）"""
    def __init__(self, real_sum=0.0, proposed_sum=0.0, node_type=2, idx=-1):
        self.real_sum = real_sum  # 精确和（FP64）
        self.proposed_sum = proposed_sum  # 使用指定精度计算的和
        self.type = node_type  # 0=FP16(h), 1=FP32(s), 2=FP64(d)
        self.cnt16 = 0  # FP16操作计数
        self.cnt32 = 0  # FP32操作计数
        self.cnt64 = 0  # FP64操作计数
        self.bad = True  # 是否无效节点
        self.idx = idx  # 节点索引
        
        # Kahan求和误差补偿器（仅用于FP16和FP32）
        self.compensator = 0.0  # 误差补偿器，累积舍入误差
    
    def __repr__(self):
        return f"Node(real={self.real_sum}, proposed={self.proposed_sum}, type={self.type}, compensator={self.compensator:.2e}, cnt16={self.cnt16}, cnt32={self.cnt32}, cnt64={self.cnt64}, bad={self.bad}, idx={self.idx})"

def kahan_add_fp16(a, b, compensator):
    """
    FP16精度的Kahan求和
    返回：(sum, new_compensator)
    """
    a_fp16 = float_to_fp16(a)
    b_fp16 = float_to_fp16(b)
    comp_fp16 = float_to_fp16(compensator)
    
    y = float_to_fp16(b_fp16 - comp_fp16)
    t = float_to_fp16(a_fp16 + y)
    t_minus_a = float_to_fp16(t - a_fp16)
    new_compensator = float_to_fp16(y - t_minus_a)
    
    return t, new_compensator

def kahan_add_fp16_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """改进的FP16 Kahan求和：正确处理两个值和它们的补偿器"""
    if not (math.isfinite(a_sum) and math.isfinite(b_sum)):
        if math.isfinite(a_sum):
            return float_to_fp16(a_sum), 0.0
        elif math.isfinite(b_sum):
            return float_to_fp16(b_sum), 0.0
        else:
            return 0.0, 0.0
    
    if not (math.isfinite(a_comp) and math.isfinite(b_comp)):
        a_comp = 0.0 if not math.isfinite(a_comp) else a_comp
        b_comp = 0.0 if not math.isfinite(b_comp) else b_comp
    
    a_main_fp16 = float_to_fp16(a_sum)
    b_main_fp16 = float_to_fp16(b_sum)
    
    if not (math.isfinite(a_main_fp16) and math.isfinite(b_main_fp16)):
        if math.isfinite(a_main_fp16):
            return a_main_fp16, 0.0
        elif math.isfinite(b_main_fp16):
            return b_main_fp16, 0.0
        else:
            return 0.0, 0.0
    
    sum_main, comp_main = kahan_add_fp16(a_main_fp16, b_main_fp16, 0.0)
    
    if not math.isfinite(sum_main):
        return sum_main if math.isfinite(sum_main) else 0.0, 0.0
    
    if not math.isfinite(comp_main):
        comp_main = 0.0
    
    total_comp_fp64 = a_comp + b_comp + comp_main
    
    if not math.isfinite(total_comp_fp64):
        total_comp_fp64 = 0.0
    
    comp_fp16 = float_to_fp16(total_comp_fp64)
    
    if not math.isfinite(comp_fp16):
        comp_fp16 = 0.0
    
    final_sum, final_comp = kahan_add_fp16(sum_main, comp_fp16, 0.0)
    
    if not math.isfinite(final_sum):
        return final_sum if math.isfinite(final_sum) else sum_main, 0.0
    
    if not math.isfinite(final_comp):
        final_comp = 0.0
    
    remaining_comp = total_comp_fp64 - comp_fp16
    if not math.isfinite(remaining_comp):
        remaining_comp = 0.0
    
    final_comp_fp64 = final_comp + remaining_comp
    if not math.isfinite(final_comp_fp64):
        final_comp_fp64 = final_comp
    
    final_comp_fp16 = float_to_fp16(final_comp_fp64)
    if not math.isfinite(final_comp_fp16):
        final_comp_fp16 = 0.0
    
    return final_sum, final_comp_fp16

def kahan_add_fp32(a, b, compensator):
    """
    FP32精度的Kahan求和
    返回：(sum, new_compensator)
    """
    a_fp32 = float_to_fp32(a)
    b_fp32 = float_to_fp32(b)
    comp_fp32 = float_to_fp32(compensator)
    
    y = float_to_fp32(b_fp32 - comp_fp32)
    t = float_to_fp32(a_fp32 + y)
    t_minus_a = float_to_fp32(t - a_fp32)
    new_compensator = float_to_fp32(y - t_minus_a)
    
    return t, new_compensator

def kahan_add_fp32_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """改进的FP32 Kahan求和：正确处理两个值和它们的补偿器"""
    if not (math.isfinite(a_sum) and math.isfinite(b_sum)):
        if math.isfinite(a_sum):
            return float_to_fp32(a_sum), 0.0
        elif math.isfinite(b_sum):
            return float_to_fp32(b_sum), 0.0
        else:
            return 0.0, 0.0
    
    if not (math.isfinite(a_comp) and math.isfinite(b_comp)):
        a_comp = 0.0 if not math.isfinite(a_comp) else a_comp
        b_comp = 0.0 if not math.isfinite(b_comp) else b_comp
    
    a_main_fp32 = float_to_fp32(a_sum)
    b_main_fp32 = float_to_fp32(b_sum)
    
    if not (math.isfinite(a_main_fp32) and math.isfinite(b_main_fp32)):
        if math.isfinite(a_main_fp32):
            return a_main_fp32, 0.0
        elif math.isfinite(b_main_fp32):
            return b_main_fp32, 0.0
        else:
            return 0.0, 0.0
    
    sum_main, comp_main = kahan_add_fp32(a_main_fp32, b_main_fp32, 0.0)
    
    if not math.isfinite(sum_main):
        return sum_main if math.isfinite(sum_main) else 0.0, 0.0
    
    if not math.isfinite(comp_main):
        comp_main = 0.0
    
    total_comp_fp64 = a_comp + b_comp + comp_main
    
    if not math.isfinite(total_comp_fp64):
        total_comp_fp64 = 0.0
    
    comp_fp32 = float_to_fp32(total_comp_fp64)
    
    if not math.isfinite(comp_fp32):
        comp_fp32 = 0.0
    
    final_sum, final_comp = kahan_add_fp32(sum_main, comp_fp32, 0.0)
    
    if not math.isfinite(final_sum):
        return final_sum if math.isfinite(final_sum) else sum_main, 0.0
    
    if not math.isfinite(final_comp):
        final_comp = 0.0
    
    remaining_comp = total_comp_fp64 - comp_fp32
    if not math.isfinite(remaining_comp):
        remaining_comp = 0.0
    
    final_comp_fp64 = final_comp + remaining_comp
    if not math.isfinite(final_comp_fp64):
        final_comp_fp64 = final_comp
    
    final_comp_fp32 = float_to_fp32(final_comp_fp64)
    if not math.isfinite(final_comp_fp32):
        final_comp_fp32 = 0.0
    
    return final_sum, final_comp_fp32

def combine(a, b, node_type):
    """合并两个子节点（使用Kahan求和减少误差）"""
    result = Node()
    
    if a.bad and b.bad:
        return result
    
    if a.bad:
        result = Node(b.real_sum, b.proposed_sum, b.type, b.idx)
        result.cnt16 = b.cnt16
        result.cnt32 = b.cnt32
        result.cnt64 = b.cnt64
        result.bad = b.bad
        result.compensator = b.compensator
        return result
    
    if b.bad:
        result = Node(a.real_sum, a.proposed_sum, a.type, a.idx)
        result.cnt16 = a.cnt16
        result.cnt32 = a.cnt32
        result.cnt64 = a.cnt64
        result.bad = a.bad
        result.compensator = a.compensator
        return result
    
    result.bad = False
    result.idx = a.idx // 2 if a.idx >= 0 else -1
    
    result.real_sum = a.real_sum + b.real_sum
    
    result.cnt16 = a.cnt16 + b.cnt16
    result.cnt32 = a.cnt32 + b.cnt32
    result.cnt64 = a.cnt64 + b.cnt64
    
    result.type = node_type
    
    num1 = a.proposed_sum
    num2 = b.proposed_sum
    
    if node_type == 0:  # FP16
        sum_fp16, new_comp = kahan_add_fp16_with_compensators(
            num1, a.compensator,
            num2, b.compensator
        )
        result.proposed_sum = sum_fp16
        result.compensator = new_comp
        result.cnt16 += 1
    elif node_type == 1:  # FP32
        sum_fp32, new_comp = kahan_add_fp32_with_compensators(
            num1, a.compensator,
            num2, b.compensator
        )
        result.proposed_sum = sum_fp32
        result.compensator = new_comp
        result.cnt32 += 1
    else:  # FP64
        result.proposed_sum = num1 + num2
        result.compensator = 0.0
        result.cnt64 += 1
    
    return result

def complete_update(solution):
    """完全更新线段树：从叶子节点向上更新所有节点"""
    n = len(solution) // 2
    
    for i in range(n - 1, 0, -1):
        left_idx = i << 1
        right_idx = (i << 1) | 1
        if left_idx < len(solution) and right_idx < len(solution):
            solution[i] = combine(solution[left_idx], solution[right_idx], solution[i].type)

def single_update(solution, idx, node_type):
    """单点更新：更新指定节点及其所有祖先节点"""
    n = len(solution) // 2
    
    left_idx = idx << 1
    right_idx = (idx << 1) | 1
    if left_idx < len(solution) and right_idx < len(solution):
        solution[idx] = combine(solution[left_idx], solution[right_idx], node_type)
    
    idx = idx >> 1
    while idx > 0:
        left_idx = idx << 1
        right_idx = (idx << 1) | 1
        if left_idx < len(solution) and right_idx < len(solution):
            solution[idx] = combine(solution[left_idx], solution[right_idx], solution[idx].type)
        idx = idx >> 1

def get_accuracy_score(solution):
    """计算精度得分A（考虑Kahan补偿器）"""
    root = solution[1]
    Se = root.real_sum
    
    if root.type == 0:  # FP16
        if not (math.isfinite(root.proposed_sum) and math.isfinite(root.compensator)):
            Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
        else:
            total_fp64 = root.proposed_sum + root.compensator
            if not math.isfinite(total_fp64):
                Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
            else:
                Sc = float_to_fp16(total_fp64)
    elif root.type == 1:  # FP32
        if not (math.isfinite(root.proposed_sum) and math.isfinite(root.compensator)):
            Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
        else:
            total_fp64 = root.proposed_sum + root.compensator
            if not math.isfinite(total_fp64):
                Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
            else:
                Sc = float_to_fp32(total_fp64)
    else:  # FP64
        Sc = root.proposed_sum
    
    if not math.isfinite(Sc) or not math.isfinite(Se):
        return 1.0
    
    eps1 = 1e-200
    eps2 = 1e-20
    expo = 0.05
    
    abs_diff = abs(Sc - Se)
    
    if not math.isfinite(abs_diff):
        return 1.0
    
    if abs(Se) >= eps1:
        if abs(Se) > 0:
            normalized_error = abs_diff / abs(Se)
        else:
            normalized_error = abs_diff / eps1
    else:
        if abs(Se) > 0:
            normalized_error = abs_diff / eps1
        else:
            normalized_error = abs(Sc) / eps1 if abs(Sc) > 0 else eps2
    
    if not math.isfinite(normalized_error):
        return 1.0
    
    normalized_error = max(normalized_error, eps2)
    
    A = normalized_error ** expo
    
    if not math.isfinite(A):
        return 1.0
    
    return max(0.1, A)

def get_weight(solution):
    """计算总权重W"""
    root = solution[1]
    W = root.cnt16 * WEIGHT_H + root.cnt32 * WEIGHT_S + root.cnt64 * WEIGHT_D
    return W

def fitness(solution, n):
    """计算适应度（得分）"""
    A = get_accuracy_score(solution)
    W = get_weight(solution)
    
    root = solution[1]
    if root.type == 0:  # 根节点使用FP16
        A = A * (1.0 + 4.0)
    elif root.type == 1:  # 根节点使用FP32
        A = A * (1.0 + 1.5)
    
    if n > 1:
        C = W / (n - 1)
    else:
        C = W
    
    D = 10.0 / math.sqrt(C + 0.5)
    score = D / A
    
    return score

def power_of_two(n):
    """找到大于等于n的最小2的幂"""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()

def helper_type(node_type):
    """将节点类型转换为字符串"""
    if node_type == 0:
        return 'h'
    elif node_type == 1:
        return 's'
    else:
        return 'd'

def get_algorithm(solution, n, idx, nn):
    """
    递归生成算法表达式
    格式：{type:left,right} 或 单个索引
    """
    # 叶子节点：返回索引
    if idx >= nn:
        if idx - nn + 1 <= n:
            return str(idx - nn + 1)
        else:
            # 超出范围的节点，返回空（不应该出现）
            return ""
    
    # 内部节点：递归处理左右子树
    left_idx = idx << 1
    right_idx = (idx << 1) | 1
    
    left = get_algorithm(solution, n, left_idx, nn)
    right = get_algorithm(solution, n, right_idx, nn)
    
    # 如果左右子树都为空，返回空
    if not left and not right:
        return ""
    
    # 如果只有一个子树，只返回该子树（不应该出现，但处理一下）
    if not left:
        return right
    if not right:
        return left
    
    # 正常情况：返回 {type:left,right}
    return "{" + helper_type(solution[idx].type) + ":" + left + "," + right + "}"

# 遗传算法参数（基于计算量动态调整，无硬阈值）
def get_ga_params(n):
    """
    根据计算量动态调整遗传算法参数（无硬阈值）
    
    核心思想：
    1. 估算每次评估的计算量：O(n) ≈ 2n次操作
    2. 估算时间预算：10秒 ≈ 10^9 ns
    3. 假设每次操作100ns（Python开销）
    4. 最大评估次数 = 时间预算 / (每次评估时间)
    5. 根据最大评估次数动态分配population_size和max_generations
    
    参数关系：
    - 总评估次数 = population_size × (1 + max_generations)
    - 总时间 = 总评估次数 × 每次评估时间
    - 目标：总时间 < 10秒
    """
    # 估算每次评估的时间（ns）
    # 每次评估需要complete_update：O(n) ≈ 2n次操作
    # 假设每次操作100ns（Python解释型语言的开销）
    operations_per_eval = 2.0 * n  # 每次评估的操作数
    time_per_operation_ns = 100.0  # 每次操作的时间（ns）
    time_per_eval_ns = operations_per_eval * time_per_operation_ns
    
    # 时间预算：10秒 = 10^9 ns，留20%余量
    time_budget_ns = 8.0 * 1e9  # 8秒预算
    
    # 计算最大评估次数
    max_evaluations = int(time_budget_ns / time_per_eval_ns)
    
    # 动态分配population_size和max_generations
    # 策略：平衡种群大小和代数
    # 使用平方根关系：population_size ≈ sqrt(max_evaluations)
    if max_evaluations > 1000:
        # 评估次数充足：使用较大的种群和代数
        population_size = int(math.sqrt(max_evaluations) * 1.5)
        max_generations = int(max_evaluations / population_size)
    elif max_evaluations > 100:
        # 评估次数中等：适度分配
        population_size = int(math.sqrt(max_evaluations) * 1.2)
        max_generations = int(max_evaluations / population_size)
    else:
        # 评估次数很少：优先保证代数
        population_size = max(3, int(math.sqrt(max_evaluations)))
        max_generations = max(3, int(max_evaluations / population_size))
    
    # 确保最小值
    population_size = max(3, min(population_size, 50))  # 限制在3-50之间
    max_generations = max(3, min(max_generations, 100))  # 限制在3-100之间
    
    # 其他参数（根据计算量自适应）
    # 计算量越大，越保守（减少探索，增加利用）
    complexity_factor = math.log10(n + 1.0) / 6.0  # 归一化到0-1
    
    return {
        'population_size': population_size,
        'max_generations': max_generations,
        'crossover_rate': 0.8,
        'mutation_rate': max(0.05, 0.2 - complexity_factor * 0.1),  # 大N时减少变异率
        'elite_rate': min(0.4, 0.1 + complexity_factor * 0.3),   # 大N时增加精英保留率
        'tournament_size': 3
    }

class Individual:
    """个体：表示一个精度选择方案"""
    def __init__(self, chromosome=None, fitness_score=0.0):
        """
        chromosome: 染色体，列表，每个元素是节点的精度类型 {0, 1, 2}
        fitness_score: 适应度得分
        """
        self.chromosome = chromosome if chromosome is not None else []
        self.fitness_score = fitness_score
        self.solution = None  # 对应的线段树解
    
    def __repr__(self):
        return f"Individual(fitness={self.fitness_score:.4f}, chromosome_len={len(self.chromosome)})"

def initialize_population(nn, n, population_size):
    """
    初始化种群
    策略：多样化的初始种群
    - 部分个体：全FP64（保守）
    - 部分个体：全FP16（激进）
    - 部分个体：全FP32（中等）
    - 部分个体：随机混合
    """
    population = []
    
    # 1. 全FP64个体（保守策略）
    for _ in range(population_size // 4):
        chromosome = [2] * (nn - 1)  # 所有节点FP64
        population.append(Individual(chromosome))
    
    # 2. 全FP16个体（激进策略，但根节点必须是FP64）
    for _ in range(population_size // 4):
        chromosome = [0] * (nn - 1)
        chromosome[0] = 2  # 根节点必须是FP64
        population.append(Individual(chromosome))
    
    # 3. 全FP32个体（中等策略）
    for _ in range(population_size // 4):
        chromosome = [1] * (nn - 1)
        chromosome[0] = 2  # 根节点必须是FP64
        population.append(Individual(chromosome))
    
    # 4. 随机混合个体
    for _ in range(population_size - len(population)):
        chromosome = []
        for i in range(nn - 1):
            if i == 0:  # 根节点
                chromosome.append(2)  # FP64
            else:
                # 根据深度调整概率：浅层更倾向于高精度
                depth = int(math.log2(i + 1)) if i > 0 else 0
                depth_factor = 1.0 / (depth + 1.0)
                
                r = random.random()
                if r < depth_factor * 0.3:  # 浅层：30%概率FP16
                    chromosome.append(0)
                elif r < depth_factor * 0.3 + 0.4:  # 40%概率FP32
                    chromosome.append(1)
                else:  # 30%概率FP64
                    chromosome.append(2)
        population.append(Individual(chromosome))
    
    return population

def chromosome_to_solution(chromosome, values, nn, n):
    """
    将染色体转换为线段树解
    """
    solution = [Node() for _ in range(nn << 1)]
    
    # 初始化叶子节点
    for i in range(n):
        solution[i + nn] = Node(values[i], values[i], 2, i + 1)
        solution[i + nn].bad = False
        solution[i + nn].cnt64 = 0
    
    # 设置内部节点的精度
    for i in range(1, nn):
        if i - 1 < len(chromosome):
            solution[i].type = chromosome[i - 1]
        else:
            solution[i].type = 2  # 默认FP64
    
    # 完全更新线段树
    complete_update(solution)
    
    return solution

def evaluate_individual(individual, values, nn, n):
    """
    评估个体的适应度
    """
    # 将染色体转换为解
    solution = chromosome_to_solution(individual.chromosome, values, nn, n)
    individual.solution = solution
    
    # 计算适应度
    individual.fitness_score = fitness(solution, n)
    
    return individual.fitness_score

def tournament_selection(population, tournament_size):
    """
    锦标赛选择
    从种群中随机选择tournament_size个个体，返回适应度最高的
    """
    tournament = random.sample(population, min(tournament_size, len(population)))
    return max(tournament, key=lambda x: x.fitness_score)

def crossover(parent1, parent2, crossover_rate):
    """
    交叉操作：单点交叉
    在随机位置切分，交换后半部分
    """
    if random.random() > crossover_rate:
        # 不交叉，直接返回父代
        return copy.deepcopy(parent1), copy.deepcopy(parent2)
    
    # 单点交叉
    point = random.randint(1, len(parent1.chromosome) - 1)
    
    child1 = Individual()
    child2 = Individual()
    
    child1.chromosome = parent1.chromosome[:point] + parent2.chromosome[point:]
    child2.chromosome = parent2.chromosome[:point] + parent1.chromosome[point:]
    
    # 确保根节点是FP64
    if len(child1.chromosome) > 0:
        child1.chromosome[0] = 2
    if len(child2.chromosome) > 0:
        child2.chromosome[0] = 2
    
    return child1, child2

def mutate(individual, nn, mutation_rate):
    """
    变异操作：随机改变某些节点的精度
    策略：根据深度调整变异概率（浅层节点变异概率更低）
    """
    for i in range(len(individual.chromosome)):
        if i == 0:  # 根节点不变异
            continue
        
        if random.random() < mutation_rate:
            # 根据深度调整变异范围
            depth = int(math.log2(i + 1)) if i > 0 else 0
            depth_factor = 1.0 / (depth + 1.0)
            
            # 浅层节点：更倾向于高精度
            r = random.random()
            if depth_factor > 0.5:  # 浅层
                if r < 0.7:
                    individual.chromosome[i] = 2  # FP64
                elif r < 0.9:
                    individual.chromosome[i] = 1  # FP32
                else:
                    individual.chromosome[i] = 0  # FP16
            else:  # 深层
                if r < 0.3:
                    individual.chromosome[i] = 2  # FP64
                elif r < 0.6:
                    individual.chromosome[i] = 1  # FP32
                else:
                    individual.chromosome[i] = 0  # FP16

def genetic_algorithm(values, n, nn):
    """
    遗传算法主循环（优化版：自适应参数+早停）
    """
    # 获取自适应参数
    params = get_ga_params(n)
    population_size = params['population_size']
    max_generations = params['max_generations']
    crossover_rate = params['crossover_rate']
    mutation_rate = params['mutation_rate']
    elite_rate = params['elite_rate']
    tournament_size = params['tournament_size']
    
    # 初始化种群
    population = initialize_population(nn, n, population_size)
    
    # 评估初始种群
    for individual in population:
        evaluate_individual(individual, values, nn, n)
    
    # 记录最佳个体
    best_individual = max(population, key=lambda x: x.fitness_score)
    best_fitness = best_individual.fitness_score
    best_generation = 0
    
    # 早停机制（基于剩余时间预算动态调整）
    no_improvement_count = 0
    
    # 计算早停阈值：基于剩余代数
    # 如果剩余代数很少，更早停止；如果剩余代数多，可以等待更久
    remaining_generations = max_generations
    # 早停阈值 = 剩余代数的20%，但至少3代，最多10代
    NO_IMPROVEMENT_THRESHOLD = max(3, min(10, int(remaining_generations * 0.2)))
    
    # 进化循环
    for generation in range(max_generations):
        # 排序种群（按适应度降序）
        population.sort(key=lambda x: x.fitness_score, reverse=True)
        
        # 更新最佳个体
        if population[0].fitness_score > best_fitness:
            best_fitness = population[0].fitness_score
            best_individual = copy.deepcopy(population[0])
            best_generation = generation
            no_improvement_count = 0
        else:
            no_improvement_count += 1
        
        # 早停检查
        if no_improvement_count >= NO_IMPROVEMENT_THRESHOLD:
            # 移除print输出，避免干扰系统测试
            break
        
        # 精英保留
        elite_count = int(population_size * elite_rate)
        new_population = population[:elite_count].copy()
        
        # 生成新个体
        while len(new_population) < population_size:
            # 选择父代
            parent1 = tournament_selection(population, tournament_size)
            parent2 = tournament_selection(population, tournament_size)
            
            # 交叉
            child1, child2 = crossover(parent1, parent2, crossover_rate)
            
            # 变异
            mutate(child1, nn, mutation_rate)
            mutate(child2, nn, mutation_rate)
            
            # 评估子代
            evaluate_individual(child1, values, nn, n)
            evaluate_individual(child2, values, nn, n)
            
            # 添加到新种群
            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)
        
        # 更新种群
        population = new_population[:population_size]
        
        # 自适应调整参数
        # 如果种群多样性低（适应度方差小），增加变异率
        fitnesses = [ind.fitness_score for ind in population]
        fitness_variance = sum((f - sum(fitnesses)/len(fitnesses))**2 for f in fitnesses) / len(fitnesses)
        
        if fitness_variance < 1.0:  # 多样性低
            adaptive_mutation_rate = min(0.3, mutation_rate * 1.5)
        else:
            adaptive_mutation_rate = mutation_rate
        
        # 移除进度输出，避免干扰系统测试
        # 如果需要调试，可以输出到stderr: print(..., file=sys.stderr)
    
    return best_individual.solution

def solve():
    """主函数"""
    # 初始化变量，确保异常处理中可以访问
    input_path = None
    output_path = None
    content = None
    n = 0
    
    try:
        if len(sys.argv) < 3:
            return
        
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        
        with open(input_path, 'r') as f:
            content = f.read().split()
        
        if not content:
            # 如果content为空，至少输出一个默认值，避免输出文件为空
            with open(output_path, 'w', encoding='utf-8', newline='') as f:
                f.write("0\n")
            return
        
        n = int(content[0])
        
        if n == 0:
            with open(output_path, 'w', encoding='utf-8', newline='') as f:
                f.write("0\n")
            return
        
        if n == 1:
            with open(output_path, 'w', encoding='utf-8', newline='') as f:
                f.write("1\n")
            return
        
        # 读取数据
        values = [float(content[i + 1]) for i in range(n)]
        
        # 计算线段树大小
        nn = power_of_two(n)
        
        # 对于超大N，直接使用FP64（避免超时和内存问题）
        # 基于计算量动态判断：如果估算时间超过10秒，直接使用FP64
        params = get_ga_params(n)
        estimated_time_per_eval = (2.0 * n * 100.0) / 1e9  # 秒
        estimated_total_time = params['population_size'] * (1 + params['max_generations']) * estimated_time_per_eval
        
        if estimated_total_time > 10.0 or n > 50000:
            # 超大N或估算超时：直接使用FP64
            indices = ','.join(str(i) for i in range(1, n + 1))
            result = f"{{d:{indices}}}"
            with open(output_path, 'w', encoding='utf-8', newline='') as f:
                f.write(result + '\n')
            return
        
        # 运行遗传算法
        best_solution = genetic_algorithm(values, n, nn)
        
        # 生成算法表达式
        result = get_algorithm(best_solution, n, 1, nn)
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
            
    except Exception as e:
        # 发生任何错误时，使用FP64作为fallback
        # 确保output_path和n在作用域内
        if output_path is None:
            if len(sys.argv) >= 3:
                output_path = sys.argv[2]
            else:
                return
        
        # 尝试从content获取n
        if n == 0 and content is not None and len(content) > 0:
            try:
                n = int(content[0])
            except:
                pass
        
        # 如果n仍然为0，尝试重新读取输入文件
        if n == 0 and input_path is not None:
            try:
                with open(input_path, 'r') as f:
                    content = f.read().split()
                if content:
                    n = int(content[0])
            except:
                pass
        
        # 生成FP64 fallback输出
        if n > 0:
            try:
                indices = ','.join(str(i) for i in range(1, n + 1))
                result = f"{{d:{indices}}}"
                with open(output_path, 'w', encoding='utf-8', newline='') as f:
                    f.write(result + '\n')
            except:
                pass

if __name__ == "__main__":
    solve()

