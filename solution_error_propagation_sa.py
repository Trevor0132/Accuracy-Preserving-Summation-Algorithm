"""
基于误差传播聚类 + 模拟退火优化的解决方案

核心思路：
1. 误差传播聚类：计算每个数值的误差影响，按误差影响排序并分簇
2. 模拟退火优化：在聚类基础上，使用SA优化精度分配
3. 多方案融合：生成多个聚类方案，每个用SA优化，选择最优

策略：
- 通过误差传播聚类，优先合并误差影响相近的数值，降低A（误差）
- 通过SA优化，全局优化精度分配，平衡A和W
- 通过多方案融合，增加解的多样性，避免陷入局部最优
"""

import sys
import struct
import math
import random
import heapq

FP16_MAX = 65504.0
WEIGHT_H = 1.0
WEIGHT_S = 2.0
WEIGHT_D = 4.0

def float_to_fp16(x):
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

def float_to_fp32(x):
    packed = struct.pack('f', x)
    return struct.unpack('f', packed)[0]

class Node:
    def __init__(self, real_sum=0.0, proposed_sum=0.0, node_type=2, idx=-1):
        self.real_sum = real_sum
        self.proposed_sum = proposed_sum
        self.type = node_type  # 0=FP16, 1=FP32, 2=FP64
        self.cnt16 = 0
        self.cnt32 = 0
        self.cnt64 = 0
        self.bad = True
        self.idx = idx
        self.compensator = 0.0

def kahan_add_fp16(a, b, compensator):
    """FP16精度的Kahan求和"""
    a_fp16 = float_to_fp16(a)
    b_fp16 = float_to_fp16(b)
    comp_fp16 = float_to_fp16(compensator)
    y = float_to_fp16(b_fp16 - comp_fp16)
    t = float_to_fp16(a_fp16 + y)
    t_minus_a = float_to_fp16(t - a_fp16)
    new_compensator = float_to_fp16(y - t_minus_a)
    return t, new_compensator

def kahan_add_fp32(a, b, compensator):
    """FP32精度的Kahan求和"""
    a_fp32 = float_to_fp32(a)
    b_fp32 = float_to_fp32(b)
    comp_fp32 = float_to_fp32(compensator)
    y = float_to_fp32(b_fp32 - comp_fp32)
    t = float_to_fp32(a_fp32 + y)
    t_minus_a = float_to_fp32(t - a_fp32)
    new_compensator = float_to_fp32(y - t_minus_a)
    return t, new_compensator

def kahan_add_fp16_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """改进的FP16 Kahan求和：正确处理两个值和它们的补偿器"""
    total_exact = a_sum + a_comp + b_sum + b_comp
    final_sum = float_to_fp16(total_exact)
    diff = total_exact - final_sum
    final_comp = float_to_fp16(diff)
    return final_sum, final_comp

def kahan_add_fp32_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """改进的FP32 Kahan求和：正确处理两个值和它们的补偿器"""
    total_exact = a_sum + a_comp + b_sum + b_comp
    final_sum = float_to_fp32(total_exact)
    final_comp = float_to_fp32(total_exact - final_sum)
    return final_sum, final_comp

def combine(a, b, node_type):
    result = Node()
    if a.bad and b.bad:
        return result
    if a.bad:
        res = Node(b.real_sum, b.proposed_sum, b.type, b.idx)
        res.cnt16, res.cnt32, res.cnt64 = b.cnt16, b.cnt32, b.cnt64
        res.compensator, res.bad = b.compensator, b.bad
        return res
    if b.bad:
        res = Node(a.real_sum, a.proposed_sum, a.type, a.idx)
        res.cnt16, res.cnt32, res.cnt64 = a.cnt16, a.cnt32, a.cnt64
        res.compensator, res.bad = a.compensator, a.bad
        return res

    result.bad = False
    result.idx = a.idx // 2 if a.idx >= 0 else -1
    result.real_sum = a.real_sum + b.real_sum
    result.cnt16 = a.cnt16 + b.cnt16
    result.cnt32 = a.cnt32 + b.cnt32
    result.cnt64 = a.cnt64 + b.cnt64
    result.type = node_type
    
    if node_type == 0:
        s, c = kahan_add_fp16_with_compensators(a.proposed_sum, a.compensator, b.proposed_sum, b.compensator)
        result.proposed_sum = s
        result.compensator = c
        result.cnt16 += 1
    elif node_type == 1:
        s, c = kahan_add_fp32_with_compensators(a.proposed_sum, a.compensator, b.proposed_sum, b.compensator)
        result.proposed_sum = s
        result.compensator = c
        result.cnt32 += 1
    else:
        result.proposed_sum = a.proposed_sum + b.proposed_sum
        result.compensator = 0.0
        result.cnt64 += 1
    return result

def complete_update(solution):
    """完全更新线段树"""
    nn = len(solution) // 2
    for i in range(nn - 1, 0, -1):
        left_idx = i << 1
        right_idx = (i << 1) | 1
        if left_idx < len(solution) and right_idx < len(solution):
            solution[i] = combine(solution[left_idx], solution[right_idx], solution[i].type)

def single_update(solution, idx, node_type):
    """更新单个节点及其祖先"""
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

def get_accuracy_score(solution, root_idx=1):
    """计算精度得分A"""
    root = solution[root_idx]
    Se = root.real_sum
    
    total_val = root.proposed_sum + root.compensator
    
    if root.type == 0:
        Sc = float_to_fp16(total_val)
    elif root.type == 1:
        Sc = float_to_fp32(total_val)
    else:
        Sc = total_val
    
    abs_diff = abs(Sc - Se)
    if not math.isfinite(abs_diff):
        return 1.0
    
    eps_base = 1e-200
    if abs(Se) >= eps_base:
        norm_err = abs_diff / abs(Se)
    else:
        norm_err = abs_diff / eps_base
    
    A = max(norm_err, 1e-20) ** 0.05
    return max(0.1, A)

def get_weight(solution, root_idx=1):
    """计算总权重W"""
    root = solution[root_idx]
    return root.cnt16 * WEIGHT_H + root.cnt32 * WEIGHT_S + root.cnt64 * WEIGHT_D

def fitness(solution, n, root_idx=1):
    """计算适应度（得分）Score = D / A"""
    A = get_accuracy_score(solution, root_idx)
    W = get_weight(solution, root_idx)
    C = W / (n - 1)
    D = 10.0 / math.sqrt(C + 0.5)
    return D / A

def calculate_error_impact(value, index, values, n):
    """
    计算数值的误差传播影响
    
    误差影响 = f(数值大小, 位置, 数值密度等)
    
    策略：
    1. 数值大小：大数值对误差的影响更大
    2. 位置：靠近根节点的数值影响更大（但这里我们不知道树结构，用索引近似）
    3. 数值密度：相近数值密度高的区域，误差影响可能更大
    """
    # 1. 基础影响：数值的绝对值（大数值影响更大）
    base_impact = abs(value)
    
    # 2. 位置影响：索引归一化（假设前面的数值影响更大，但这只是启发式）
    # 实际上，在segment tree中，所有叶子节点深度相同，位置影响不大
    # 这里我们使用一个小的位置权重
    position_weight = 1.0 + (index / n) * 0.1  # 轻微的位置影响
    
    # 3. 密度影响：计算局部密度（相近数值的数量）
    # 使用一个简单的启发式：计算在某个范围内的数值数量
    density_radius = abs(value) * 0.01 if abs(value) > 1e-10 else 1e-10
    local_density = 0
    for v in values:
        if abs(v - value) < density_radius:
            local_density += 1
    density_weight = 1.0 + math.log(local_density + 1) * 0.1
    
    # 4. 稳定性影响：数值是否容易溢出（FP16范围）
    stability_weight = 1.0
    if abs(value) > FP16_MAX:
        stability_weight = 2.0  # 大数值需要更高精度
    
    # 5. 综合误差影响
    error_impact = base_impact * position_weight * density_weight * stability_weight
    
    return error_impact

def cluster_values_error_propagation(values, n_clusters=None):
    """
    基于误差传播的聚类
    
    策略：
    1. 计算每个数值的误差影响
    2. 按误差影响排序
    3. 将误差影响相近的数值分到同一簇
    """
    n = len(values)
    
    # 1. 计算每个数值的误差影响
    error_impacts = []
    for i, v in enumerate(values):
        impact = calculate_error_impact(v, i, values, n)
        error_impacts.append((impact, v, i + 1))
    
    # 2. 按误差影响排序（误差影响大的优先）
    error_impacts.sort(key=lambda x: x[0], reverse=True)
    
    # 3. 确定簇数
    if n_clusters is None:
        # 簇大小尽量接近16，以减少P
        n_clusters = max(1, (n + 15) // 16)
    
    # 4. 分簇（误差影响相近的数值分到同一簇）
    cluster_size = (n + n_clusters - 1) // n_clusters
    clusters = []
    new_index_map = {}
    
    new_idx = 1
    for i in range(0, n, cluster_size):
        cluster = [(v, orig_idx) for _, v, orig_idx in error_impacts[i:i + cluster_size]]
        clusters.append(cluster)
        
        # 为簇内的值分配新索引（连续）
        for _, orig_idx in cluster:
            new_index_map[orig_idx] = new_idx
            new_idx += 1
    
    return clusters, new_index_map

def build_cluster_tree(clusters, values, original_to_new):
    """构建基于簇的树结构"""
    n = len(values)
    nn = 1
    while nn < n:
        nn <<= 1
    
    solution = [Node() for _ in range(nn << 1)]
    
    # 初始化叶子节点（使用新索引）
    for orig_idx in range(1, n + 1):
        new_idx = original_to_new[orig_idx]
        leaf_idx = new_idx - 1 + nn
        solution[leaf_idx] = Node(values[orig_idx - 1], values[orig_idx - 1], 2, new_idx)
        solution[leaf_idx].bad = False
        solution[leaf_idx].cnt64 = 0
    
    # 初始化内部节点
    for i in range(1, nn):
        solution[i].type = 2
    
    # 完全更新
    complete_update(solution)
    
    return solution, nn

def cache_subtree_sizes(solution):
    """缓存每个节点的子树大小，O(N)时间"""
    nn = len(solution) // 2
    subtree_sizes = [0] * len(solution)
    
    # 叶子节点大小为1
    for i in range(nn, len(solution)):
        subtree_sizes[i] = 1 if not solution[i].bad else 0
    
    # 自底向上计算
    for i in range(nn - 1, 0, -1):
        left_idx = i << 1
        right_idx = (i << 1) | 1
        subtree_sizes[i] = 0
        if left_idx < len(solution):
            subtree_sizes[i] += subtree_sizes[left_idx]
        if right_idx < len(solution):
            subtree_sizes[i] += subtree_sizes[right_idx]
    
    return subtree_sizes

def estimate_error_contribution(solution, idx, subtree_sizes=None):
    """估计节点的误差贡献"""
    if subtree_sizes is None:
        subtree_sizes = cache_subtree_sizes(solution)
    
    node = solution[idx]
    if node.bad:
        return 0.0
    
    # 计算深度（近似）
    nn = len(solution) // 2
    depth = 0
    temp_idx = idx
    while temp_idx < nn:
        temp_idx <<= 1
        depth += 1
    
    # 子树大小
    subtree_size = subtree_sizes[idx]
    
    # 数值大小（归一化）
    value_magnitude = abs(node.real_sum)
    if value_magnitude < 1e-200:
        value_magnitude = 1e-200
    
    # 误差贡献 = f(深度, 子树大小, 数值大小)
    # 根节点贡献最大，深度越浅贡献越大
    depth_factor = 1.0 / (depth + 1.0)
    size_factor = math.log(subtree_size + 1.0) / math.log(2.0)
    magnitude_factor = math.log(value_magnitude + 1.0) / math.log(10.0)
    
    error_contribution = depth_factor * size_factor * magnitude_factor
    
    return error_contribution

def generate_solution_sa(solution, n, temperature=None, subtree_sizes=None):
    """生成SA的新解：随机修改某些节点的精度"""
    if subtree_sizes is None:
        subtree_sizes = cache_subtree_sizes(solution)
    
    nn = len(solution) // 2
    changes = []
    
    # 计算所有节点的误差贡献
    error_contributions = []
    for i in range(1, nn):
        if not solution[i].bad:
            contrib = estimate_error_contribution(solution, i, subtree_sizes)
            error_contributions.append((contrib, i))
    
    # 根据温度自适应选择节点数量
    if temperature is None:
        temperature = 1000.0
    
    # 高温：修改更多节点，低温：修改更少节点
    num_changes = max(1, int(len(error_contributions) * (0.1 + temperature / 10000.0 * 0.2)))
    num_changes = min(num_changes, len(error_contributions))
    
    # 优先选择误差贡献大的节点
    if num_changes < len(error_contributions):
        # 使用堆选择top-k
        top_nodes = heapq.nlargest(num_changes, error_contributions, key=lambda x: x[0])
        selected_nodes = [idx for _, idx in top_nodes]
    else:
        selected_nodes = [idx for _, idx in error_contributions]
    
    # 随机修改选中的节点
    for idx in selected_nodes:
        old_type = solution[idx].type
        
        # 根据温度决定修改策略
        if temperature > 5000.0:
            # 高温：随机选择精度
            new_type = random.choice([0, 1, 2])
        elif temperature > 1000.0:
            # 中温：倾向于降级（降低W）
            if old_type == 2:
                new_type = random.choice([1, 2])
            elif old_type == 1:
                new_type = random.choice([0, 1])
            else:
                new_type = 0
        else:
            # 低温：保守修改
            if old_type == 2:
                new_type = random.choice([1, 2])
            else:
                new_type = old_type
        
        if new_type != old_type:
            changes.append((idx, old_type))
            single_update(solution, idx, new_type)
    
    return changes

def simulated_annealing(solution, n, iterations=100, initial_temp=10000.0, alpha=0.5):
    """
    模拟退火优化精度分配
    
    参数：
    - solution: 线段树
    - n: 数据个数
    - iterations: 迭代次数
    - initial_temp: 初始温度
    - alpha: 温度衰减系数
    """
    # 缓存子树大小
    subtree_sizes = cache_subtree_sizes(solution)
    
    # 根据N自适应调整参数
    log_n = math.log(n + 1.0)
    if n > 500:
        adaptive_iterations = int(iterations * (0.5 + log_n / 20.0))
    elif n > 200:
        adaptive_iterations = int(iterations * (0.7 + log_n / 15.0))
    else:
        adaptive_iterations = int(iterations * (1.0 + log_n / 10.0))
    adaptive_initial_temp = initial_temp * (1.0 + log_n / 20.0)
    
    # 深拷贝当前解
    best_solution = [Node() for _ in solution]
    for i in range(len(solution)):
        best_solution[i] = Node(
            solution[i].real_sum,
            solution[i].proposed_sum,
            solution[i].type,
            solution[i].idx
        )
        best_solution[i].cnt16 = solution[i].cnt16
        best_solution[i].cnt32 = solution[i].cnt32
        best_solution[i].cnt64 = solution[i].cnt64
        best_solution[i].bad = solution[i].bad
        best_solution[i].compensator = solution[i].compensator
    
    best_fitness = fitness(solution, n)
    current_fitness = best_fitness
    temperature = adaptive_initial_temp
    current_a = get_accuracy_score(solution)
    
    for i in range(adaptive_iterations):
        # 生成新解
        changes = generate_solution_sa(solution, n, temperature, subtree_sizes)
        
        # 计算新解的适应度
        new_fitness = fitness(solution, n)
        new_a = get_accuracy_score(solution)
        
        delta = new_fitness - current_fitness
        
        # 更新最优解
        if new_fitness > best_fitness:
            best_fitness = new_fitness
            current_a = new_a
            # 深拷贝当前解
            for j in range(len(solution)):
                best_solution[j] = Node(
                    solution[j].real_sum,
                    solution[j].proposed_sum,
                    solution[j].type,
                    solution[j].idx
                )
                best_solution[j].cnt16 = solution[j].cnt16
                best_solution[j].cnt32 = solution[j].cnt32
                best_solution[j].cnt64 = solution[j].cnt64
                best_solution[j].bad = solution[j].bad
                best_solution[j].compensator = solution[j].compensator
        
        # 接受或拒绝新解
        a_improvement = current_a - new_a
        
        if temperature > 1.0:
            if a_improvement > 0:
                exp_arg = (delta + a_improvement * 100.0) / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
            else:
                exp_arg = delta / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
        else:
            accept_prob = 0.0
        
        if delta > 0 or accept_prob > random.random():
            current_fitness = new_fitness
            current_a = new_a
        else:
            # 回退更改
            changes.reverse()
            for idx, old_type in changes:
                single_update(solution, idx, old_type)
        
        # 降低温度
        temperature *= alpha
    
    return best_solution

def generate_algorithm(solution, original_to_new, n, nn):
    """生成算法表达式"""
    new_to_original = {v: k for k, v in original_to_new.items()}
    
    def get_algo(idx):
        if idx >= nn:
            new_idx = idx - nn + 1
            if new_idx <= n:
                original_idx = new_to_original.get(new_idx, new_idx)
                return str(original_idx)
            return ""
        
        left = get_algo(idx << 1)
        right = get_algo((idx << 1) | 1)
        
        if not left and not right:
            return ""
        if not left:
            return right
        if not right:
            return left
        
        def helper_type(t):
            return "h" if t == 0 else "s" if t == 1 else "d"
        
        return "{" + helper_type(solution[idx].type) + ":" + left + "," + right + "}"
    
    return get_algo(1)

def solve():
    if len(sys.argv) < 3:
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    with open(input_path, 'r') as f:
        content = f.read().split()
    
    if not content:
        return
    
    n = int(content[0])
    
    if n <= 1:
        with open(output_path, 'w') as f:
            f.write("0\n" if n == 0 else "1\n")
        return
    
    values = [float(content[i + 1]) for i in range(n)]
    
    # 【核心创新】误差传播聚类 + SA优化
    # 生成多个聚类方案，每个用SA优化，选择最优
    
    best_solution = None
    best_fitness = -float('inf')
    best_original_to_new = None
    best_nn = 0
    
    # 方案1：误差传播聚类
    clusters1, original_to_new1 = cluster_values_error_propagation(values)
    solution1, nn1 = build_cluster_tree(clusters1, values, original_to_new1)
    
    # SA优化
    if n > 1000:
        best_solution1 = simulated_annealing(solution1, n, iterations=15, initial_temp=5000.0, alpha=0.6)
    elif n > 500:
        best_solution1 = simulated_annealing(solution1, n, iterations=25, initial_temp=7000.0, alpha=0.55)
    elif n > 200:
        best_solution1 = simulated_annealing(solution1, n, iterations=40, initial_temp=8000.0, alpha=0.5)
    else:
        best_solution1 = simulated_annealing(solution1, n, iterations=60, initial_temp=10000.0, alpha=0.5)
    
    fitness1 = fitness(best_solution1, n)
    if fitness1 > best_fitness:
        best_solution = best_solution1
        best_fitness = fitness1
        best_original_to_new = original_to_new1
        best_nn = nn1
    
    # 方案2：当前方法（排序等分）作为对比
    # 使用简单的排序等分聚类
    indexed_values = [(values[i], i + 1) for i in range(n)]
    indexed_values.sort(key=lambda x: (abs(x[0]), x[0]))
    n_clusters = max(1, (n + 15) // 16)
    cluster_size = (n + n_clusters - 1) // n_clusters
    original_to_new2 = {}
    new_idx = 1
    for i in range(0, n, cluster_size):
        for _, orig_idx in indexed_values[i:i + cluster_size]:
            original_to_new2[orig_idx] = new_idx
            new_idx += 1
    
    solution2, nn2 = build_cluster_tree([], values, original_to_new2)
    
    # SA优化
    if n > 1000:
        best_solution2 = simulated_annealing(solution2, n, iterations=15, initial_temp=5000.0, alpha=0.6)
    elif n > 500:
        best_solution2 = simulated_annealing(solution2, n, iterations=25, initial_temp=7000.0, alpha=0.55)
    elif n > 200:
        best_solution2 = simulated_annealing(solution2, n, iterations=40, initial_temp=8000.0, alpha=0.5)
    else:
        best_solution2 = simulated_annealing(solution2, n, iterations=60, initial_temp=10000.0, alpha=0.5)
    
    fitness2 = fitness(best_solution2, n)
    if fitness2 > best_fitness:
        best_solution = best_solution2
        best_fitness = fitness2
        best_original_to_new = original_to_new2
        best_nn = nn2
    
    # 生成算法表达式
    result = generate_algorithm(best_solution, best_original_to_new, n, best_nn)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

