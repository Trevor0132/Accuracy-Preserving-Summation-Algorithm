"""
基于数值聚类的创新解决方案 - 牺牲P换取W/A

核心思路：
1. 数值聚类：将相近的数值放在一起，优先合并，减少误差
2. 索引重排：重新映射索引，使得相近数值的索引也相近
3. 动态树结构：根据数值特征动态构建树，而不是固定的线段树
4. 允许跨块跳跃：为了更好的数值合并，允许索引不连续，产生P

策略：
- 通过数值聚类，优先合并相近数值，降低A（误差）
- 通过索引重排，尽量保持索引连续，但允许适度跳跃
- 通过动态精度选择，在保证A的前提下，尽可能降低W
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

def kahan_add_fp64(a, b, compensator):
    """FP64精度的Kahan求和"""
    # FP64就是Python的float，不需要精度转换
    # 1. 将之前的误差补偿回来：y = b - c
    y = b - compensator
    # 2. 计算新的和：t = a + y
    t = a + y
    # 3. 计算新的误差：c = (t - a) - y
    t_minus_a = t - a
    new_compensator = y - t_minus_a
    return t, new_compensator

def kahan_add_fp64_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """改进的FP64 Kahan求和：正确处理两个值和它们的补偿器"""
    # 阶段1：合并主值
    sum_main, comp_main = kahan_add_fp64(a_sum, b_sum, 0.0)
    # 阶段2：合并补偿器
    total_comp = a_comp + b_comp + comp_main
    # 使用Kahan求和将补偿器加到主值
    final_sum, final_comp = kahan_add_fp64(sum_main, total_comp, 0.0)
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
        # FP64也使用Kahan求和，进一步提高精度
        s, c = kahan_add_fp64_with_compensators(a.proposed_sum, a.compensator, b.proposed_sum, b.compensator)
        result.proposed_sum = s
        result.compensator = c
        result.cnt64 += 1
    return result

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

def cluster_values(values, n_clusters=None, max_jump=32):
    """
    数值聚类：将相近的数值分组（牺牲P换取A/W优化）
    
    策略：
    1. 全局按数值大小排序（不限制原始索引范围），允许跨簇重排
    2. 按排序后的顺序分成簇（不限制簇大小为16）
    3. 返回簇的划分和重排后的索引
    
    优化点：
    - 全局排序，相近数值优先合并，降低A（误差）
    - 允许原始索引大幅跳跃，真正牺牲P
    - 更大的簇大小，允许更多索引跳跃
    """
    n = len(values)
    
    # 全局按数值大小排序（不限制原始索引范围）
    # 这样相近的数值会被放在一起，优先合并，降低A
    values_with_idx = [(values[i], i + 1) for i in range(n)]
    values_with_idx.sort(key=lambda x: (abs(x[0]), x[0]))
    
    # 确定簇数（自适应，允许更大的簇）
    if n_clusters is None:
        # 簇大小不限制为16，允许更大的簇（如32、64）
        # 这样可以允许更多的索引跳跃，真正牺牲P
        if n < 100:
            # 小N：较小的簇，但允许跨簇重排
            n_clusters = max(1, n // 32)
        elif n < 1000:
            # 中等N：中等大小的簇
            n_clusters = max(1, n // 64)
        else:
            # 大N：更大的簇，减少簇数
            n_clusters = max(1, n // 128)
    
    # 按排序后的顺序分成簇（不限制簇大小为16）
    cluster_size = (n + n_clusters - 1) // n_clusters
    clusters = []
    new_index_map = {}  # 原始索引 -> 新索引
    
    new_idx = 1
    for i in range(0, n, cluster_size):
        # 获取排序后的一个簇
        cluster = values_with_idx[i:i+cluster_size]
        clusters.append(cluster)
        
        # 为簇内的值分配新索引（连续）
        for _, orig_idx in cluster:
            new_index_map[orig_idx] = new_idx
            new_idx += 1
    
    return clusters, new_index_map

def build_cluster_tree(clusters, values, original_to_new):
    """
    构建基于簇的树结构
    
    策略：
    1. 簇内先合并（低精度，减少W）
    2. 簇间再合并（高精度，保证A）
    """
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
    for i in range(nn - 1, 0, -1):
        left_idx = i << 1
        right_idx = (i << 1) | 1
        if left_idx < len(solution) and right_idx < len(solution):
            solution[i] = combine(solution[left_idx], solution[right_idx], solution[i].type)
    
    return solution, nn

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

def fitness(solution, n, root_idx=1):
    """
    计算适应度（多目标优化，A优先，W其次）
    
    策略：
    1. 第一优先级：A越低越好（精度优先）
    2. 第二优先级：W越小越好（成本）
    3. 可以牺牲P（内存惩罚）
    
    适应度函数设计：
    - 使用负的A作为主要目标（A越小，适应度越大）
    - 使用负的W作为次要目标（W越小，适应度越大）
    - 通过权重平衡，但A的权重远大于W
    """
    A = get_accuracy_score(solution, root_idx)
    W = get_weight(solution, root_idx)
    
    # 归一化A和W（使其在相似的数量级）
    # A的范围通常是 [0.1, 1.0]，归一化到 [0, 1]
    normalized_a = (A - 0.1) / 0.9  # 映射到 [0, 1]
    
    # W的范围取决于N，归一化到 [0, 1]
    # 最大W约为 N * 4（全部FP64），归一化
    max_w = n * 4.0
    normalized_w = W / max_w if max_w > 0 else 0.0
    
    # 多目标适应度：A的权重远大于W
    # 使用负号，因为我们要最大化适应度（A和W越小越好）
    fitness_value = -1000.0 * normalized_a - normalized_w
    
    return fitness_value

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
    depth_factor = 1.0 / (depth + 1.0)
    size_factor = math.log(subtree_size + 1.0) / math.log(2.0)
    magnitude_factor = math.log(value_magnitude + 1.0) / math.log(10.0)
    
    error_contribution = depth_factor * size_factor * magnitude_factor
    
    return error_contribution

def generate_solution_sa(solution, n, clusters, original_to_new, temperature=None, subtree_sizes=None):
    """生成SA的新解：随机修改某些节点的精度"""
    if subtree_sizes is None:
        subtree_sizes = cache_subtree_sizes(solution)
    
    nn = len(solution) // 2
    changes = []
    
    # 计算每个节点所属的簇
    node_to_cluster = {}
    cluster_id = 0
    for cluster in clusters:
        for _, orig_idx in cluster:
            new_idx = original_to_new[orig_idx]
            leaf_idx = new_idx - 1 + nn
            node_to_cluster[leaf_idx] = cluster_id
        cluster_id += 1
    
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
        top_nodes = heapq.nlargest(num_changes, error_contributions, key=lambda x: x[0])
        selected_nodes = [idx for _, idx in top_nodes]
    else:
        selected_nodes = [idx for _, idx in error_contributions]
    
    # 随机修改选中的节点
    for idx in selected_nodes:
        old_type = solution[idx].type
        
        # 【精度保护】根节点不允许降级
        if idx == 1:
            continue  # 跳过根节点，不允许降级
        
        # 判断是否为簇内节点
        left_idx = idx << 1
        right_idx = (idx << 1) | 1
        is_intra_cluster = False
        if left_idx < len(solution) and right_idx < len(solution):
            left_cluster = node_to_cluster.get(left_idx, -1)
            right_cluster = node_to_cluster.get(right_idx, -1)
            is_intra_cluster = (left_cluster == right_cluster and left_cluster >= 0)
        
        # 计算节点深度（用于保护浅层节点）
        nn = len(solution) // 2
        depth = 0
        temp_idx = idx
        while temp_idx < nn:
            temp_idx <<= 1
            depth += 1
        
        # 【优化策略】优先降低A，然后降低W
        # 策略：先尝试升级精度（降低A），如果A已经足够低，再尝试降级精度（降低W）
        current_local_a = get_accuracy_score(solution, idx)
        
        # 如果当前A较高，优先升级精度
        if current_local_a > 0.15:
            # 优先升级到更高精度
            if old_type == 0:
                new_type = random.choice([1, 2])  # FP16 -> FP32/FP64
            elif old_type == 1:
                new_type = 2  # FP32 -> FP64
            else:
                new_type = 2  # 已经是FP64，保持
        elif current_local_a > 0.12:
            # A中等，根据温度和簇类型决定
            if temperature > 1000.0:
                if is_intra_cluster:
                    # 簇内节点：可以尝试适度降级（但保护浅层节点）
                    if depth < 3:
                        new_type = random.choice([1, 2])  # 浅层节点：FP32或FP64
                    else:
                        if old_type == 2:
                            new_type = random.choice([1, 2])
                        else:
                            new_type = old_type
                else:
                    # 簇间节点：保持高精度
                    new_type = 2
            else:
                # 低温：保持当前精度或升级
                if old_type < 2:
                    new_type = 2  # 升级到FP64
                else:
                    new_type = old_type
        else:
            # A已经很低（< 0.12），可以尝试降级以降低W
            if is_intra_cluster:
                # 簇内节点：可以尝试降级（但保护浅层节点）
                if depth < 3:
                    # 浅层节点：不允许降级到FP16
                    if old_type == 2:
                        new_type = random.choice([1, 2])
                    else:
                        new_type = old_type
                else:
                    # 深层节点：可以尝试降级
                    if old_type == 2:
                        new_type = random.choice([1, 2])
                    elif old_type == 1:
                        new_type = random.choice([0, 1])
                    else:
                        new_type = 0
            else:
                # 簇间节点：保持高精度
                if old_type == 2:
                    new_type = random.choice([1, 2])
                else:
                    new_type = old_type
        
        if new_type != old_type:
            # 【精度保护】修改前检查：如果是根节点的直接子节点，需要更严格
            if idx == 2 or idx == 3:  # 根节点的直接子节点
                # 尝试修改
                single_update(solution, idx, new_type)
                # 检查全局A值
                global_a = get_accuracy_score(solution, 1)
                if global_a > 0.2:
                    # 回退修改
                    single_update(solution, idx, old_type)
                    continue
            else:
                # 其他节点：检查局部A值
                single_update(solution, idx, new_type)
                local_a = get_accuracy_score(solution, idx)
                # 如果局部A值过大，回退（使用更宽松的阈值，因为局部A可能比全局A大）
                if local_a > 0.3:  # 局部A阈值稍宽松
                    single_update(solution, idx, old_type)
                    continue
            
            changes.append((idx, old_type))
    
    return changes

def simulated_annealing(solution, n, clusters, original_to_new, iterations=100, initial_temp=10000.0, alpha=0.5):
    """
    模拟退火优化精度分配
    
    参数：
    - solution: 线段树
    - n: 数据个数
    - clusters: 簇列表
    - original_to_new: 原始索引到新索引的映射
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
    best_a = get_accuracy_score(solution)
    best_w = get_weight(solution)
    current_fitness = best_fitness
    current_a = best_a
    current_w = best_w
    temperature = adaptive_initial_temp
    
    for i in range(adaptive_iterations):
        # 生成新解
        changes = generate_solution_sa(solution, n, clusters, original_to_new, temperature, subtree_sizes)
        
        # 计算新解的指标
        new_fitness = fitness(solution, n)
        new_a = get_accuracy_score(solution)
        new_w = get_weight(solution)
        
        # 【精度保护】如果A > 0.2，直接拒绝
        if new_a > 0.2:
            # 回退更改
            changes.reverse()
            for idx, old_type in changes:
                single_update(solution, idx, old_type)
            continue  # 跳过这次迭代
        
        # 【多目标优化】判断是否更新最优解
        # 优先级1：A越低越好
        # 优先级2：如果A相同或接近，W越小越好
        is_better = False
        a_diff = abs(new_a - best_a)
        
        if new_a < best_a - 1e-10:  # A明显更低
            is_better = True
        elif a_diff < 1e-10 and new_w < best_w:  # A相同，W更小
            is_better = True
        
        if is_better:
            best_fitness = new_fitness
            best_a = new_a
            best_w = new_w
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
        
        # 【多目标优化】接受或拒绝新解
        # 优先考虑A的改进，然后考虑W
        delta_fitness = new_fitness - current_fitness
        a_improvement = current_a - new_a  # A降低是改进
        w_improvement = current_w - new_w  # W降低是改进
        
        # 计算接受概率
        if temperature > 1.0:
            # A改进的权重远大于W改进
            if a_improvement > 0:
                # A降低了，大幅增加接受概率
                exp_arg = (delta_fitness + a_improvement * 10000.0 + w_improvement * 10.0) / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
            elif a_improvement < -1e-10:
                # A增加了，大幅降低接受概率
                exp_arg = (delta_fitness + a_improvement * 10000.0 + w_improvement * 10.0) / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
            else:
                # A基本相同，主要考虑W和fitness
                exp_arg = (delta_fitness + w_improvement * 10.0) / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
        else:
            # 低温：只接受A不增加且fitness更好的解
            if a_improvement >= 0 and delta_fitness > 0:
                accept_prob = 1.0
            else:
                accept_prob = 0.0
        
        if accept_prob > random.random():
            current_fitness = new_fitness
            current_a = new_a
            current_w = new_w
        else:
            # 回退更改
            changes.reverse()
            for idx, old_type in changes:
                single_update(solution, idx, old_type)
        
        # 降低温度
        temperature *= alpha
    
    # 【精度保护】SA结束后，检查最终解的A值，如果A > 0.2，强制升级关键节点
    final_a = get_accuracy_score(best_solution, 1)
    if final_a > 0.2:
        # 强制根节点使用FP64
        if best_solution[1].type != 2:
            single_update(best_solution, 1, 2)
            final_a = get_accuracy_score(best_solution, 1)
        
        # 如果仍然A > 0.2，升级根节点的直接子节点
        if final_a > 0.2:
            for child_idx in [2, 3]:
                if child_idx < len(best_solution) and best_solution[child_idx].type != 2:
                    single_update(best_solution, child_idx, 2)
                    final_a = get_accuracy_score(best_solution, 1)
                    if final_a <= 0.2:
                        break
        
        # 如果仍然A > 0.2，继续升级浅层节点
        if final_a > 0.2:
            nn = len(best_solution) // 2
            # 升级前几层节点（深度 < 4）
            for depth in range(2, 4):
                start_idx = 1 << depth
                end_idx = min(1 << (depth + 1), nn)
                for idx in range(start_idx, end_idx):
                    if idx < len(best_solution) and best_solution[idx].type != 2:
                        single_update(best_solution, idx, 2)
                        final_a = get_accuracy_score(best_solution, 1)
                        if final_a <= 0.2:
                            break
                if final_a <= 0.2:
                    break
    
    return best_solution

def generate_algorithm_cluster(solution, clusters, original_to_new, n, nn):
    """
    生成算法表达式（使用新索引，可能产生P）
    """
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
    
    # 【核心创新】数值聚类和索引重排
    clusters, original_to_new = cluster_values(values)
    
    # 构建基于簇的树
    solution, nn = build_cluster_tree(clusters, values, original_to_new)
    
    # 【核心优化】使用模拟退火优化精度分配
    # 根据N自适应调整SA参数
    if n > 1000:
        best_solution = simulated_annealing(solution, n, clusters, original_to_new, iterations=15, initial_temp=5000.0, alpha=0.6)
    elif n > 500:
        best_solution = simulated_annealing(solution, n, clusters, original_to_new, iterations=25, initial_temp=7000.0, alpha=0.55)
    elif n > 200:
        best_solution = simulated_annealing(solution, n, clusters, original_to_new, iterations=40, initial_temp=8000.0, alpha=0.5)
    else:
        best_solution = simulated_annealing(solution, n, clusters, original_to_new, iterations=60, initial_temp=10000.0, alpha=0.5)
    
    # 生成算法表达式（使用原始索引，但顺序可能不连续）
    result = generate_algorithm_cluster(best_solution, clusters, original_to_new, n, nn)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

