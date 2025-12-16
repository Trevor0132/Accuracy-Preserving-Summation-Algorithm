"""
全部使用FP64 + SA优化求和顺序方案

核心思路：
1. 所有节点都使用FP64，保证最高精度
2. 使用模拟退火（SA）算法优化求和顺序
3. SA优化的是值的排列顺序（通过重新排列叶子节点）
4. 目标：达到A=0.1

策略：
- 初始状态：按原始顺序或按绝对值排序
- SA操作：交换两个叶子节点的位置（改变求和顺序）
- 评估函数：重点关注A值（准确性），其次考虑W（权重）
- 所有节点固定为FP64，不改变精度

优势：
- 固定FP64，保证最高精度
- SA优化求和顺序，可能找到更好的排列
- 重点关注A值，目标明确
"""

import sys
import struct
import math
import random

# 精度权重（虽然全部是FP64，但用于计算W）
WEIGHT_D = 4.0  # FP64

def float_to_fp64(x):
    """FP64就是Python的float，直接返回"""
    return float(x)

class Node:
    """线段树节点（全部FP64）"""
    def __init__(self, real_sum=0.0, proposed_sum=0.0, idx=-1):
        self.real_sum = real_sum  # 精确和（FP64）
        self.proposed_sum = proposed_sum  # 使用FP64计算的和
        self.type = 2  # 固定为FP64
        self.cnt64 = 0  # FP64操作计数
        self.bad = True  # 是否无效节点
        self.idx = idx  # 节点索引
    
    def __repr__(self):
        return f"Node(real={self.real_sum}, proposed={self.proposed_sum}, cnt64={self.cnt64}, bad={self.bad}, idx={self.idx})"

def combine(a, b):
    """
    合并两个节点（全部使用FP64）
    """
    result = Node()
    if a.bad and b.bad:
        return result
    if a.bad:
        result.real_sum = b.real_sum
        result.proposed_sum = b.proposed_sum
        result.cnt64 = b.cnt64
        result.bad = b.bad
        result.idx = b.idx
        return result
    if b.bad:
        result.real_sum = a.real_sum
        result.proposed_sum = a.proposed_sum
        result.cnt64 = a.cnt64
        result.bad = a.bad
        result.idx = a.idx
        return result
    
    # 合并（FP64加法）
    result.real_sum = a.real_sum + b.real_sum
    result.proposed_sum = a.proposed_sum + b.proposed_sum  # FP64加法
    result.cnt64 = a.cnt64 + b.cnt64 + 1  # 一次FP64加法操作
    result.bad = False
    result.idx = a.idx // 2 if a.idx >= 0 else -1
    
    return result

def complete_update(solution):
    """完全更新线段树"""
    nn = len(solution) // 2
    for i in range(nn - 1, 0, -1):
        left = solution[i << 1]
        right = solution[(i << 1) | 1]
        solution[i] = combine(left, right)

def get_accuracy_score(solution, exact_sum):
    """
    计算准确性得分A
    
    A = (max(|Sc - Se| / max(|Se|, 1e-200), 1e-20))^0.05
    
    其中：
    - Sc: 计算和（solution[1].proposed_sum）
    - Se: 精确和（exact_sum）
    """
    if solution[1].bad:
        return 1.0
    
    Sc = solution[1].proposed_sum
    Se = exact_sum
    
    # 计算相对误差
    abs_se = abs(Se)
    if abs_se < 1e-200:
        abs_se = 1e-200
    
    relative_error = abs(Sc - Se) / abs_se
    if relative_error < 1e-20:
        relative_error = 1e-20
    
    # A = (relative_error)^0.05
    A = math.pow(relative_error, 0.05)
    
    return A

def fitness(solution, n, exact_sum):
    """
    评估函数：重点关注A值，其次考虑W
    
    目标：最小化A（达到0.1），其次最小化W
    """
    if solution[1].bad:
        return -1e10  # 无效解，返回极低分数
    
    # 计算A值
    A = get_accuracy_score(solution, exact_sum)
    
    # 计算W值
    W = solution[1].cnt64 * WEIGHT_D
    
    # 计算C值
    C = W / (n - 1) if n > 1 else W
    
    # 计算D值
    D = 10.0 / math.sqrt(C + 0.5)
    
    # 计算Score
    Score = D / A
    
    # 评估函数：优先A，其次W
    # 如果A <= 0.1，给予高分；否则惩罚
    if A <= 0.1:
        # A达到目标，主要优化W
        fitness_value = 10000.0 - W  # 越大越好
    else:
        # A未达到目标，主要优化A
        # 使用负的A值作为惩罚，A越小越好
        fitness_value = -1000.0 * A - W * 0.01
    
    return fitness_value

def rebuild_tree_from_permutation(solution, nn, values, permutation):
    """
    根据排列顺序重新构建线段树
    
    参数：
    - solution: 线段树
    - nn: 线段树大小
    - values: 原始值数组（保持原始索引对应关系）
    - permutation: 排列数组，permutation[i]表示第i个位置（0-based）应该使用哪个原始索引的值（1-based）
    """
    n = len(values)
    
    # 重新初始化叶子节点（根据permutation）
    for i in range(n):
        orig_idx = permutation[i]  # 原始索引（1-based）
        val = values[orig_idx - 1]  # 对应的值
        solution[i + nn] = Node(val, val, i + nn)
        solution[i + nn].bad = False
        solution[i + nn].cnt64 = 0
    
    # 填充剩余的叶子节点（如果有）
    for i in range(n, nn):
        solution[i + nn] = Node(0.0, 0.0, i + nn)
        solution[i + nn].bad = True
    
    # 更新线段树
    complete_update(solution)

def generate_solution(permutation, n, temperature=None):
    """
    生成新解：使用更激进的邻域操作（无硬阈值）
    
    策略（根据温度自适应选择）：
    1. 高温时：大范围操作（反转、移动、交换段）
    2. 低温时：局部操作（交换两个位置）
    3. 中等温度：中等范围操作
    
    操作类型：
    - swap: 交换两个位置
    - reverse: 反转一段
    - move: 移动一段到新位置
    - swap_segment: 交换两段
    """
    if temperature is None:
        temperature = 1000.0
    
    # 根据温度自适应选择操作类型（无硬阈值，平滑过渡）
    # 高温时更激进，低温时更保守
    high_temp_threshold = 5000.0
    low_temp_threshold = 100.0
    
    # 计算操作强度（0-1之间，连续值）
    if temperature > high_temp_threshold:
        intensity = 1.0
    elif temperature < low_temp_threshold:
        intensity = 0.0
    else:
        # 线性插值
        intensity = (temperature - low_temp_threshold) / (high_temp_threshold - low_temp_threshold)
    
    # 根据强度随机选择操作类型
    rand = random.random()
    
    if rand < 0.3 * intensity:
        # 操作1：反转一段（高温时更可能）
        start = random.randint(0, max(0, n - 2))
        length = random.randint(2, min(10, n - start))
        end = start + length - 1
        # 反转 [start, end]
        permutation[start:end+1] = permutation[start:end+1][::-1]
        return ('reverse', start, end)
        
    elif rand < 0.5 * intensity:
        # 操作2：移动一段到新位置（高温时更可能）
        start = random.randint(0, max(0, n - 2))
        length = random.randint(2, min(10, n - start))
        end = start + length - 1
        # 选择新位置（不能与旧位置重叠）
        new_pos = random.randint(0, n - length)
        max_retries = 100
        retry_count = 0
        while new_pos >= start and new_pos <= end and retry_count < max_retries:
            new_pos = random.randint(0, n - length)
            retry_count += 1
        
        # 如果重试次数过多，回退到简单交换
        if retry_count >= max_retries:
            pos1 = random.randint(0, n - 1)
            pos2 = random.randint(0, n - 1)
            retry_count2 = 0
            while pos2 == pos1 and retry_count2 < max_retries:
                pos2 = random.randint(0, n - 1)
                retry_count2 += 1
            if retry_count2 < max_retries:
                permutation[pos1], permutation[pos2] = permutation[pos2], permutation[pos1]
                return ('swap', pos1, pos2)
            else:
                # 如果还是找不到，直接返回，不改变排列
                return ('swap', 0, 0)
        
        # 移动段：将 [start:end+1] 移动到 new_pos
        segment = permutation[start:end+1][:]  # 深拷贝
        # 删除原位置的段
        if new_pos < start:
            # 向前移动：将 [new_pos:start] 向右移动length个位置
            for i in range(start - 1, new_pos - 1, -1):
                permutation[i + length] = permutation[i]
            permutation[new_pos:new_pos+length] = segment
        else:
            # 向后移动：将 [end+1:new_pos] 向左移动length个位置
            for i in range(end + 1, new_pos):
                permutation[i - length] = permutation[i]
            permutation[new_pos:new_pos+length] = segment
        
        return ('move', start, end, new_pos)
        
    elif rand < 0.7 * intensity:
        # 操作3：交换两段（高温时更可能）
        # 选择第一段
        start1 = random.randint(0, max(0, n - 2))
        length1 = random.randint(2, min(5, n - start1))
        end1 = start1 + length1 - 1
        
        # 选择第二段（不能与第一段重叠）
        start2 = random.randint(0, n - 2)
        max_retries = 100
        retry_count = 0
        while start2 >= start1 and start2 <= end1 and retry_count < max_retries:
            start2 = random.randint(0, n - 2)
            retry_count += 1
        
        # 如果重试次数过多，回退到简单交换
        if retry_count >= max_retries:
            pos1 = random.randint(0, n - 1)
            pos2 = random.randint(0, n - 1)
            retry_count2 = 0
            while pos2 == pos1 and retry_count2 < max_retries:
                pos2 = random.randint(0, n - 1)
                retry_count2 += 1
            if retry_count2 < max_retries:
                permutation[pos1], permutation[pos2] = permutation[pos2], permutation[pos1]
                return ('swap', pos1, pos2)
            else:
                # 如果还是找不到，直接返回，不改变排列
                return ('swap', 0, 0)
        
        length2 = random.randint(2, min(5, n - start2))
        end2 = start2 + length2 - 1
        
        # 确保不重叠
        if not (end1 < start2 or end2 < start1):
            # 如果重叠，回退到简单交换
            pos1 = random.randint(0, n - 1)
            pos2 = random.randint(0, n - 1)
            retry_count3 = 0
            while pos2 == pos1 and retry_count3 < max_retries:
                pos2 = random.randint(0, n - 1)
                retry_count3 += 1
            if retry_count3 < max_retries:
                permutation[pos1], permutation[pos2] = permutation[pos2], permutation[pos1]
                return ('swap', pos1, pos2)
            else:
                # 如果还是找不到，直接返回，不改变排列
                return ('swap', 0, 0)
        
        # 交换两段
        segment1 = permutation[start1:end1+1]
        segment2 = permutation[start2:end2+1]
        permutation[start1:start1+length1] = segment2
        permutation[start2:start2+length2] = segment1
        
        return ('swap_segment', start1, end1, start2, end2)
        
    else:
        # 操作4：交换两个位置（所有温度都可能，但低温时更常见）
        pos1 = random.randint(0, n - 1)
        pos2 = random.randint(0, n - 1)
        max_retries = 100
        retry_count = 0
        while pos2 == pos1 and retry_count < max_retries:
            pos2 = random.randint(0, n - 1)
            retry_count += 1
        
        # 如果重试次数过多（理论上不应该发生，因为n>=2时总能找到不同的pos2）
        # 但为了安全，还是处理一下
        if retry_count >= max_retries:
            # 如果n==1，无法交换，直接返回
            if n == 1:
                return ('swap', 0, 0)
            # 否则强制选择不同的位置
            pos2 = (pos1 + 1) % n
        
        permutation[pos1], permutation[pos2] = permutation[pos2], permutation[pos1]
        return ('swap', pos1, pos2)

def simulated_annealing(solution, n, nn, values, exact_sum, permutation, iterations=100, initial_temp=10000.0, alpha=0.95):
    """
    模拟退火算法优化求和顺序
    
    参数：
    - solution: 线段树
    - n: 数据个数
    - nn: 线段树大小
    - values: 原始值数组
    - exact_sum: 精确和
    - permutation: 排列数组
    - iterations: 迭代次数
    - initial_temp: 初始温度
    - alpha: 温度衰减系数
    """
    best_solution = [Node() for _ in solution]
    best_permutation = permutation[:]  # 深拷贝排列
    
    # 初始化最优解
    rebuild_tree_from_permutation(solution, nn, values, permutation)
    best_fitness = fitness(solution, n, exact_sum)
    best_a = get_accuracy_score(solution, exact_sum)
    
    # 深拷贝当前线段树
    for i in range(len(solution)):
        best_solution[i] = Node(
            solution[i].real_sum,
            solution[i].proposed_sum,
            solution[i].idx
        )
        best_solution[i].cnt64 = solution[i].cnt64
        best_solution[i].bad = solution[i].bad
    
    current_fitness = best_fitness
    current_a = best_a
    temperature = initial_temp
    
    for i in range(iterations):
        # 生成新解（交换排列中的两个位置）
        swap_pair = generate_solution(permutation, n, temperature)
        
        # 重新构建线段树
        rebuild_tree_from_permutation(solution, nn, values, permutation)
        
        # 计算新解的fitness
        new_fitness = fitness(solution, n, exact_sum)
        new_a = get_accuracy_score(solution, exact_sum)
        
        delta = new_fitness - current_fitness
        
        # 更新最优解
        if new_fitness > best_fitness or (new_a < best_a and new_a <= 0.1):
            best_fitness = new_fitness
            best_a = new_a
            best_permutation = permutation[:]  # 深拷贝排列
            # 深拷贝当前线段树
            for j in range(len(solution)):
                best_solution[j] = Node(
                    solution[j].real_sum,
                    solution[j].proposed_sum,
                    solution[j].idx
                )
                best_solution[j].cnt64 = solution[j].cnt64
                best_solution[j].bad = solution[j].bad
        
        # 接受或拒绝新解
        # 如果A值降低，更倾向于接受
        a_improvement = current_a - new_a
        
        if temperature > 0.01:
            if a_improvement > 0:
                # A值降低，增加接受概率
                exp_arg = (delta + a_improvement * 1000.0) / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
            else:
                # A值增加，正常接受概率
                exp_arg = delta / temperature
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
        else:
            # 温度太低，只接受更好的解
            accept_prob = 0.0
        
        if delta > 0 or accept_prob > random.random():
            current_fitness = new_fitness
            current_a = new_a
        else:
            # 回退更改（根据操作类型回退）
            op_type = swap_pair[0]
            if op_type == 'swap':
                pos1, pos2 = swap_pair[1], swap_pair[2]
                permutation[pos1], permutation[pos2] = permutation[pos2], permutation[pos1]
            elif op_type == 'reverse':
                start, end = swap_pair[1], swap_pair[2]
                permutation[start:end+1] = permutation[start:end+1][::-1]
            elif op_type == 'move':
                start, end, new_pos = swap_pair[1], swap_pair[2], swap_pair[3]
                length = end - start + 1
                # 回退move操作：将段从new_pos移回start
                segment = permutation[new_pos:new_pos+length][:]  # 深拷贝
                if new_pos < start:
                    # 原来是从start移到new_pos（前面），现在移回去
                    # 将 [new_pos:start] 向左移动length个位置
                    for i in range(new_pos, start):
                        permutation[i] = permutation[i + length]
                    # 将段放回原位置
                    permutation[start:start+length] = segment
                else:
                    # 原来是从start移到new_pos（后面），现在移回去
                    # 将 [end+1:new_pos] 向右移动length个位置
                    for i in range(new_pos - 1, end, -1):
                        permutation[i] = permutation[i - length]
                    # 将段放回原位置
                    permutation[start:start+length] = segment
            elif op_type == 'swap_segment':
                start1, end1, start2, end2 = swap_pair[1], swap_pair[2], swap_pair[3], swap_pair[4]
                length1 = end1 - start1 + 1
                length2 = end2 - start2 + 1
                segment1 = permutation[start1:start1+length1]
                segment2 = permutation[start2:start2+length2]
                permutation[start1:start1+length1] = segment2
                permutation[start2:start2+length2] = segment1
            # 重新构建线段树
            rebuild_tree_from_permutation(solution, nn, values, permutation)
        
        # 降低温度
        temperature *= alpha
    
    # 使用最优排列重新构建线段树
    rebuild_tree_from_permutation(solution, nn, values, best_permutation)
    return solution, best_permutation

def generate_improved_initial_state(values, n, exact_sum):
    """
    生成改进的初始状态，使其更接近最优解（无硬阈值）
    
    策略：
    1. 计算数据特征（抵消程度、数值范围等）的连续值
    2. 使用加权组合策略，根据特征强度平滑过渡
    3. 综合考虑符号、绝对值、范围，无硬阈值
    """
    # 1. 检测数据特征（连续值，无硬阈值）
    positive_values = [v for v in values if v > 0]
    negative_values = [v for v in values if v < 0]
    zero_values = [v for v in values if v == 0]
    
    positive_sum = sum(positive_values) if positive_values else 0.0
    negative_sum = sum(negative_values) if negative_values else 0.0
    
    # 计算抵消程度（连续值，0-1之间）
    max_abs_sum = max(abs(positive_sum), abs(negative_sum), 1e-200)
    cancellation_ratio = abs(positive_sum + negative_sum) / max_abs_sum if max_abs_sum > 0 else 1.0
    # 转换为抵消强度：越小越严重（0表示完全抵消，1表示无抵消）
    cancellation_strength = 1.0 - min(cancellation_ratio, 1.0)
    
    # 计算数值范围（连续值）
    abs_values = [abs(v) for v in values if v != 0]
    if abs_values:
        min_abs = min(abs_values)
        max_abs = max(abs_values)
        range_ratio = max_abs / min_abs if min_abs > 0 else 1.0
        # 转换为范围强度：越大越严重（对数尺度，平滑）
        range_strength = min(math.log10(range_ratio + 1) / 10.0, 1.0)  # 归一化到0-1
    else:
        range_strength = 0.0
    
    # 2. 生成多个候选排序策略
    indexed_values = [(i + 1, values[i]) for i in range(n)]
    
    # 策略1：分组求和（适合抵消严重的情况）
    positive_indices = [(i + 1, values[i]) for i in range(n) if values[i] > 0]
    negative_indices = [(i + 1, values[i]) for i in range(n) if values[i] < 0]
    zero_indices = [(i + 1, values[i]) for i in range(n) if values[i] == 0]
    positive_indices.sort(key=lambda x: abs(x[1]))
    negative_indices.sort(key=lambda x: abs(x[1]))
    grouped_order = positive_indices + negative_indices + zero_indices
    
    # 策略2：按绝对值排序（适合大数吞小数的情况）
    abs_order = indexed_values[:]
    abs_order.sort(key=lambda x: abs(x[1]))
    
    # 策略3：综合考虑符号和绝对值（一般情况）
    mixed_order = indexed_values[:]
    mixed_order.sort(key=lambda x: (x[1] < 0, abs(x[1])))
    
    # 3. 根据特征强度加权组合（无硬阈值，平滑过渡）
    # 抵消强度高时，更倾向于分组排序
    # 范围强度高时，更倾向于绝对值排序
    # 否则使用混合排序
    
    # 计算权重（平滑过渡，无硬阈值）
    group_weight = cancellation_strength * 0.6  # 抵消严重时，分组权重高
    abs_weight = range_strength * 0.4  # 范围大时，绝对值排序权重高
    mixed_weight = 1.0 - group_weight - abs_weight
    mixed_weight = max(0.0, mixed_weight)  # 确保非负
    
    # 归一化权重
    total_weight = group_weight + abs_weight + mixed_weight
    if total_weight > 0:
        group_weight /= total_weight
        abs_weight /= total_weight
        mixed_weight /= total_weight
    
    # 根据权重选择策略（随机选择，但概率与权重成正比）
    rand = random.random()
    if rand < group_weight:
        indexed_values = grouped_order
    elif rand < group_weight + abs_weight:
        indexed_values = abs_order
    else:
        indexed_values = mixed_order
    
    # 4. 生成排列数组
    permutation = [orig_idx for orig_idx, _ in indexed_values]
    
    return permutation

def power_of_two(n):
    """计算大于等于n的最小2的幂"""
    p = 1
    while p < n:
        p <<= 1
    return p

def get_algorithm(solution, n, idx, nn, permutation):
    """
    生成算法表达式
    
    格式：{d:left,right} 或 单个索引
    
    参数：
    - permutation: 排列数组，permutation[i]表示第i个位置（0-based）对应的原始索引（1-based）
    """
    if idx >= nn:
        # 叶子节点：返回原始索引
        leaf_pos = idx - nn  # 在线段树中的位置（0-based）
        if leaf_pos < n:
            orig_idx = permutation[leaf_pos]  # 对应的原始索引（1-based）
            return str(orig_idx)
        return ""
    
    left = get_algorithm(solution, n, idx << 1, nn, permutation)
    right = get_algorithm(solution, n, (idx << 1) | 1, nn, permutation)
    
    if not left and not right:
        return ""
    if not left:
        return right
    if not right:
        return left
    
    # 所有节点都是FP64
    return "{" + "d" + ":" + left + "," + right + "}"

def solve():
    """主函数"""
    if len(sys.argv) < 3:
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    with open(input_path, 'r') as f:
        content = f.read().split()
    
    if not content:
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
    
    # 计算精确和（用于评估A值）
    exact_sum = sum(values)  # 使用Python的精确求和
    
    # 计算线段树大小（2的幂）
    nn = power_of_two(n)
    
    # 改进的初始状态生成策略
    permutation = generate_improved_initial_state(values, n, exact_sum)
    
    # 初始化线段树
    solution = [Node() for _ in range(nn << 1)]
    
    # 初始化内部节点为FP64
    for i in range(1, nn):
        solution[i].type = 2  # FP64
    
    # 根据初始排列构建线段树
    rebuild_tree_from_permutation(solution, nn, values, permutation)
    
    # 模拟退火优化求和顺序
    # # 根据N调整迭代次数和参数
    # if n > 1000:
    #     # 超大N：减少迭代次数
    #     best_solution, best_permutation = simulated_annealing(solution, n, nn, values, exact_sum, permutation, iterations=50, initial_temp=5000.0, alpha=0.98)
    # elif n > 500:
    #     # 大N：适度减少
    #     best_solution, best_permutation = simulated_annealing(solution, n, nn, values, exact_sum, permutation, iterations=100, initial_temp=7000.0, alpha=0.97)
    # elif n > 200:
    #     # 中等N：正常迭代
    #     best_solution, best_permutation = simulated_annealing(solution, n, nn, values, exact_sum, permutation, iterations=200, initial_temp=8000.0, alpha=0.96)
    # else:
    #     # 小N：更多迭代
    best_solution, best_permutation = simulated_annealing(solution, n, nn, values, exact_sum, permutation, iterations=300, initial_temp=10000.0, alpha=0.95)
    
    # 生成算法表达式（使用最优排列）
    result = get_algorithm(best_solution, n, 1, nn, best_permutation)
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

