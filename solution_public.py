"""
Accuracy-Preserving Summation Algorithm - 基于论文和C++实现的版本

参考：
1. 论文：An Efficient Summation Algorithm for the Accuracy, Convergence and Reproducibility of Parallel Numerical Methods
2. C++实现：A_Accuracy_Preserving_Summation_Algorithm.cpp

核心思想：
- 使用线段树（segment tree）结构组织计算
- 每个内部节点可以选择不同的精度（FP16/FP32/FP64）
- 使用模拟退火算法优化精度选择
- 最大化得分：Score = D / A，其中 D = 10.0 / sqrt(C + 0.5)

使用方法：
    python solution_public.py <input_file> <output_file>
"""
import sys
import struct
import math
import random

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
    """线段树节点"""
    def __init__(self, real_sum=0.0, proposed_sum=0.0, node_type=2, idx=-1):
        self.real_sum = real_sum  # 精确和（FP64）
        self.proposed_sum = proposed_sum  # 使用指定精度计算的和
        self.type = node_type  # 0=FP16(h), 1=FP32(s), 2=FP64(d)
        self.cnt16 = 0  # FP16操作计数
        self.cnt32 = 0  # FP32操作计数
        self.cnt64 = 0  # FP64操作计数
        self.bad = True  # 是否无效节点
        self.idx = idx  # 节点索引
    
    def __repr__(self):
        return f"Node(real={self.real_sum}, proposed={self.proposed_sum}, type={self.type}, cnt16={self.cnt16}, cnt32={self.cnt32}, cnt64={self.cnt64}, bad={self.bad}, idx={self.idx})"

def combine(a, b, node_type):
    """
    合并两个子节点
    根据node_type选择精度：0=FP16, 1=FP32, 2=FP64
    """
    result = Node()
    
    if a.bad and b.bad:
        return result
    
    if a.bad:
        return b
    
    if b.bad:
        return a
    
    result.bad = False
    result.idx = a.idx // 2 if a.idx >= 0 else -1
    
    # 精确和（FP64）
    result.real_sum = a.real_sum + b.real_sum
    
    # 操作计数
    result.cnt16 = a.cnt16 + b.cnt16
    result.cnt32 = a.cnt32 + b.cnt32
    result.cnt64 = a.cnt64 + b.cnt64
    
    result.type = node_type
    
    # 根据精度类型计算proposed_sum
    num1 = a.proposed_sum
    num2 = b.proposed_sum
    
    if node_type == 0:  # FP16
        f1 = float_to_fp16(num1)
        f2 = float_to_fp16(num2)
        result.proposed_sum = float_to_fp16(f1 + f2)
        result.cnt16 += 1
    elif node_type == 1:  # FP32
        result.proposed_sum = float_to_fp32(float_to_fp32(num1) + float_to_fp32(num2))
        result.cnt32 += 1
    else:  # node_type == 2, FP64
        result.proposed_sum = num1 + num2
        result.cnt64 += 1
    
    return result

def complete_update(solution):
    """完全更新线段树：从叶子节点向上更新所有节点"""
    n = len(solution) // 2
    
    # 从下往上更新
    for i in range(n - 1, 0, -1):
        left_idx = i << 1
        right_idx = (i << 1) | 1
        if left_idx < len(solution) and right_idx < len(solution):
            solution[i] = combine(solution[left_idx], solution[right_idx], solution[i].type)

def single_update(solution, idx, node_type):
    """单点更新：更新指定节点及其所有祖先节点"""
    n = len(solution) // 2
    
    # 更新当前节点
    left_idx = idx << 1
    right_idx = (idx << 1) | 1
    if left_idx < len(solution) and right_idx < len(solution):
        solution[idx] = combine(solution[left_idx], solution[right_idx], node_type)
    
    # 向上更新祖先节点
    idx = idx >> 1
    while idx > 0:
        left_idx = idx << 1
        right_idx = (idx << 1) | 1
        if left_idx < len(solution) and right_idx < len(solution):
            solution[idx] = combine(solution[left_idx], solution[right_idx], solution[idx].type)
        idx = idx >> 1

def get_accuracy_score(solution):
    """
    计算精度得分A
    严格按照赛题PDF中的公式：
    A = (max(|Sc-Se|/max(|Se|, 10^-200), 10^-20))^0.05
    """
    root = solution[1]
    Se = root.real_sum
    Sc = root.proposed_sum
    
    eps1 = 1e-200
    eps2 = 1e-20
    expo = 0.05
    
    abs_diff = abs(Sc - Se)
    
    # 计算归一化误差
    if abs(Se) >= eps1:
        # |Se| >= 10^-200，分母是 |Se|
        normalized_error = abs_diff / abs(Se) if abs(Se) > 0 else abs_diff / eps1
    else:
        # |Se| < 10^-200，分母使用 10^-200
        if abs(Se) > 0:
            normalized_error = abs_diff / eps1
        else:
            # 精确值为0的情况
            normalized_error = abs(Sc) / eps1 if abs(Sc) > 0 else eps2
    
    # 取 max(..., 10^-20)
    normalized_error = max(normalized_error, eps2)
    
    # 计算 A = (normalized_error)^0.05
    A = normalized_error ** expo
    
    # 最小值是0.1（当完全精确时，A = (10^-20)^0.05 = 0.1）
    return max(0.1, A)

def get_weight(solution):
    """计算总权重W"""
    root = solution[1]
    W = root.cnt16 * WEIGHT_H + root.cnt32 * WEIGHT_S + root.cnt64 * WEIGHT_D
    return W

def fitness(solution, n):
    """
    计算适应度（得分）
    Score = D / A
    其中：
    - C = W / (N - 1)
    - D = 10.0 / sqrt(C + 0.5)
    - A = 精度得分
    """
    A = get_accuracy_score(solution)
    W = get_weight(solution)
    
    if n > 1:
        C = W / (n - 1)
    else:
        C = W
    
    D = 10.0 / math.sqrt(C + 0.5)
    score = D / A
    
    return score

def roulette(idx):
    """
    轮盘赌选择精度类型
    根据节点深度（log2(idx)）调整概率分布
    - 浅层节点（接近根）：更倾向于FP64（高精度）
    - 深层节点（接近叶子）：更倾向于FP16（低成本）
    """
    h = math.log2(idx + 1) if idx > 0 else 0
    
    pH = 1.0 / (h + 1)  # FP16概率
    pD = h / (h + 1)    # FP64概率
    pS = (pH + pD) / 2  # FP32概率
    
    s = pH + pD + pS
    
    # 归一化概率
    p = [pD / s, pS / s, pH / s]  # [FP64, FP32, FP16]
    
    # 累积概率
    for i in range(1, 3):
        p[i] += p[i - 1]
    
    # 随机选择
    r = random.random()
    if r <= p[0]:
        return 2  # FP64
    elif r <= p[1]:
        return 1  # FP32
    else:
        return 0  # FP16

def generate_solution(solution, n):
    """
    生成新解：随机修改一些节点的精度类型
    使用树形遍历，从根节点向下随机选择路径
    """
    changes = []
    
    # 随机选择一个内部节点
    nn = len(solution) // 2
    idx = random.randint(1, nn - 1)
    
    # 跳过无效节点
    while idx < nn and solution[idx].bad and solution[idx].idx != -1:
        idx = random.randint(1, nn - 1)
    
    # 从选中的节点向下遍历
    while idx < nn and solution[idx].idx != -1:
        if not solution[idx].bad:
            # 根据深度决定是否改变
            dont_change = 1.0 / math.sqrt(math.log2(idx + 1))
            
            if random.random() <= dont_change:
                # 保存旧类型
                changes.append((idx, solution[idx].type))
                # 使用轮盘赌选择新类型
                new_type = roulette(idx)
                single_update(solution, idx, new_type)
            
            # 随机选择左子树或右子树
            side = 0 if random.random() <= 0.5 else 1
            idx = (idx << 1) | side
    
    return changes

def simulated_annealing(solution, n, iterations=100, initial_temp=10000.0, alpha=0.5):
    """
    模拟退火算法优化精度选择
    
    参数：
    - solution: 线段树
    - n: 数据个数
    - iterations: 迭代次数
    - initial_temp: 初始温度
    - alpha: 温度衰减系数
    """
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
    
    best_fitness = fitness(solution, n)
    current_fitness = best_fitness
    temperature = initial_temp
    
    for i in range(iterations):
        # 生成新解
        changes = generate_solution(solution, n)
        new_fitness = fitness(solution, n)
        
        delta = new_fitness - current_fitness
        
        # 更新最优解
        if new_fitness > best_fitness:
            best_fitness = new_fitness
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
        
        # 接受或拒绝新解
        if delta > 0 or math.exp(delta / temperature) > random.random():
            current_fitness = new_fitness
        else:
            # 回退更改
            changes.reverse()
            for idx, old_type in changes:
                single_update(solution, idx, old_type)
        
        # 降低温度
        temperature *= alpha
    
    return best_solution

def power_of_two(n):
    """计算大于等于n的最小2的幂"""
    p = 1
    while p < n:
        p <<= 1
    return p

def helper_type(node_type):
    """将节点类型转换为字符串"""
    if node_type == 0:
        return "h"
    elif node_type == 1:
        return "s"
    else:
        return "d"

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
    
    # 计算线段树大小（2的幂）
    nn = power_of_two(n)
    
    # 初始化线段树
    solution = [Node() for _ in range(nn << 1)]
    
    # 初始化叶子节点
    for i in range(n):
        solution[i + nn] = Node(values[i], values[i], 2, i + 1)
        solution[i + nn].bad = False
        solution[i + nn].cnt64 = 0  # 叶子节点不需要操作
    
    # 初始化内部节点为FP64（默认高精度）
    for i in range(1, nn):
        solution[i].type = 2  # FP64
    
    # 完全更新线段树
    complete_update(solution)
    
    # 模拟退火优化
    best_solution = simulated_annealing(solution, n, iterations=100, initial_temp=10000.0, alpha=0.5)
    
    # 生成算法表达式
    result = get_algorithm(best_solution, n, 1, nn)
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

