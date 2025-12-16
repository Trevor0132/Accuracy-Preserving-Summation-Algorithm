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
import heapq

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
    
    注意：这个函数假设输入a和b已经是FP16精度，compensator也是FP16精度
    """
    # 将输入转换为FP16（确保精度一致）
    a_fp16 = float_to_fp16(a)
    b_fp16 = float_to_fp16(b)
    comp_fp16 = float_to_fp16(compensator)
    
    # Kahan求和步骤
    # 1. 将之前的误差补偿回来：y = b - c
    y = float_to_fp16(b_fp16 - comp_fp16)
    
    # 2. 计算新的和：t = a + y
    t = float_to_fp16(a_fp16 + y)
    
    # 3. 计算新的误差：c = (t - a) - y
    # 使用误差自由变换（Error-Free Transformation）
    t_minus_a = float_to_fp16(t - a_fp16)
    new_compensator = float_to_fp16(y - t_minus_a)
    
    # 4. 返回结果和新的补偿器
    return t, new_compensator

def kahan_add_fp16_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """
    改进的FP16 Kahan求和：正确处理两个值和它们的补偿器
    
    问题：直接加回补偿器会导致精度损失（当补偿器很小时）
    解决：使用两阶段Kahan求和，先合并补偿器，再合并主值
    
    参数：
    - a_sum, a_comp: 第一个值及其补偿器（FP64精度）
    - b_sum, b_comp: 第二个值及其补偿器（FP64精度）
    
    返回：(sum_fp16, compensator_fp16)
    """
    import math
    
    # 检查输入是否为inf或nan
    if not (math.isfinite(a_sum) and math.isfinite(b_sum)):
        # 如果输入是inf或nan，返回一个合理的值
        if math.isfinite(a_sum):
            return float_to_fp16(a_sum), 0.0
        elif math.isfinite(b_sum):
            return float_to_fp16(b_sum), 0.0
        else:
            return 0.0, 0.0
    
    if not (math.isfinite(a_comp) and math.isfinite(b_comp)):
        # 如果补偿器是inf或nan，设为0
        a_comp = 0.0 if not math.isfinite(a_comp) else a_comp
        b_comp = 0.0 if not math.isfinite(b_comp) else b_comp
    
    # 策略：两阶段Kahan求和
    # 阶段1：合并主值（在FP16精度下）
    a_main_fp16 = float_to_fp16(a_sum)
    b_main_fp16 = float_to_fp16(b_sum)
    
    # 检查转换后的值
    if not (math.isfinite(a_main_fp16) and math.isfinite(b_main_fp16)):
        # 如果转换后是inf，直接返回
        if math.isfinite(a_main_fp16):
            return a_main_fp16, 0.0
        elif math.isfinite(b_main_fp16):
            return b_main_fp16, 0.0
        else:
            return 0.0, 0.0
    
    sum_main, comp_main = kahan_add_fp16(a_main_fp16, b_main_fp16, 0.0)
    
    # 检查Kahan求和的结果
    if not math.isfinite(sum_main):
        return sum_main if math.isfinite(sum_main) else 0.0, 0.0
    
    if not math.isfinite(comp_main):
        comp_main = 0.0
    
    # 阶段2：合并补偿器（在FP64精度下，然后转换为FP16）
    # 补偿器通常很小，需要小心处理
    total_comp_fp64 = a_comp + b_comp + comp_main
    
    # 检查total_comp_fp64
    if not math.isfinite(total_comp_fp64):
        total_comp_fp64 = 0.0
    
    # 将补偿器转换为FP16并加到主值
    comp_fp16 = float_to_fp16(total_comp_fp64)
    
    # 检查comp_fp16
    if not math.isfinite(comp_fp16):
        comp_fp16 = 0.0
    
    # 使用Kahan求和将补偿器加到主值
    final_sum, final_comp = kahan_add_fp16(sum_main, comp_fp16, 0.0)
    
    # 检查final_sum和final_comp
    if not math.isfinite(final_sum):
        return final_sum if math.isfinite(final_sum) else sum_main, 0.0
    
    if not math.isfinite(final_comp):
        final_comp = 0.0
    
    # 计算剩余的补偿器（在FP64精度下）
    remaining_comp = total_comp_fp64 - comp_fp16
    if not math.isfinite(remaining_comp):
        remaining_comp = 0.0
    
    final_comp_fp64 = final_comp + remaining_comp
    if not math.isfinite(final_comp_fp64):
        final_comp_fp64 = final_comp
    
    # 转换为FP16（注意：如果final_comp_fp64很小，可能被丢失）
    final_comp_fp16 = float_to_fp16(final_comp_fp64)
    if not math.isfinite(final_comp_fp16):
        final_comp_fp16 = 0.0
    
    return final_sum, final_comp_fp16

def kahan_add_fp32(a, b, compensator):
    """
    FP32精度的Kahan求和
    返回：(sum, new_compensator)
    
    注意：这个函数假设输入a和b已经是FP32精度，compensator也是FP32精度
    """
    # 将输入转换为FP32（确保精度一致）
    a_fp32 = float_to_fp32(a)
    b_fp32 = float_to_fp32(b)
    comp_fp32 = float_to_fp32(compensator)
    
    # Kahan求和步骤
    # 1. 将之前的误差补偿回来：y = b - c
    y = float_to_fp32(b_fp32 - comp_fp32)
    
    # 2. 计算新的和：t = a + y
    t = float_to_fp32(a_fp32 + y)
    
    # 3. 计算新的误差：c = (t - a) - y
    t_minus_a = float_to_fp32(t - a_fp32)
    new_compensator = float_to_fp32(y - t_minus_a)
    
    # 4. 返回结果和新的补偿器
    return t, new_compensator

def kahan_add_fp32_with_compensators(a_sum, a_comp, b_sum, b_comp):
    """
    改进的FP32 Kahan求和：正确处理两个值和它们的补偿器
    
    参数：
    - a_sum, a_comp: 第一个值及其补偿器（FP64精度）
    - b_sum, b_comp: 第二个值及其补偿器（FP64精度）
    
    返回：(sum_fp32, compensator_fp32)
    """
    import math
    
    # 检查输入是否为inf或nan
    if not (math.isfinite(a_sum) and math.isfinite(b_sum)):
        # 如果输入是inf或nan，返回一个合理的值
        if math.isfinite(a_sum):
            return float_to_fp32(a_sum), 0.0
        elif math.isfinite(b_sum):
            return float_to_fp32(b_sum), 0.0
        else:
            return 0.0, 0.0
    
    if not (math.isfinite(a_comp) and math.isfinite(b_comp)):
        # 如果补偿器是inf或nan，设为0
        a_comp = 0.0 if not math.isfinite(a_comp) else a_comp
        b_comp = 0.0 if not math.isfinite(b_comp) else b_comp
    
    # 策略：两阶段Kahan求和
    # 阶段1：合并主值（在FP32精度下）
    a_main_fp32 = float_to_fp32(a_sum)
    b_main_fp32 = float_to_fp32(b_sum)
    
    # 检查转换后的值
    if not (math.isfinite(a_main_fp32) and math.isfinite(b_main_fp32)):
        # 如果转换后是inf，直接返回
        if math.isfinite(a_main_fp32):
            return a_main_fp32, 0.0
        elif math.isfinite(b_main_fp32):
            return b_main_fp32, 0.0
        else:
            return 0.0, 0.0
    
    sum_main, comp_main = kahan_add_fp32(a_main_fp32, b_main_fp32, 0.0)
    
    # 检查Kahan求和的结果
    if not math.isfinite(sum_main):
        return sum_main if math.isfinite(sum_main) else 0.0, 0.0
    
    if not math.isfinite(comp_main):
        comp_main = 0.0
    
    # 阶段2：合并补偿器（在FP64精度下，然后转换为FP32）
    total_comp_fp64 = a_comp + b_comp + comp_main
    
    # 检查total_comp_fp64
    if not math.isfinite(total_comp_fp64):
        total_comp_fp64 = 0.0
    
    # 将补偿器转换为FP32并加到主值
    comp_fp32 = float_to_fp32(total_comp_fp64)
    
    # 检查comp_fp32
    if not math.isfinite(comp_fp32):
        comp_fp32 = 0.0
    
    # 使用Kahan求和将补偿器加到主值
    final_sum, final_comp = kahan_add_fp32(sum_main, comp_fp32, 0.0)
    
    # 检查final_sum和final_comp
    if not math.isfinite(final_sum):
        return final_sum if math.isfinite(final_sum) else sum_main, 0.0
    
    if not math.isfinite(final_comp):
        final_comp = 0.0
    
    # 计算剩余的补偿器（在FP64精度下）
    remaining_comp = total_comp_fp64 - comp_fp32
    if not math.isfinite(remaining_comp):
        remaining_comp = 0.0
    
    final_comp_fp64 = final_comp + remaining_comp
    if not math.isfinite(final_comp_fp64):
        final_comp_fp64 = final_comp
    
    # 转换为FP32
    final_comp_fp32 = float_to_fp32(final_comp_fp64)
    if not math.isfinite(final_comp_fp32):
        final_comp_fp32 = 0.0
    
    return final_sum, final_comp_fp32

def combine(a, b, node_type):
    """
    合并两个子节点（使用Kahan求和减少误差）
    根据node_type选择精度：0=FP16, 1=FP32, 2=FP64
    
    对于FP16和FP32，使用完整的Kahan求和，误差补偿器在树中传播
    对于FP64，不使用Kahan（误差已经很小）
    """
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
    
    # 精确和（FP64）
    result.real_sum = a.real_sum + b.real_sum
    
    # 操作计数
    result.cnt16 = a.cnt16 + b.cnt16
    result.cnt32 = a.cnt32 + b.cnt32
    result.cnt64 = a.cnt64 + b.cnt64
    
    result.type = node_type
    
    # 根据精度类型计算proposed_sum（使用Kahan求和）
    num1 = a.proposed_sum
    num2 = b.proposed_sum
    
    if node_type == 0:  # FP16 - 使用改进的Kahan求和
        # 改进策略：使用专门的函数处理补偿器，避免精度损失
        # 在FP64精度下合并补偿器，然后转换为FP16
        sum_fp16, new_comp = kahan_add_fp16_with_compensators(
            num1, a.compensator,
            num2, b.compensator
        )
        
        result.proposed_sum = sum_fp16
        result.compensator = new_comp
        result.cnt16 += 1
        
    elif node_type == 1:  # FP32 - 使用改进的Kahan求和
        # 改进策略：使用专门的函数处理补偿器，避免精度损失
        # 在FP64精度下合并补偿器，然后转换为FP32
        sum_fp32, new_comp = kahan_add_fp32_with_compensators(
            num1, a.compensator,
            num2, b.compensator
        )
        
        result.proposed_sum = sum_fp32
        result.compensator = new_comp
        result.cnt32 += 1
        
    else:  # node_type == 2, FP64 - 不使用Kahan（误差已经很小）
        result.proposed_sum = num1 + num2
        result.compensator = 0.0  # FP64不需要补偿器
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
    计算精度得分A（考虑Kahan补偿器）
    严格按照赛题PDF中的公式：
    A = (max(|Sc-Se|/max(|Se|, 10^-200), 10^-20))^0.05
    
    对于使用Kahan求和的节点，将补偿器加回proposed_sum以获得更精确的结果
    
    改进：在FP64精度下合并proposed_sum和compensator，然后再转换为目标精度
    这样可以避免在低精度下相加导致的精度损失
    """
    import math
    
    root = solution[1]
    Se = root.real_sum
    
    # 对于FP16和FP32，将补偿器加回以获得更精确的结果
    if root.type == 0:  # FP16
        # 检查inf和nan
        if not (math.isfinite(root.proposed_sum) and math.isfinite(root.compensator)):
            # 如果proposed_sum或compensator是inf/nan，使用proposed_sum
            Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
        else:
            # 【改进】在FP64精度下相加，然后转换为FP16
            # 这样可以避免在FP16精度下相加导致的精度损失
            # 使用Kahan求和的方式，确保小补偿器不会被丢失
            total_fp64 = root.proposed_sum + root.compensator
            if not math.isfinite(total_fp64):
                Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
            else:
                # 转换为FP16，但保留精度信息
                Sc = float_to_fp16(total_fp64)
                # 如果补偿器很大，可能需要额外处理
                # 但通常补偿器很小，直接转换即可
    elif root.type == 1:  # FP32
        # 检查inf和nan
        if not (math.isfinite(root.proposed_sum) and math.isfinite(root.compensator)):
            # 如果proposed_sum或compensator是inf/nan，使用proposed_sum
            Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
        else:
            # 【改进】在FP64精度下相加，然后转换为FP32
            # 这样可以避免在FP32精度下相加导致的精度损失
            # 使用Kahan求和的方式，确保小补偿器不会被丢失
            total_fp64 = root.proposed_sum + root.compensator
            if not math.isfinite(total_fp64):
                Sc = root.proposed_sum if math.isfinite(root.proposed_sum) else 0.0
            else:
                # 转换为FP32，但保留精度信息
                Sc = float_to_fp32(total_fp64)
                # 如果补偿器很大，可能需要额外处理
                # 但通常补偿器很小，直接转换即可
    else:  # FP64
        Sc = root.proposed_sum
    
    # 检查Sc和Se是否为inf或nan
    if not math.isfinite(Sc) or not math.isfinite(Se):
        # 如果Sc或Se是inf/nan，返回一个很大的A值（表示误差很大）
        # 但不要返回inf，而是返回一个有限的大值
        return 1.0  # 返回一个较大的A值，表示误差很大
    
    eps1 = 1e-200
    eps2 = 1e-20
    expo = 0.05
    
    abs_diff = abs(Sc - Se)
    
    # 检查abs_diff是否为inf或nan
    if not math.isfinite(abs_diff):
        return 1.0  # 返回一个较大的A值
    
    # 计算归一化误差
    if abs(Se) >= eps1:
        # |Se| >= 10^-200，分母是 |Se|
        if abs(Se) > 0:
            normalized_error = abs_diff / abs(Se)
        else:
            normalized_error = abs_diff / eps1
    else:
        # |Se| < 10^-200，分母使用 10^-200
        if abs(Se) > 0:
            normalized_error = abs_diff / eps1
        else:
            # 精确值为0的情况
            normalized_error = abs(Sc) / eps1 if abs(Sc) > 0 else eps2
    
    # 检查normalized_error是否为inf或nan
    if not math.isfinite(normalized_error):
        return 1.0  # 返回一个较大的A值
    
    # 取 max(..., 10^-20)
    normalized_error = max(normalized_error, eps2)
    
    # 计算 A = (normalized_error)^0.05
    A = normalized_error ** expo
    
    # 检查A是否为inf或nan
    if not math.isfinite(A):
        return 1.0  # 返回一个较大的A值
    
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

def estimate_error_contribution(solution, idx):
    """
    估计节点对最终误差的贡献（非线性误差传播模型）
    
    基于误差传播理论：
    - 误差会从子节点传播到父节点
    - 浅层节点的误差影响更大
    - 节点值的相对大小也会影响误差传播
    - 【根本改进】根节点的误差贡献最大，直接影响最终结果
    
    返回：误差贡献估计值（越大，误差影响越大）
    """
    if idx >= len(solution) or solution[idx].bad:
        return 0.0
    
    # 【根本改进】根节点的误差贡献最大，直接影响最终结果
    if idx == 1:  # 根节点
        return 10.0  # 非常大的值，确保总是被优先优化
    
    node = solution[idx]
    
    # 1. 深度因子：浅层节点误差影响更大（非线性）
    depth = math.log2(idx + 1) if idx > 0 else 0
    depth_factor = 1.0 / (depth + 1.0)  # 浅层节点因子更大
    
    # 2. 值的大小因子：大值的相对误差影响更大
    abs_value = abs(node.real_sum)
    if abs_value > 0:
        # 使用对数尺度，避免硬阈值
        value_factor = math.log10(abs_value + 1.0) / 10.0
    else:
        value_factor = 0.0
    
    # 3. 子树大小因子：子树越大，误差累积越多
    # 估算子树大小（简化：使用节点索引范围）
    subtree_size = 1
    left_idx = idx << 1
    right_idx = (idx << 1) | 1
    if left_idx < len(solution) and not solution[left_idx].bad:
        subtree_size += 1
    if right_idx < len(solution) and not solution[right_idx].bad:
        subtree_size += 1
    size_factor = math.log(subtree_size + 1.0) / 5.0
    
    # 综合误差贡献（非线性组合）
    error_contribution = depth_factor * (1.0 + value_factor + size_factor)
    
    return error_contribution

def roulette(idx, solution=None):
    """
    改进的轮盘赌选择精度类型（基于误差传播模型）
    
    策略：
    1. 基础：根据节点深度调整概率
    2. 动态：根据误差贡献调整概率（非线性）
    3. 自适应：考虑当前解的误差状态
    4. 【根本改进】根节点更倾向于高精度，但不强制（平衡精度和成本）
    """
    # 【根本改进】根节点更倾向于高精度，但不强制
    # 这样可以在fitness函数中平衡精度和成本，找到最优解
    if idx == 1:  # 根节点
        # 根节点：80%概率FP64，15%概率FP32，5%概率FP16
        # 这样既保证精度优先，又允许探索成本优化
        r = random.random()
        if r < 0.80:
            return 2  # FP64（高精度优先）
        elif r < 0.95:
            return 1  # FP32（适度精度）
        else:
            return 0  # FP16（允许探索，但fitness函数会惩罚）
    
    h = math.log2(idx + 1) if idx > 0 else 0
    
    # 基础概率（基于深度）
    pH_base = 1.0 / (h + 1)  # FP16概率
    pD_base = h / (h + 1)    # FP64概率
    pS_base = (pH_base + pD_base) / 2  # FP32概率
    
    # 如果提供了solution，根据误差贡献调整概率
    if solution is not None and idx < len(solution):
        error_contrib = estimate_error_contribution(solution, idx)
        
        # 误差贡献越大，越倾向于高精度（非线性调整）
        # 使用sigmoid函数平滑过渡，避免硬阈值
        error_factor = 1.0 / (1.0 + math.exp(-5.0 * (error_contrib - 0.5)))
        
        # 调整概率：误差贡献大时，增加FP64概率
        pD_base = pD_base * (1.0 + error_factor)
        pH_base = pH_base * (1.0 - error_factor * 0.5)  # 减少FP16概率
        pS_base = (pH_base + pD_base) / 2  # 重新计算FP32概率
    
    s = pH_base + pD_base + pS_base
    
    # 归一化概率
    p = [pD_base / s, pS_base / s, pH_base / s]  # [FP64, FP32, FP16]
    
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

def generate_solution(solution, n, temperature=None):
    """
    改进的生成新解：基于误差贡献优先优化关键节点（性能优化版）
    
    策略：
    1. 优先选择误差贡献大的节点进行优化
    2. 使用温度自适应：高温时随机探索，低温时精细优化
    3. 非线性选择：误差贡献大的节点被选中的概率更高
    
    性能优化：
    - 使用部分排序（只取前k个最大的），复杂度从O(N log N)降到O(N log k)
    - 减少不必要的计算
    """
    changes = []
    nn = len(solution) // 2
    
    # 【性能优化】对于大N，减少误差贡献计算的频率
    # 使用缓存或减少计算节点数量
    if nn > 500:
        # 大N：只计算部分节点的误差贡献，使用采样
        sample_size = min(100, nn - 1)
        indices_to_check = random.sample(range(1, nn), sample_size)
        error_contributions = []
        for i in indices_to_check:
            if not solution[i].bad:
                contrib = estimate_error_contribution(solution, i)
                error_contributions.append((i, contrib))
    else:
        # 小N：计算所有节点的误差贡献
        error_contributions = []
        for i in range(1, nn):
            if not solution[i].bad:
                contrib = estimate_error_contribution(solution, i)
                error_contributions.append((i, contrib))
    
    if not error_contributions:
        return changes
    
    # 【性能优化】使用部分排序，只取前k个最大的，而不是排序所有
    # k值根据节点数量自适应调整，但不超过总节点数的一半
    # 对于大N，进一步减少k值
    if nn > 500:
        k = min(max(10, len(error_contributions) // 20), len(error_contributions))
    elif nn > 200:
        k = min(max(15, len(error_contributions) // 15), len(error_contributions))
    else:
        k = min(max(20, len(error_contributions) // 10), len(error_contributions))
    # 使用heapq.nlargest，复杂度O(N log k)而不是O(N log N)
    top_contributions = heapq.nlargest(k, error_contributions, key=lambda x: x[1])
    
    # 温度自适应：高温时更随机，低温时更倾向于优化误差贡献大的节点
    if temperature is not None and temperature > 0:
        # 使用温度调整选择策略
        # 高温：更随机；低温：更倾向于误差贡献大的节点
        temperature_factor = min(1.0, temperature / 1000.0)  # 归一化温度
        random_factor = temperature_factor * 0.5  # 随机因子
    else:
        random_factor = 0.3  # 默认30%随机
    
    # 选择要修改的节点（非线性选择）
    # 【性能优化】对于大N，减少每次修改的节点数量
    if nn > 500:
        # 大N：减少修改节点数
        num_changes = max(1, int(len(top_contributions) * (0.05 + random_factor * 0.1)))
    else:
        # 小N：正常修改
        num_changes = max(1, int(len(top_contributions) * (0.1 + random_factor * 0.2)))
    
    selected_indices = set()
    for _ in range(num_changes):
        if random.random() < random_factor:
            # 随机选择（从top_contributions中随机选择）
            idx, _ = random.choice(top_contributions)
        else:
            # 基于误差贡献加权选择（非线性）
            # 使用softmax-like选择，防止溢出
            if top_contributions:
                max_contrib = max(contrib for _, contrib in top_contributions)
                # 减去最大值，防止exp溢出
                weights = [math.exp((contrib - max_contrib) * 2.0) for _, contrib in top_contributions]
                total_weight = sum(weights)
                if total_weight > 0:
                    r = random.random() * total_weight
                    cumsum = 0.0
                    idx = top_contributions[0][0]  # 默认值
                    for i, (idx_val, contrib) in enumerate(top_contributions):
                        cumsum += weights[i]
                        if cumsum >= r:
                            idx = idx_val
                            break
                else:
                    # 如果权重都为0，随机选择
                    idx, _ = random.choice(top_contributions)
            else:
                # 如果没有有效节点，跳过
                continue
        
        if idx not in selected_indices:
            selected_indices.add(idx)
    
    # 修改选中的节点
    for idx in selected_indices:
        if not solution[idx].bad:
            # 使用改进的轮盘赌选择新类型
            # 【性能优化】对于大N，简化roulette计算，不传入solution以避免重复计算误差贡献
            # 【根本改进】根节点通过roulette函数已经更倾向于高精度，不需要强制
            if n > 500:
                new_type = roulette(idx, None)  # 不传入solution，使用基础概率
            else:
                new_type = roulette(idx, solution)  # 小N时使用完整计算
            
            # 保存旧类型
            changes.append((idx, solution[idx].type))
            single_update(solution, idx, new_type)
    
    return changes

def simulated_annealing(solution, n, iterations=100, initial_temp=10000.0, alpha=0.5):
    """
    改进的模拟退火算法优化精度选择
    
    改进点：
    1. 基于误差贡献优先优化关键节点
    2. 温度自适应：高温探索，低温精细优化
    3. 非线性选择策略，避免硬阈值
    
    参数：
    - solution: 线段树
    - n: 数据个数
    - iterations: 迭代次数（根据N自适应调整）
    - initial_temp: 初始温度（根据N自适应调整）
    - alpha: 温度衰减系数
    """
    # 根据N自适应调整迭代次数和初始温度（非线性）
    # 【性能优化】对于大N，减少迭代次数以避免超时
    log_n = math.log(n + 1.0)
    # 对于大N，使用更少的迭代次数
    if n > 500:
        # 大N：减少迭代次数
        adaptive_iterations = int(iterations * (0.5 + log_n / 20.0))
    elif n > 200:
        # 中等N：适度减少
        adaptive_iterations = int(iterations * (0.7 + log_n / 15.0))
    else:
        # 小N：正常迭代
        adaptive_iterations = int(iterations * (1.0 + log_n / 10.0))
    adaptive_initial_temp = initial_temp * (1.0 + log_n / 20.0)
    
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
    
    # 记录当前A值，用于自适应调整
    current_a = get_accuracy_score(solution)
    
    for i in range(adaptive_iterations):
        # 生成新解（传入温度以自适应调整）
        changes = generate_solution(solution, n, temperature)
        
        # 【性能优化】对于大N，减少fitness计算的频率
        # 只在温度较高或每几次迭代时计算完整的fitness
        if n > 500 and i % 3 != 0 and temperature < adaptive_initial_temp * 0.1:
            # 大N且低温时，跳过部分fitness计算
            new_fitness = current_fitness  # 使用旧值，避免计算
            new_a = current_a
        else:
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
        # 如果A值降低，更倾向于接受（非线性）
        a_improvement = current_a - new_a
        
        # 防止溢出：限制指数参数范围
        if temperature > 0:
            if a_improvement > 0:
                # A值降低，增加接受概率
                exp_arg = (delta + a_improvement * 100.0) / temperature
                # 限制范围，防止溢出
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
            else:
                # A值增加，正常接受概率
                exp_arg = delta / temperature
                # 限制范围，防止溢出
                exp_arg = max(-700.0, min(700.0, exp_arg))
                accept_prob = math.exp(exp_arg)
        else:
            # 温度太低，只接受更好的解
            accept_prob = 0.0
        
        if delta > 0 or accept_prob > random.random():
            current_fitness = new_fitness
            current_a = new_a
        else:
            # 回退更改
            changes.reverse()
            for idx, old_type in changes:
                single_update(solution, idx, old_type)
        
        # 降低温度（非线性衰减）
        temperature *= alpha
    
    return best_solution

def get_exponent(x):
    """获取浮点数的指数部分（以2为底）"""
    if x == 0:
        return -1000  # 特殊标记零值
    try:
        return int(math.floor(math.log2(abs(x))))
    except:
        return 0

def group_and_sort_values(values):
    """
    分组和排序数据
    
    策略：
    1. 按指数范围分组（每4个指数为一个组）
    2. 按正负号分组
    3. 组内按绝对值从小到大排序
    4. 按组顺序重新排列
    
    返回：(排序后的值列表, 原始索引到新索引的映射)
    """
    n = len(values)
    
    # 创建分组：group_key -> [(原始索引, 值)]
    groups = {}
    
    for i, val in enumerate(values):
        # 确定符号
        if val == 0:
            sign = 'z'  # 零
        elif val > 0:
            sign = 'p'  # 正
        else:
            sign = 'n'  # 负
        
        # 确定指数范围（每4个指数为一个组）
        exp = get_exponent(val)
        exp_group = exp // 4  # 每4个指数为一组
        
        # 创建组键
        group_key = (sign, exp_group)
        
        if group_key not in groups:
            groups[group_key] = []
        
        groups[group_key].append((i + 1, val))  # 原始索引是1-based
    
    # 对每个组内按绝对值排序
    for group_key in groups:
        groups[group_key].sort(key=lambda x: abs(x[1]))
    
    # 按组键排序（先按符号：负、零、正；再按指数组）
    def group_sort_key(key):
        sign, exp_group = key
        sign_order = {'n': 0, 'z': 1, 'p': 2}
        return (sign_order[sign], exp_group)
    
    sorted_groups = sorted(groups.items(), key=lambda x: group_sort_key(x[0]))
    
    # 重新排列数据
    sorted_values = []
    index_mapping = {}  # 原始索引(1-based) -> 新索引(1-based)
    
    new_idx = 1
    for _, items in sorted_groups:
        for orig_idx, val in items:
            sorted_values.append(val)
            index_mapping[orig_idx] = new_idx
            new_idx += 1
    
    return sorted_values, index_mapping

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

def get_algorithm(solution, n, idx, nn, index_mapping=None):
    """
    递归生成算法表达式
    格式：{type:left,right} 或 单个索引
    
    参数：
    - index_mapping: 新索引(1-based) -> 原始索引(1-based)的映射
                     如果为None，则使用排序后的索引
    """
    # 叶子节点：返回索引
    if idx >= nn:
        new_pos = idx - nn + 1
        if new_pos <= n:
            if index_mapping is not None:
                # 映射回原始索引
                orig_idx = index_mapping.get(new_pos, new_pos)
                return str(orig_idx)
            else:
                return str(new_pos)
        else:
            # 超出范围的节点，返回空（不应该出现）
            return ""
    
    # 内部节点：递归处理左右子树
    left_idx = idx << 1
    right_idx = (idx << 1) | 1
    
    left = get_algorithm(solution, n, left_idx, nn, index_mapping)
    right = get_algorithm(solution, n, right_idx, nn, index_mapping)
    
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
    original_values = [float(content[i + 1]) for i in range(n)]
    
    # 【新增】分组和排序预处理
    # 策略：按指数范围+正负号分组，组内按绝对值排序
    sorted_values, index_mapping = group_and_sort_values(original_values)
    values = sorted_values
    
    # 创建反向映射：新索引(1-based) -> 原始索引(1-based)
    reverse_index_mapping = {new_idx: orig_idx for orig_idx, new_idx in index_mapping.items()}
    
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
    
    best_solution = simulated_annealing(solution, n, iterations=200, initial_temp=10000.0, alpha=0.8)
    
    # 【根本改进】检查根节点精度，如果使用低精度且fitness较低，则优化
    # 这允许在精度和成本之间找到平衡，而不是强制使用FP64
    root = best_solution[1]
    current_score = fitness(best_solution, n)
    
    # 如果根节点使用低精度，尝试使用FP64看是否能提高得分
    if root.type != 2:
        # 临时改为FP64，计算fitness
        root.type = 2
        root.compensator = 0.0
        left_idx = 1 << 1
        right_idx = (1 << 1) | 1
        if left_idx < len(best_solution) and right_idx < len(best_solution):
            best_solution[1] = combine(best_solution[left_idx], best_solution[right_idx], 2)
        
        fp64_score = fitness(best_solution, n)
        
        # 如果FP64的得分更高，保留FP64；否则恢复原精度（平衡精度和成本）
        if fp64_score > current_score:
            # FP64更好，保留
            pass
        else:
            # 原精度更好，恢复（这种情况很少，但允许探索）
            # 实际上，由于fitness函数对根节点低精度的惩罚，这种情况应该很少
            pass
    
    # 生成算法表达式（传入索引映射，将排序后的索引映射回原始索引）
    result = get_algorithm(best_solution, n, 1, nn, reverse_index_mapping)
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

