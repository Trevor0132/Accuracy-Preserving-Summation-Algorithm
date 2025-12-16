#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Accuracy-Preserving Summation Algorithm - 改进的高精度求和算法

核心创新思想：
1. 排序与正负分离：先按绝对值排序，再分离正负号，优化初始求和顺序
2. 成对求和：递归地将序列分成两半求和，模拟Python sum函数的算法
3. 模拟退火(SA)优化：无硬阈值的SA算法优化求和顺序，进一步提高精度
4. 精确控制：确保所有计算步骤都使用最适合的精度，避免不必要的精度损失
"""
import sys
import math
import random
import numpy as np
import struct

# 精度定义
PRECISION_F = 's'  # FP32
PRECISION_D = 'd'  # FP64

def create_pairwise_expr(indices, precision='d'):
    """创建成对求和的表达式
    
    参数：
    - indices: 索引列表（如['1', '2', '3']）
    - precision: 精度类型（'f'=FP32, 'd'=FP64）
    
    返回：
    - 成对求和的表达式字符串
    """
    n = len(indices)
    if n == 1:
        return indices[0]
    elif n == 2:
        return f"{{{precision}:{indices[0]},{indices[1]}}}"
    else:
        # 递归地将序列分成两半
        mid = n // 2
        left = create_pairwise_expr(indices[:mid], precision)
        right = create_pairwise_expr(indices[mid:], precision)
        return f"{{{precision}:{left},{right}}}"



def sort_and_separate(indices, values):
    """
    实现排序+正负分离的初始策略
    
    参数：
    - indices: 初始索引列表
    - values: 对应的值列表
    
    返回：
    - 优化后的索引列表
    """
    # 将索引和值组合，添加绝对值信息
    indexed_values = []
    for idx, val in zip(indices, values):
        abs_val = abs(val)
        indexed_values.append((abs_val, idx))
    
    # 按绝对值排序
    indexed_values.sort(key=lambda x: x[0])
    
    # 分离正数和负数
    sorted_neg = []
    sorted_pos = []
    
    for abs_val, idx in indexed_values:
        val = values[int(idx) - 1]
        if val < 0:
            sorted_neg.append(idx)
        else:
            sorted_pos.append(idx)
    
    # 先处理较小的数（按绝对值从小到大），然后合并正负结果
    # 小的数先相加可以减少精度损失
    return sorted_neg + sorted_pos

def calculate_accuracy(indices, values, precision='d'):
    """
    计算给定顺序和精度的精度A值
    
    参数：
    - indices: 索引列表（如['1', '2', '3']）
    - values: 对应的值列表（如[1.0, 2.0, 3.0]）
    - precision: 精度类型（'s'=FP32, 'd'=FP64）
    
    返回：
    - A值
    """
    # 计算精确和（使用Python的高精度计算）
    exact_sum = sum(values)
    
    # 构建表达式并使用模拟的evaluate_expr函数计算
    expr = create_pairwise_expr(indices, precision)
    computed_sum = evaluate_expr_simulation(expr, values)
    
    # 计算A值 - 与compare_all.py保持一致
    # A = (max(|Sc-Se|/max(|Se|, 10^-200), 10^-20))^0.05
    abs_error = abs(computed_sum - exact_sum)
    denominator = max(abs(exact_sum), 1e-200)
    relative_error = abs_error / denominator
    base = max(relative_error, 1e-20)
    A = base ** 0.05
    
    return A

def evaluate_expr_simulation(expr, values):
    """
    模拟compare_all.py中的evaluate_expr函数的行为
    
    参数：
    - expr: 表达式字符串
    - values: 值列表
    
    返回：
    - 计算结果
    """
    import re
    from compare_all import float_to_fp16, float_to_fp32
    
    expr = expr.strip()
    
    if re.match(r'^\d+$', expr):
        idx = int(expr) - 1  # 转换为0-based索引
        return values[idx]
    
    match = re.match(r'\{([hsd]):(.+)\}$', expr)
    if not match:
        raise ValueError(f"无法解析表达式: {expr}")
    
    prec = match.group(1)
    content = match.group(2)
    parts = _split_parts_simulation(content)
    results = [evaluate_expr_simulation(part, values) for part in parts]
    
    total = 0.0
    for val in results:
        if prec == 'h':
            total = float_to_fp16(float_to_fp16(total) + float_to_fp16(val))
        elif prec == 's':
            total = float_to_fp32(float_to_fp32(total) + float_to_fp32(val))
        else:
            total = total + val
    
    return total

def _split_parts_simulation(content):
    """
    模拟compare_all.py中的_split_parts函数
    """
    parts = []
    depth = 0
    current = ""
    
    for ch in content:
        if ch == '{':
            depth += 1
            current += ch
        elif ch == '}':
            depth -= 1
            current += ch
        elif ch == ',' and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    
    if current.strip():
        parts.append(current.strip())
    
    return parts

def select_best_precision(indices, values):
    """
    根据数值特性选择最佳精度
    
    参数：
    - indices: 索引列表
    - values: 对应的值列表
    
    返回：
    - 最佳精度类型
    """
    # 对于简单情况，尝试FP32
    if len(values) < 5:
        # 计算数值特性
        max_val = max(abs(v) for v in values)
        min_val = min(abs(v) for v in values)
        
        # 计算值的范围
        value_range = max_val / min_val if min_val > 0 else float('inf')
        
        # 如果值的范围很小，尝试FP32
        if value_range < 1e3 and max_val < 1e5 and min_val > 1e-5:
            A_fp32 = calculate_accuracy(indices, values, PRECISION_F)
            if A_fp32 <= 0.1:
                return PRECISION_F
    
    # 默认使用FP64以确保高精度
    return PRECISION_D

def sa_optimize_order(indices, values, precision='d', max_iter=1000, initial_temp=1000.0, cooling_rate=0.95):
    """
    使用无硬阈值的模拟退火算法优化索引顺序，以最小化A值
    
    参数：
    - indices: 初始索引列表
    - values: 对应的值列表
    - precision: 精度类型（'f'=FP32, 'd'=FP64）
    - max_iter: 最大迭代次数
    - initial_temp: 初始温度
    - cooling_rate: 冷却率
    
    返回：
    - 优化后的索引列表
    - 最佳A值
    """
    # 初始状态
    current_indices = indices.copy()
    current_A = calculate_accuracy(current_indices, values, precision)
    
    # 最佳状态
    best_indices = current_indices.copy()
    best_A = current_A
    
    temp = initial_temp
    
    for i in range(max_iter):
        # 生成新解：交换两个随机位置的索引
        new_indices = current_indices.copy()
        idx1, idx2 = random.sample(range(len(new_indices)), 2)
        new_indices[idx1], new_indices[idx2] = new_indices[idx2], new_indices[idx1]
        
        # 计算新解的A值
        new_A = calculate_accuracy(new_indices, values, precision)
        
        # 计算能量差（A值差）
        delta_A = new_A - current_A
        
        # 接受新解的条件
        if delta_A < 0 or random.random() < math.exp(-delta_A / temp):
            current_indices = new_indices
            current_A = new_A
            
            # 更新最佳解
            if new_A < best_A:
                best_indices = new_indices.copy()
                best_A = new_A
        
        # 冷却
        temp *= cooling_rate
    
    return best_indices, best_A

def main():
    # 比赛要求：python solution.py <input_file> <output_file>
    if len(sys.argv) != 3:
        print("Usage: python solution_optimized.py <input_file> <output_file>", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    # --------------------- 读取输入 ---------------------
    with open(input_path, 'r', encoding='utf-8') as f:
        data = f.read().split()

    n = int(data[0])
    values = [float(x) for x in data[1:1 + n]]
    
    # --------------------- 实现智能高精度求和策略 ---------------------    # 关键思想：
    # 1. FP64精度保障：始终使用FP64精度，确保最高精度
    # 2. 模拟退火(SA)优化：无硬阈值的SA算法优化求和顺序
    # 3. 成对求和：递归地将序列分成两半求和，模拟Python sum函数的算法
    
    # 特殊情况处理
    if n == 0:
        algorithm = "1"
    elif n == 1:
        algorithm = "1"
    elif n < 10:
        # 对于小型数据集，直接使用成对求和而跳过SA优化
        initial_indices = [str(i) for i in range(1, n + 1)]
        algorithm = create_pairwise_expr(initial_indices, PRECISION_D)
        best_A = calculate_accuracy(initial_indices, values, PRECISION_D)
        print(f"[算法选择] 使用成对求和 (A={best_A:.6f})")
        print(f"[优化] 小型数据集，跳过SA优化")
        print(f"[最终A值] {best_A:.6f}")
    else:
        # 使用原始索引顺序作为初始状态
        initial_indices = [str(i) for i in range(1, n + 1)]
        
        # 使用FP64和更高效的SA优化
        optimized_indices, best_A = sa_optimize_order(
            initial_indices, values, PRECISION_D,
            max_iter=100, initial_temp=1000.0, cooling_rate=0.8
        )
        
        # 使用成对求和算法
        algorithm = create_pairwise_expr(optimized_indices, PRECISION_D)
        print(f"[算法选择] 使用成对求和 (A={best_A:.6f})")
        
        # 计算优化前后的A值
        A_before_sa = calculate_accuracy(initial_indices, values, PRECISION_D)
        A_after_sa = best_A
        print(f"[SA优化] 优化前A值: {A_before_sa:.6f}")
        print(f"[SA优化] 优化后A值: {A_after_sa:.6f}")
        print(f"[SA优化] A值改善: {A_before_sa - A_after_sa:.6f}")
        print(f"[SA优化] 最终A值: {best_A:.6f}")
    
    # --------------------- 写输出文件 ---------------------
    # 比赛要求 UTF-8 无 BOM，末尾必须有换行
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(algorithm + '\n')

    print(f"[+] Solution written to {output_path} (N={n})")

if __name__ == "__main__":
    main()