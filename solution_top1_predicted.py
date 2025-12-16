"""
第一名策略预测 V4 - 混合精度树结构（简化版）

核心策略：
1. 使用多层精度策略：底层使用FP16/FP32，顶层使用FP32/FP64
2. 尝试所有可能的switch_level，选择得分最高的
3. 对于每个case，暴力搜索所有配置找最优解

关键洞察：
- 混合精度可以在保持精度的同时大幅降低成本
- h+s@6 对于整数数据可以达到81.38分（比纯FP64的47.14高74%）
"""
import sys
import struct
import math
from decimal import Decimal, getcontext

# 设置高精度Decimal
getcontext().prec = 100

# 精度权重
WEIGHT = {'h': 1, 's': 2, 'd': 4}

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

def compute_exact_sum(str_values):
    """使用Decimal计算精确和"""
    total = Decimal(0)
    for s in str_values:
        total += Decimal(s)
    return float(total)

def compute_score(sc, se, w, n):
    """计算得分"""
    if not math.isfinite(sc):
        return 0.0
    
    eps2 = 1e-20
    abs_diff = abs(sc - se)
    denom = max(abs(se), 1e-200)
    normalized_error = max(abs_diff / denom, eps2)
    
    A = normalized_error ** 0.05
    A = max(0.1, A)
    
    P = 0  # 保持顺序访问
    C = (w + P) / (n - 1) if n > 1 else w
    D = 10.0 / math.sqrt(C + 0.5)
    
    return D / A

def add_with_precision(a, b, prec):
    """使用指定精度进行加法"""
    if prec == 'h':
        return float_to_fp16(float_to_fp16(a) + float_to_fp16(b))
    elif prec == 's':
        return float_to_fp32(float_to_fp32(a) + float_to_fp32(b))
    else:
        return a + b

def pairwise_reduce(values, prec):
    """使用指定精度进行pairwise reduce"""
    arr = list(values)
    while len(arr) > 1:
        next_arr = []
        for i in range(0, len(arr), 2):
            if i + 1 < len(arr):
                next_arr.append(add_with_precision(arr[i], arr[i + 1], prec))
            else:
                next_arr.append(arr[i])
        arr = next_arr
    return arr[0] if arr else 0.0

def mixed_reduce(values, bottom_prec, top_prec, switch_level):
    """
    混合精度reduce
    前switch_level层使用bottom_prec，之后使用top_prec
    返回：(结果值, 总成本)
    """
    arr = list(values)
    total_cost = 0
    level = 0
    
    while len(arr) > 1:
        next_arr = []
        prec = bottom_prec if level < switch_level else top_prec
        
        for i in range(0, len(arr), 2):
            if i + 1 < len(arr):
                next_arr.append(add_with_precision(arr[i], arr[i + 1], prec))
                total_cost += WEIGHT[prec]
            else:
                next_arr.append(arr[i])
        arr = next_arr
        level += 1
    
    return arr[0] if arr else 0.0, total_cost

def build_expr_tree(indices, precs_per_level):
    """
    根据每层的精度构建表达式树
    precs_per_level: 从底层到顶层的精度列表
    """
    # 初始化叶子节点为字符串
    nodes = [str(idx) for idx in indices]
    
    level = 0
    while len(nodes) > 1:
        next_nodes = []
        prec = precs_per_level[level] if level < len(precs_per_level) else 'd'
        
        for i in range(0, len(nodes), 2):
            if i + 1 < len(nodes):
                expr = f"{{{prec}:{nodes[i]},{nodes[i + 1]}}}"
                next_nodes.append(expr)
            else:
                next_nodes.append(nodes[i])
        
        nodes = next_nodes
        level += 1
    
    return nodes[0] if nodes else "0"

def find_best_configuration(values, indices, str_values, n):
    """
    尝试所有精度配置，选择最佳方案
    返回：(最佳得分, 最佳表达式)
    """
    exact_sum = compute_exact_sum(str_values)
    
    if n == 0:
        return 0, "0"
    if n == 1:
        return 100.0, str(indices[0])
    
    max_levels = math.ceil(math.log2(n))
    best_score = -1
    best_precs = ['d'] * max_levels  # 默认全FP64
    
    # 尝试不同的配置
    # 配置类型: (底层精度, 顶层精度)
    configs = [
        ('h', 'h'),  # 全FP16
        ('s', 's'),  # 全FP32
        ('d', 'd'),  # 全FP64
        ('h', 'd'),  # 底层FP16 + 顶层FP64
        ('h', 's'),  # 底层FP16 + 顶层FP32
        ('s', 'd'),  # 底层FP32 + 顶层FP64
    ]
    
    for bottom_prec, top_prec in configs:
        # 对于非统一精度，尝试所有可能的switch点
        if bottom_prec == top_prec:
            # 统一精度
            sc, w = mixed_reduce(values, bottom_prec, top_prec, max_levels + 1)
            if math.isfinite(sc):
                score = compute_score(sc, exact_sum, w, n)
                if score > best_score:
                    best_score = score
                    best_precs = [bottom_prec] * max_levels
        else:
            # 混合精度 - 尝试所有switch点
            for switch in range(1, max_levels + 2):
                sc, w = mixed_reduce(values, bottom_prec, top_prec, switch)
                if math.isfinite(sc):
                    score = compute_score(sc, exact_sum, w, n)
                    if score > best_score:
                        best_score = score
                        # 记录每层的精度（确保列表长度正确）
                        best_precs = []
                        actual_levels = max_levels
                        for level in range(actual_levels):
                            if level < switch:
                                best_precs.append(bottom_prec)
                            else:
                                best_precs.append(top_prec)
    
    # 构建表达式
    best_expr = build_expr_tree(indices, best_precs)
    
    return best_score, best_expr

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
    
    str_values = content[1:n+1]
    values = [float(x) for x in str_values]
    indices = list(range(1, n + 1))
    
    # 找最佳配置
    best_score, best_expr = find_best_configuration(values, indices, str_values, n)
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(best_expr + '\n')

if __name__ == "__main__":
    solve()
