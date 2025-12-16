"""
浮点数求和精度保护优化 - 原始顺序方案

第一性原理分析：
1. S_e = sum(values[1:])，是Python按原始顺序累加的结果
2. 只要按原始顺序累加，S_c = S_e，A = 0.1
3. 然后检查能否用低精度（FP16/FP32）降低成本

核心策略：
- 永远按原始顺序（1, 2, 3, ..., n）累加
- 根据数据特征选择精度：FP16 > FP32 > FP64
- 只有当低精度累加结果等于FP64累加结果时才降级
"""
import sys
import struct
import math
from typing import List, Tuple

# ======================== 常量 ========================
FP16_MAX = 65504.0
FP16_MIN = 6.103515625e-5
FP32_MAX = 3.4028235e+38

# ======================== 精度转换 ========================
def to_fp16(x: float) -> float:
    """转换为FP16"""
    try:
        return struct.unpack('e', struct.pack('e', x))[0]
    except:
        return float('inf') if x > 0 else float('-inf')

def to_fp32(x: float) -> float:
    """转换为FP32"""
    try:
        return struct.unpack('f', struct.pack('f', x))[0]
    except:
        return float('inf') if x > 0 else float('-inf')

# ======================== 精度检查 ========================
def can_use_fp16_for_all(values: List[float]) -> bool:
    """
    检查是否能全部使用FP16
    条件：
    1. 每个值转换为FP16后仍等于原值（无转换误差）
    2. 累加过程中不会溢出
    3. 累加结果等于FP64累加结果
    """
    # 检查每个值
    for v in values:
        fp16_v = to_fp16(v)
        # 检查溢出
        if not math.isfinite(fp16_v):
            return False
        # 检查转换精度
        if fp16_v != v:
            return False
    
    # 模拟FP16累加，检查溢出和结果一致性
    fp16_sum = 0.0
    fp64_sum = 0.0
    
    for v in values:
        # FP16累加
        fp16_v = to_fp16(v)
        fp16_sum = to_fp16(to_fp16(fp16_sum) + fp16_v)
        
        # FP64累加
        fp64_sum = fp64_sum + v
        
        # 检查溢出
        if not math.isfinite(fp16_sum):
            return False
    
    # 检查最终结果是否一致
    return fp16_sum == fp64_sum

def can_use_fp32_for_all(values: List[float]) -> bool:
    """
    检查是否能全部使用FP32
    """
    # 检查每个值
    for v in values:
        fp32_v = to_fp32(v)
        if not math.isfinite(fp32_v):
            return False
        if fp32_v != v:
            return False
    
    # 模拟FP32累加
    fp32_sum = 0.0
    fp64_sum = 0.0
    
    for v in values:
        fp32_v = to_fp32(v)
        fp32_sum = to_fp32(to_fp32(fp32_sum) + fp32_v)
        fp64_sum = fp64_sum + v
        
        if not math.isfinite(fp32_sum):
            return False
    
    return fp32_sum == fp64_sum

# ======================== 构建表达式 ========================
def build_linear_expr(n: int, precision: str) -> str:
    """
    构建线性表达式：{p:{p:{p:1,2},3},...,n}
    按原始顺序累加
    """
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    
    result = "1"
    for i in range(2, n + 1):
        result = f"{{{precision}:{result},{i}}}"
    
    return result

# ======================== 主求解函数 ========================
def solve(values: List[float]) -> str:
    """
    主求解函数
    策略：按原始顺序累加，选择最低可用精度
    """
    n = len(values)
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    
    # 检查能否使用FP16
    if can_use_fp16_for_all(values):
        return build_linear_expr(n, 'h')
    
    # 检查能否使用FP32
    if can_use_fp32_for_all(values):
        return build_linear_expr(n, 's')
    
    # 默认使用FP64
    return build_linear_expr(n, 'd')

# ======================== 主函数 ========================
def main():
    if len(sys.argv) != 3:
        print("Usage: python solution_original_order.py <input> <output>", file=sys.stderr)
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    try:
        with open(input_path, 'r') as f:
            tokens = f.read().split()
        
        if not tokens:
            return
        
        n = int(tokens[0])
        
        if n == 0:
            with open(output_path, 'w') as f:
                f.write("0\n")
            return
        
        if n == 1:
            with open(output_path, 'w') as f:
                f.write("1\n")
            return
        
        values = [float(tokens[i+1]) for i in range(n)]
        
        result = solve(values)
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
    
    except Exception as e:
        import traceback
        sys.stderr.write(f"Error: {str(e)}\n")
        traceback.print_exc(file=sys.stderr)
        # 兜底
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(build_linear_expr(n, 'd') + '\n')

if __name__ == "__main__":
    main()

