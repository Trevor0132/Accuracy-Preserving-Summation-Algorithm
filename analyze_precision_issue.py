"""
分析97.txt和98.txt的精度损失问题
对比96.txt（成功）和97.txt、98.txt（失败）的差异
"""
import struct

def float_to_fp16(x):
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except:
        return float('inf') if x > 0 else float('-inf')

def simulate_fp16_sum_sorted(values):
    """模拟FP16求和过程（全局排序后）"""
    # 按绝对值排序
    sorted_values = sorted(values, key=lambda x: abs(x))
    
    fp64_sum = sum(values)
    fp16_sum = 0.0
    
    for v in sorted_values:
        fp16_v = float_to_fp16(v)
        fp16_sum = float_to_fp16(fp16_sum + fp16_v)
    
    return fp64_sum, fp16_sum

def analyze_case(filename):
    with open(filename, 'r') as f:
        content = f.read().split()
    
    n = int(content[0])
    values = [float(x) for x in content[1:]]
    
    print(f"\n{'='*80}")
    print(f"分析: {filename}, N = {n}")
    print(f"{'='*80}\n")
    
    # 1. 基本统计
    max_val = max(abs(v) for v in values)
    min_val = min(abs(v) for v in values if abs(v) > 0)
    dynamic_range = max_val / min_val
    total_sum = sum(values)
    
    print("1. 基本统计:")
    print(f"   最大值: {max_val}")
    print(f"   最小值: {min_val}")
    print(f"   动态范围: {dynamic_range:.2f}")
    print(f"   总和: {total_sum:.15f}")
    
    # 2. 模拟FP16求和（全局排序）
    fp64_sum, fp16_sum = simulate_fp16_sum_sorted(values)
    rel_error = abs(fp64_sum - fp16_sum) / abs(fp64_sum) if abs(fp64_sum) > 0 else 0
    
    print(f"\n2. FP16求和模拟（全局排序）:")
    print(f"   FP64总和: {fp64_sum:.15f}")
    print(f"   FP16总和: {fp16_sum:.15f}")
    print(f"   相对误差: {rel_error:.2e}")
    
    # 3. 分析误差来源
    print(f"\n3. 误差分析:")
    # 检查是否有大数吃小数的问题
    sorted_values = sorted(values, key=lambda x: abs(x))
    print(f"   排序后前5个值: {[f'{v:.6f}' for v in sorted_values[:5]]}")
    print(f"   排序后后5个值: {[f'{v:.6f}' for v in sorted_values[-5:]]}")
    
    # 模拟逐步求和，找出误差累积的关键步骤
    fp16_sum_step = 0.0
    max_step_error = 0.0
    error_steps = []
    for i, v in enumerate(sorted_values):
        fp16_v = float_to_fp16(v)
        old_sum = fp16_sum_step
        fp16_sum_step = float_to_fp16(fp16_sum_step + fp16_v)
        
        # 计算这一步的误差
        fp64_partial = sum(sorted_values[:i+1])
        if abs(fp64_partial) > 0:
            step_error = abs(fp64_partial - fp16_sum_step) / abs(fp64_partial)
            if step_error > max_step_error:
                max_step_error = step_error
            if step_error > 1e-4 or (i < 10) or (i >= len(sorted_values) - 10):
                error_steps.append((i, v, fp16_v, old_sum, fp16_sum_step, fp64_partial, step_error))
    
    print(f"   最大单步误差: {max_step_error:.2e}")
    print(f"   关键误差步骤（前5个和后5个）:")
    for step in error_steps[:5] + error_steps[-5:]:
        i, v, fp16_v, old_sum, new_sum, fp64_partial, step_error = step
        print(f"      [{i+1}] + {v:.6f} (FP16: {fp16_v:.6f})")
        print(f"          FP64累积: {fp64_partial:.6f}, FP16累积: {new_sum:.6f}, 误差: {step_error:.2e}")

# 分析三个case
for case_file in ['cases/96.txt', 'cases/97.txt', 'cases/98.txt']:
    analyze_case(case_file)

