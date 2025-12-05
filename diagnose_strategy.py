"""
诊断工具：分析solution.py的检测策略
帮助找出哪些case应该用FP16但没有用，哪些不应该用但用了
"""
import sys
import os
from solution import (
    check_global_fp16_safe, 
    check_block_summation_safe,
    choose_precision_for_block,
    FP16_MAX, FP16_MIN, FP32_MAX,
    float_to_fp16, float_to_fp32
)

def analyze_case(input_path):
    """分析单个测试用例"""
    with open(input_path, 'r') as f:
        data = f.read().split()
    
    n = int(data[0])
    values = []
    for i in range(n):
        values.append((str(i + 1), float(data[i + 1])))
    
    print("=" * 80)
    print(f"分析测试用例: {input_path}")
    print(f"N = {n}")
    print("=" * 80)
    
    # 数据统计
    all_values = [v for _, v in values]
    max_val = max(all_values, key=abs)
    non_zero_vals = [abs(v) for v in all_values if abs(v) > 0]
    min_val = min(non_zero_vals) if non_zero_vals else 0.0
    pos_sum = sum(v for v in all_values if v > 0)
    neg_sum = sum(v for v in all_values if v < 0)
    abs_sum = sum(abs(v) for v in all_values)
    total_sum = sum(all_values)
    
    print(f"\n数据统计:")
    print(f"  最大值: {max_val:.6e} (abs: {abs(max_val):.6e})")
    print(f"  最小值: {min_val:.6e}")
    print(f"  正数和: {pos_sum:.6e}")
    print(f"  负数和: {neg_sum:.6e}")
    print(f"  绝对值和: {abs_sum:.6e}")
    print(f"  总和: {total_sum:.6e}")
    
    # 全局FP16安全检查
    print(f"\n全局FP16安全检查:")
    print(f"  FP16_MAX = {FP16_MAX:.6e}")
    print(f"  FP16_MIN = {FP16_MIN:.6e}")
    
    is_safe = check_global_fp16_safe(values)
    print(f"  结果: {'✓ 安全' if is_safe else '✗ 不安全'}")
    
    # 详细检查每一项
    max_abs = max(abs(v) for _, v in values)
    if max_abs > FP16_MAX:
        print(f"    ✗ 最大值 {max_abs:.6e} > FP16_MAX")
    else:
        print(f"    ✓ 最大值 OK")
    
    if abs_sum > FP16_MAX:
        print(f"    ✗ 绝对值和 {abs_sum:.6e} > FP16_MAX")
    else:
        print(f"    ✓ 绝对值和 OK")
    
    max_possible_sum = max(pos_sum, abs(neg_sum))
    if max_possible_sum > FP16_MAX:
        print(f"    ✗ 最大可能和 {max_possible_sum:.6e} > FP16_MAX")
    else:
        print(f"    ✓ 最大可能和 OK")
    
    if min_val > 0 and min_val < FP16_MIN:
        print(f"    ✗ 最小值 {min_val:.6e} < FP16_MIN")
    elif min_val > 0:
        print(f"    ✓ 最小值 OK")
    
    # 估算分层后的情况
    B1 = 16
    num_blocks = (n + B1 - 1) // B1
    if num_blocks > 1:
        avg_block_sum = max_possible_sum / num_blocks
        print(f"\n分层估算:")
        print(f"  块数: {num_blocks}")
        print(f"  平均块和: {avg_block_sum:.6e}")
        if avg_block_sum > FP16_MAX * 0.9:
            print(f"    ⚠️  平均块和接近FP16_MAX，可能不安全")
        else:
            print(f"    ✓ 平均块和安全")
    
    # 检查几个典型块
    print(f"\n典型块检查（前3个块）:")
    for i in range(0, min(3 * B1, n), B1):
        chunk = values[i:min(i + B1, n)]
        chunk_values = [x[1] for x in chunk]
        block_sum = sum(chunk_values)
        max_chunk = max(abs(v) for v in chunk_values)
        
        print(f"  块 {i//B1 + 1}: {len(chunk)} 个元素")
        print(f"    最大值: {max_chunk:.6e}")
        print(f"    块和: {block_sum:.6e}")
        
        # 检查块内求和过程
        safe_h = check_block_summation_safe(chunk, 'h')
        safe_s = check_block_summation_safe(chunk, 's')
        precision = choose_precision_for_block(chunk)
        
        print(f"    FP16安全: {'✓' if safe_h else '✗'}")
        print(f"    FP32安全: {'✓' if safe_s else '✗'}")
        print(f"    选择精度: {precision}")
    
    # 建议
    print(f"\n建议:")
    if n <= 256:
        print(f"  小N策略: 使用FP64（保底47.14）")
    elif is_safe:
        print(f"  大N且数据安全: 可以使用FP16分层（目标81.64）")
    else:
        print(f"  大N但数据不安全: 使用FP64（保底47.14）")
    
    print("=" * 80)
    print()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("使用方法: python diagnose_strategy.py <case_file> [case_file2 ...]")
        print("示例: python diagnose_strategy.py cases/08.txt cases/09.txt")
        sys.exit(1)
    
    for case_file in sys.argv[1:]:
        if os.path.exists(case_file):
            analyze_case(case_file)
        else:
            print(f"错误: 文件不存在: {case_file}")

