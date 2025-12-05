"""
分析case 96, 97, 98的数据特征，找出为什么solution.py没有正确识别
"""
import struct

def float_to_fp16(x):
    """将双精度转换为半精度"""
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

def analyze_case(filename):
    """分析测试用例的数据特征"""
    with open(filename, 'r') as f:
        content = f.read().split()
    
    n = int(content[0])
    values = [float(x) for x in content[1:]]
    
    print(f"\n{'='*80}")
    print(f"分析: {filename}")
    print(f"N = {n}")
    print(f"{'='*80}\n")
    
    # 1. 基本统计
    max_val = max(abs(v) for v in values)
    min_val = min(abs(v) for v in values if abs(v) > 0)
    dynamic_range = max_val / min_val
    
    print("1. 基本统计:")
    print(f"   最大值: {max_val:.15f}")
    print(f"   最小值: {min_val:.15f}")
    print(f"   动态范围: {dynamic_range:.2f}")
    print(f"   总和: {sum(values):.15f}")
    
    # 2. FP16转换精度损失
    print("\n2. FP16转换精度损失:")
    max_single_error = 0.0
    for v in values:
        if abs(v) > 0:
            fp16_v = float_to_fp16(v)
            rel_error = abs(v - fp16_v) / abs(v)
            max_single_error = max(max_single_error, rel_error)
    
    print(f"   最大单值相对误差: {max_single_error:.2e}")
    
    # 3. 简单数值比例
    print("\n3. 简单数值检查:")
    simple_count = 0
    for v in values:
        is_simple = False
        if v == 0:
            is_simple = True
        elif abs(v) == abs(int(v)):
            is_simple = True  # 整数
        else:
            # 检查是否是2的幂次（包括正负幂次）
            # 对于小数，检查乘以2的幂次后是否为整数
            # 对于大于1的数，检查除以2的幂次后是否为整数
            for power in range(-30, 31):
                if power == 0:
                    continue
                if power > 0:
                    test_val = v * (2 ** power)
                else:
                    test_val = v / (2 ** abs(power))
                if abs(test_val - round(test_val)) < 1e-10:
                    is_simple = True
                    break
        
        if is_simple:
            simple_count += 1
        else:
            print(f"   非简单数值: {v:.15f}")
    
    simple_ratio = simple_count / len(values)
    print(f"   简单数值比例: {simple_ratio:.2%} ({simple_count}/{len(values)})")
    
    # 4. 检测函数判断
    print("\n4. 检测函数判断:")
    print(f"   最大单值转换误差: {max_single_error:.2e}")
    print(f"   阈值检查 (> 1e-5): {'✗ 超过阈值' if max_single_error > 1e-5 else '✓ 通过'}")
    
    print(f"   简单数值比例: {simple_ratio:.2%}")
    print(f"   阈值检查 (< 50%): {'✗ 低于阈值' if simple_ratio < 0.5 else '✓ 通过'}")
    
    print(f"   动态范围: {dynamic_range:.2f}")
    print(f"   阈值检查 (> 1000): {'✗ 超过阈值' if dynamic_range > 1000.0 else '✓ 通过'}")
    
    # 5. 模拟FP16求和过程
    print("\n5. FP16求和过程模拟:")
    fp64_sum = sum(values)
    fp16_sum = 0.0
    for v in values:
        fp16_v = float_to_fp16(v)
        fp16_sum = float_to_fp16(fp16_sum + fp16_v)
    
    print(f"   FP64总和: {fp64_sum:.15f}")
    print(f"   FP16总和: {fp16_sum:.15f}")
    if abs(fp64_sum) > 0:
        fp16_rel_error = abs(fp64_sum - fp16_sum) / abs(fp64_sum)
        print(f"   FP16相对误差: {fp16_rel_error:.2e}")
    
    # 6. 结论
    print("\n6. 结论:")
    should_use_fp16 = (max_single_error <= 1e-5 and simple_ratio >= 0.5 and dynamic_range <= 1000.0)
    print(f"   应该使用FP16: {should_use_fp16}")
    if not should_use_fp16:
        print("   原因:")
        if max_single_error > 1e-5:
            print(f"     - 最大单值转换误差过大: {max_single_error:.2e} > 1e-5")
        if simple_ratio < 0.5:
            print(f"     - 简单数值比例过低: {simple_ratio:.2%} < 50%")
        if dynamic_range > 1000.0:
            print(f"     - 动态范围过大: {dynamic_range:.2f} > 1000")

# 分析三个case
for case_file in ['cases/96.txt', 'cases/97.txt', 'cases/98.txt']:
    analyze_case(case_file)

