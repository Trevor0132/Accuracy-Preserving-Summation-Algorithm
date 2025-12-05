"""
分析case 25的数据特征，找出精度损失的原因
"""
import struct

def float_to_fp16(x):
    """将双精度转换为半精度"""
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

# 读取case 25的数据
with open('cases/25.txt', 'r') as f:
    content = f.read().split()

n = int(content[0])
values = [float(x) for x in content[1:]]

print(f"Case 25: N = {n}")
print(f"数据: {values[:10]}...")  # 显示前10个
print()

# 分析每个值的FP16转换误差
print("="*80)
print("单值FP16转换误差分析:")
print("="*80)
max_rel_error = 0.0
errors = []
for i, v in enumerate(values):
    fp16_v = float_to_fp16(v)
    if abs(v) > 0:
        rel_error = abs(v - fp16_v) / abs(v)
        errors.append((i, v, fp16_v, rel_error))
        max_rel_error = max(max_rel_error, rel_error)
        if rel_error > 1e-6:  # 显示有显著误差的
            print(f"  [{i+1}] {v:.15f} → {fp16_v:.15f}, 相对误差: {rel_error:.2e}")

print(f"\n最大单值相对误差: {max_rel_error:.2e}")

# 检查简单数值比例
print("\n" + "="*80)
print("简单数值检查:")
print("="*80)
simple_count = 0
for i, v in enumerate(values):
    is_simple = False
    reason = ""
    if v == 0:
        is_simple = True
        reason = "零"
    elif abs(v) == abs(int(v)):
        is_simple = True
        reason = "整数"
    else:
        # 检查是否是2的幂次
        for power in range(1, 30):
            test_val = v * (2 ** power)
            if abs(test_val - round(test_val)) < 1e-10:
                is_simple = True
                reason = f"2的幂次(×2^{power})"
                break
    
    if is_simple:
        simple_count += 1
    else:
        print(f"  [{i+1}] {v:.15f} - 非简单数值")

simple_ratio = simple_count / len(values)
print(f"\n简单数值比例: {simple_ratio:.2%} ({simple_count}/{len(values)})")

# 模拟FP16求和过程
print("\n" + "="*80)
print("FP16求和过程模拟:")
print("="*80)
fp64_sum = sum(values)
print(f"FP64总和: {fp64_sum:.15f}")

fp16_sum = 0.0
for i, v in enumerate(values):
    fp16_v = float_to_fp16(v)
    fp16_sum = float_to_fp16(fp16_sum + fp16_v)
    if i < 5 or i >= len(values) - 2:  # 显示前5个和后2个
        print(f"  [{i+1}] + {fp16_v:.15f} = {fp16_sum:.15f}")

print(f"FP16总和: {fp16_sum:.15f}")
if abs(fp64_sum) > 0:
    fp16_rel_error = abs(fp64_sum - fp16_sum) / abs(fp64_sum)
    print(f"FP16相对误差: {fp16_rel_error:.2e}")

# 检查我们的检测函数会如何判断
print("\n" + "="*80)
print("检测函数判断:")
print("="*80)

# 检查最大单值转换误差
max_single_error = 0.0
for v in values:
    if abs(v) > 0:
        fp16_v = float_to_fp16(v)
        error = abs(v - fp16_v)
        if abs(v) > 0:
            rel_error = error / abs(v)
            max_single_error = max(max_single_error, rel_error)

print(f"最大单值转换误差: {max_single_error:.2e}")
print(f"阈值检查 (> 1e-5): {'✗ 超过阈值' if max_single_error > 1e-5 else '✓ 通过'}")

print(f"简单数值比例: {simple_ratio:.2%}")
print(f"阈值检查 (< 50%): {'✗ 低于阈值' if simple_ratio < 0.5 else '✓ 通过'}")

print("\n结论:")
if max_single_error > 1e-5 or simple_ratio < 0.5:
    print("  应该被检测为不安全，使用FP64")
else:
    print("  通过了检测，但实际精度损失严重")
    print("  需要更严格的检测条件")

