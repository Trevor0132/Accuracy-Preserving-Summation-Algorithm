"""
分析case 25的动态范围问题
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

print("Case 25 动态范围分析:")
print("="*80)

max_val = max(abs(v) for v in values)
min_val = min(abs(v) for v in values if abs(v) > 0)
dynamic_range = max_val / min_val

print(f"最大值: {max_val:.15f}")
print(f"最小值: {min_val:.15f}")
print(f"动态范围 (max/min): {dynamic_range:.2e}")

# FP16的有效位数是11位（约3.3个十进制位）
# 如果动态范围 > 10^3，大数和小数相加时，小数可能被舍入
fp16_effective_digits = 11  # FP16有11位有效数字（二进制）
fp16_decimal_digits = fp16_effective_digits * 0.301  # 约3.3位十进制有效数字

print(f"\nFP16有效位数: {fp16_effective_digits}位（二进制）≈ {fp16_decimal_digits:.1f}位（十进制）")

# 检查：如果动态范围太大，求和时精度会损失
print(f"\n动态范围检查:")
print(f"  范围: {dynamic_range:.2e}")
print(f"  10^3 = {10**3:.0f}")
print(f"  10^4 = {10**4:.0f}")

if dynamic_range > 10**3:
    print(f"  ⚠️  动态范围 > 10^3，求和时可能精度损失")
    print(f"     原因：大数({max_val})和小数({min_val})相加时，")
    print(f"           小数可能被FP16的精度限制舍入")

# 模拟求和过程，找出精度损失的步骤
print("\n" + "="*80)
print("逐步求和分析（找出精度损失的步骤）:")
print("="*80)

fp64_sum = 0.0
fp16_sum = 0.0
for i, v in enumerate(values):
    fp64_sum += v
    fp16_v = float_to_fp16(v)
    fp16_sum = float_to_fp16(fp16_sum + fp16_v)
    
    # 检查这一步是否有精度损失
    fp64_step = fp64_sum
    fp16_step = fp16_sum
    
    if abs(fp64_step) > 0:
        step_error = abs(fp64_step - fp16_step) / abs(fp64_step)
        if step_error > 1e-6 or (i < 10) or (i >= len(values) - 5):
            print(f"  [{i+1:2d}] + {v:15.9f} (FP16: {fp16_v:15.9f})")
            print(f"      FP64累积: {fp64_step:15.9f}")
            print(f"      FP16累积: {fp16_step:15.9f}")
            if step_error > 1e-6:
                print(f"      ⚠️  误差: {step_error:.2e}")

print(f"\n最终:")
print(f"  FP64总和: {fp64_sum:.15f}")
print(f"  FP16总和: {fp16_sum:.15f}")
if abs(fp64_sum) > 0:
    final_error = abs(fp64_sum - fp16_sum) / abs(fp64_sum)
    print(f"  相对误差: {final_error:.2e}")

# 对比08.txt（成功的case）
print("\n" + "="*80)
print("对比08.txt（成功的case）:")
print("="*80)

with open('cases/08.txt', 'r') as f:
    content08 = f.read().split()
values08 = [float(x) for x in content08[1:]]

max_val08 = max(abs(v) for v in values08)
min_val08 = min(abs(v) for v in values08 if abs(v) > 0)
dynamic_range08 = max_val08 / min_val08

print(f"08.txt:")
print(f"  最大值: {max_val08:.15f}")
print(f"  最小值: {min_val08:.15f}")
print(f"  动态范围: {dynamic_range08:.2e}")

print(f"\n25.txt vs 08.txt:")
print(f"  动态范围比: {dynamic_range / dynamic_range08:.2e}x")
print(f"  结论: 25.txt的动态范围远大于08.txt，导致精度损失")

