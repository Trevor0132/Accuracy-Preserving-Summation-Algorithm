"""
分析04.txt和08.txt的数据特征差异，找出能预测精度损失的指标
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
    print("1. 基本统计:")
    print(f"   总和: {sum(values):.15f}")
    print(f"   最大值: {max(values):.15f}")
    print(f"   最小值: {min(values):.15f}")
    print(f"   平均值: {sum(values)/len(values):.15f}")
    
    # 2. FP16转换精度损失
    print("\n2. FP16转换精度损失:")
    fp16_values = [float_to_fp16(v) for v in values]
    max_relative_error = 0.0
    total_relative_error = 0.0
    for i, (orig, fp16) in enumerate(zip(values, fp16_values)):
        if abs(orig) > 0:
            rel_error = abs(orig - fp16) / abs(orig)
            max_relative_error = max(max_relative_error, rel_error)
            total_relative_error += rel_error
            if rel_error > 1e-6:  # 只显示有显著误差的
                print(f"   [{i+1}] {orig:.15f} → {fp16:.15f}, 相对误差: {rel_error:.2e}")
    
    print(f"   最大相对误差: {max_relative_error:.2e}")
    print(f"   平均相对误差: {total_relative_error/len(values):.2e}")
    
    # 3. 数值特征
    print("\n3. 数值特征:")
    # 检查是否为2的幂次
    is_power_of_2 = True
    for v in values:
        if v > 0:
            # 检查是否是2的幂次（1/2^n形式）
            # 对于小数，检查乘以2的幂次后是否为整数
            found = False
            for n in range(1, 100):
                if abs(v * (2**n) - round(v * (2**n))) < 1e-10:
                    found = True
                    break
            if not found:
                is_power_of_2 = False
                break
    
    print(f"   是否为2的幂次: {is_power_of_2}")
    
    # 检查数值范围
    print(f"   数值范围: [{min(values):.15f}, {max(values):.15f}]")
    
    # 检查数值的二进制表示精度
    print("\n4. 二进制表示精度:")
    for i, v in enumerate(values[:5]):  # 只显示前5个
        fp16_v = float_to_fp16(v)
        fp32_v = struct.unpack('f', struct.pack('f', v))[0]
        orig_v = v
        print(f"   [{i+1}] {v:.15f}")
        print(f"       FP64: {orig_v:.15f}")
        print(f"       FP32: {fp32_v:.15f}, 误差: {abs(orig_v - fp32_v):.2e}")
        print(f"       FP16: {fp16_v:.15f}, 误差: {abs(orig_v - fp16_v):.2e}")
    
    # 5. 求和过程模拟
    print("\n5. 求和过程模拟:")
    # FP64求和（参考）
    fp64_sum = sum(values)
    print(f"   FP64总和: {fp64_sum:.15f}")
    
    # FP16求和
    fp16_sum = 0.0
    for v in values:
        fp16_v = float_to_fp16(v)
        fp16_sum = float_to_fp16(fp16_sum + fp16_v)
    print(f"   FP16总和: {fp16_sum:.15f}")
    if abs(fp64_sum) > 0:
        fp16_rel_error = abs(fp64_sum - fp16_sum) / abs(fp64_sum)
        print(f"   FP16相对误差: {fp16_rel_error:.2e}")
    
    # 6. 关键指标
    print("\n6. 关键指标（用于预测精度损失）:")
    # 指标1: 最大单值转换误差
    max_single_error = max(abs(v - float_to_fp16(v)) for v in values)
    print(f"   最大单值转换误差: {max_single_error:.2e}")
    
    # 指标2: 总和转换误差
    sum_error = abs(sum(values) - float_to_fp16(sum(values)))
    print(f"   总和转换误差: {sum_error:.2e}")
    
    # 指标3: 数值的"复杂度"（小数位数）
    decimal_places = []
    for v in values:
        s = f"{v:.15f}".rstrip('0')
        if '.' in s:
            decimal_places.append(len(s.split('.')[1]))
        else:
            decimal_places.append(0)
    avg_decimal_places = sum(decimal_places) / len(decimal_places)
    print(f"   平均小数位数: {avg_decimal_places:.2f}")
    
    # 指标4: 是否为"简单"数值（2的幂次、整数等）
    simple_count = 0
    for v in values:
        if v == 0 or v == int(v) or abs(v * 2**20 - round(v * 2**20)) < 1e-10:
            simple_count += 1
    simple_ratio = simple_count / len(values)
    print(f"   简单数值比例: {simple_ratio:.2%}")

if __name__ == "__main__":
    analyze_case("cases/25.txt")

