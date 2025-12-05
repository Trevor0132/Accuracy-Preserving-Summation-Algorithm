"""
分析case 8和case 9的特征，用于生成类似case
"""
import struct

def float_to_fp16(x):
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except:
        return float('inf') if x > 0 else float('-inf')

def analyze_case(filename):
    with open(filename, 'r') as f:
        content = f.read().split()
    
    n = int(content[0])
    values = [float(x) for x in content[1:]]
    
    print(f"\n{'='*80}")
    print(f"分析: {filename}")
    print(f"{'='*80}")
    print(f"N = {n}")
    print(f"数据: {values[:15]}...")
    
    # 特征分析
    max_val = max(abs(v) for v in values)
    min_val = min(abs(v) for v in values if abs(v) > 0)
    dynamic_range = max_val / min_val
    
    print(f"\n特征:")
    print(f"  最大值: {max_val}")
    print(f"  最小值: {min_val}")
    print(f"  动态范围: {dynamic_range:.2f}")
    
    # 检查是否都是2的幂次
    powers_of_2 = []
    for v in values:
        if v == 0:
            powers_of_2.append(0)
        else:
            # 检查是否是2的幂次
            found = False
            for exp in range(-20, 20):
                test = 2.0 ** exp
                if abs(v - test) < 1e-10:
                    powers_of_2.append(exp)
                    found = True
                    break
            if not found:
                powers_of_2.append(None)
    
    unique_powers = sorted(set(p for p in powers_of_2 if p is not None))
    print(f"  2的幂次范围: {min(unique_powers)} 到 {max(unique_powers)}")
    print(f"  唯一值数量: {len(set(values))}")
    print(f"  唯一值: {sorted(set(values))[:10]}")
    
    # FP16转换测试
    fp16_errors = [abs(v - float_to_fp16(v)) for v in values]
    max_error = max(fp16_errors)
    print(f"  最大FP16转换误差: {max_error:.2e}")

analyze_case('cases/08.txt')
analyze_case('cases/09.txt')

