"""
测试用例生成器
生成各种类型的测试用例用于测试和优化
"""
import random
import math

def generate_case(n, case_type, output_file):
    """生成测试用例"""
    values = []
    
    if case_type == "fp16_safe_small":
        # FP16安全的小数值（N=10-20）
        values = [random.uniform(1.0, 1000.0) for _ in range(n)]
        
    elif case_type == "fp16_safe_large":
        # FP16安全的大数值（N=100-1000000）
        # 对于大N，使用更高效的生成方式
        if n > 100000:
            try:
                import numpy as np
                np.random.seed(42)
                values = np.random.uniform(100.0, 10000.0, n).tolist()
            except ImportError:
                batch_size = 10000
                values = []
                for i in range(0, n, batch_size):
                    batch = [random.uniform(100.0, 10000.0) for _ in range(min(batch_size, n - i))]
                    values.extend(batch)
        else:
            values = [random.uniform(100.0, 10000.0) for _ in range(n)]
        
    elif case_type == "fp16_overflow":
        # FP16溢出（超过65500）
        values = [random.uniform(70000.0, 100000.0) for _ in range(n)]
        
    elif case_type == "fp16_underflow":
        # FP16下溢（小于1e-4）
        values = [random.uniform(1e-5, 1e-4) for _ in range(n)]
        
    elif case_type == "mixed_sign":
        # 正负混合
        if n > 100000:
            try:
                import numpy as np
                np.random.seed(42)
                values = np.random.uniform(-1000.0, 1000.0, n).tolist()
            except ImportError:
                batch_size = 10000
                values = []
                for i in range(0, n, batch_size):
                    batch = [random.uniform(-1000.0, 1000.0) for _ in range(min(batch_size, n - i))]
                    values.extend(batch)
        else:
            values = [random.uniform(-1000.0, 1000.0) for _ in range(n)]
        
    elif case_type == "cancellation":
        # 大数抵消（正负数接近，容易抵消误差）
        base = random.uniform(10000.0, 50000.0)
        if n > 100000:
            try:
                import numpy as np
                np.random.seed(42)
                offsets = np.random.uniform(-100.0, 100.0, n).tolist()
                values = [base + offsets[i] if i % 2 == 0 else -base + offsets[i] for i in range(n)]
            except ImportError:
                values = []
                for i in range(n):
                    offset = random.uniform(-100.0, 100.0)
                    values.append(base + offset if i % 2 == 0 else -base + offset)
        else:
            values = [base + random.uniform(-100.0, 100.0) if i % 2 == 0 
                     else -base + random.uniform(-100.0, 100.0) 
                     for i in range(n)]
        
    elif case_type == "powers_of_2":
        # 2的幂次（精确表示）
        values = [2.0 ** random.randint(-10, 10) for _ in range(n)]
        
    elif case_type == "fp16_perfect_small_range":
        # FP16完美case：小范围2的幂次（类似case 8）
        # 动态范围小，都是2的幂次，FP16精确表示
        # 使用小范围的2的幂次（-8到-2，即0.00390625到0.25）
        power_range = list(range(-8, -1))  # -8到-2
        values = [2.0 ** random.choice(power_range) for _ in range(n)]
        
    elif case_type == "fp16_perfect_medium_range":
        # FP16完美case：中等范围2的幂次（类似case 9）
        # 动态范围中等，都是2的幂次，FP16精确表示
        # 使用中等范围的2的幂次（0到9，即1到512）
        power_range = list(range(0, 10))  # 0到9
        values = [2.0 ** random.choice(power_range) for _ in range(n)]
        
    elif case_type == "fp16_perfect_mixed_powers":
        # FP16完美case：混合2的幂次（小范围混合）
        # 动态范围小，都是2的幂次，FP16精确表示
        # 混合使用小范围的2的幂次
        if n <= 20:
            # 小N：使用更小的幂次范围
            power_range = list(range(-6, 2))  # -6到1，即0.015625到2
        else:
            # 大N：使用稍大的幂次范围
            power_range = list(range(-4, 4))  # -4到3，即0.0625到8
        values = [2.0 ** random.choice(power_range) for _ in range(n)]
        
    elif case_type == "small_range":
        # 小范围数值（相近数值，测试精度）
        center = random.uniform(1.0, 100.0)
        values = [center + random.uniform(-0.1, 0.1) for _ in range(n)]
        
    elif case_type == "large_range":
        # 大范围数值（数量级差异大）
        values = [10.0 ** random.uniform(-5, 5) for _ in range(n)]
        
    elif case_type == "integers":
        # 整数（精确表示）
        values = [float(random.randint(1, 10000)) for _ in range(n)]
        
    elif case_type == "extreme":
        # 极端值（接近FP64边界）
        values = [random.uniform(1e200, 1e300) for _ in range(n)]
        
    elif case_type == "near_fp16_max":
        # 接近FP16最大值
        values = [random.uniform(60000.0, 65000.0) for _ in range(n)]
        
    elif case_type == "near_fp16_min":
        # 接近FP16最小值
        values = [random.uniform(1e-4, 1e-3) for _ in range(n)]
        
    elif case_type == "sparse_large":
        # 稀疏大数（大部分小，少数大）
        values = []
        for i in range(n):
            if i % 10 == 0:
                values.append(random.uniform(50000.0, 60000.0))
            else:
                values.append(random.uniform(1.0, 100.0))
                
    elif case_type == "sparse_small":
        # 稀疏小数（大部分大，少数小）
        values = []
        for i in range(n):
            if i % 10 == 0:
                values.append(random.uniform(1e-5, 1e-4))
            else:
                values.append(random.uniform(100.0, 1000.0))
                
    elif case_type == "alternating":
        # 交替正负
        values = [random.uniform(100.0, 1000.0) * (1 if i % 2 == 0 else -1) for i in range(n)]
        
    elif case_type == "mostly_positive":
        # 大部分正数
        values = [random.uniform(-10.0, 1000.0) for _ in range(n)]
        
    elif case_type == "mostly_negative":
        # 大部分负数
        values = [random.uniform(-1000.0, 10.0) for _ in range(n)]
        
    elif case_type == "exponential_growth":
        # 指数增长
        values = [10.0 ** (i * 0.1) for i in range(n)]
        
    elif case_type == "exponential_decay":
        # 指数衰减
        values = [10.0 ** (-i * 0.1) for i in range(n)]
        
    elif case_type == "harmonic":
        # 调和级数
        values = [1.0 / (i + 1) for i in range(n)]
        
    elif case_type == "fibonacci_like":
        # 类斐波那契（增长）
        values = []
        a, b = 1.0, 1.0
        for i in range(n):
            values.append(float(a))
            a, b = b, a + b
            if a > 1e10:
                a, b = 1.0, 1.0
                
    elif case_type == "constant":
        # 常数（测试边界）
        val = random.uniform(1.0, 1000.0)
        values = [val] * n
        
    elif case_type == "two_values":
        # 只有两个不同值
        v1 = random.uniform(1.0, 100.0)
        v2 = random.uniform(100.0, 1000.0)
        values = [v1 if i % 2 == 0 else v2 for i in range(n)]
        
    elif case_type == "precision_test":
        # 精度测试（非常接近的值）
        base = random.uniform(1000.0, 10000.0)
        values = [base + random.uniform(-0.0001, 0.0001) for _ in range(n)]
        
    elif case_type == "mixed_precision":
        # 混合精度范围
        if n > 100000:
            try:
                import numpy as np
                np.random.seed(42)
                values = []
                for i in range(n):
                    if i % 3 == 0:
                        values.append(random.uniform(1e-3, 1e-2))
                    elif i % 3 == 1:
                        values.append(random.uniform(1.0, 100.0))
                    else:
                        values.append(random.uniform(10000.0, 50000.0))
            except ImportError:
                values = []
                for i in range(n):
                    if i % 3 == 0:
                        values.append(random.uniform(1e-3, 1e-2))
                    elif i % 3 == 1:
                        values.append(random.uniform(1.0, 100.0))
                    else:
                        values.append(random.uniform(10000.0, 50000.0))
        else:
            values = []
            for i in range(n):
                if i % 3 == 0:
                    values.append(random.uniform(1e-3, 1e-2))
                elif i % 3 == 1:
                    values.append(random.uniform(1.0, 100.0))
                else:
                    values.append(random.uniform(10000.0, 50000.0))
                
    elif case_type == "zero_mixed":
        # 包含零的混合
        values = []
        for i in range(n):
            if i % 5 == 0:
                values.append(0.0)
            else:
                values.append(random.uniform(-1000.0, 1000.0))
                
    elif case_type == "very_small_n":
        # 非常小的N（边界测试）
        values = [random.uniform(1.0, 100.0) for _ in range(n)]
        
    elif case_type == "very_large_n":
        # 非常大的N（性能测试）
        # 对于大N，使用更高效的生成方式
        if n > 100000:
            # 使用numpy加速（如果可用）或批量生成
            try:
                import numpy as np
                np.random.seed(42)
                values = np.random.uniform(1.0, 1000.0, n).tolist()
            except ImportError:
                # 批量生成以提高效率
                batch_size = 10000
                values = []
                for i in range(0, n, batch_size):
                    batch = [random.uniform(1.0, 1000.0) for _ in range(min(batch_size, n - i))]
                    values.extend(batch)
        else:
            values = [random.uniform(1.0, 1000.0) for _ in range(n)]
        
    else:
        # 默认：随机
        values = [random.uniform(-10000.0, 10000.0) for _ in range(n)]
    
    # 写入文件（优化大文件写入）
    with open(output_file, 'w') as f:
        f.write(f"{n}")
        if n > 100000:
            # 对于大N，批量写入以提高效率
            batch_size = 10000
            for i in range(0, len(values), batch_size):
                batch = values[i:i+batch_size]
                f.write(" " + " ".join(f"{v:.15e}" for v in batch))
        else:
            for v in values:
                f.write(f" {v:.15e}")
        f.write("\n")
    
    print(f"Generated: {output_file} (N={n}, type={case_type})")

def main():
    import sys
    
    # 设置随机种子
    random.seed(42)
    
    cases_dir = "cases"
    
    # 生成各种类型的测试用例
    # 精简策略：减少大N case，增加类似case 8和case 9的FP16完美case
    test_cases = [
        # (N, type, filename)
        # 01-10: 基础测试用例（保留）
        # 11-30: 基础测试用例（精简）
        (5, "fp16_safe_small", "11.txt"),
        (15, "fp16_safe_small", "12.txt"),
        (20, "fp16_safe_small", "13.txt"),
        (50, "fp16_safe_large", "14.txt"),
        (200, "fp16_safe_large", "15.txt"),
        (500, "fp16_safe_large", "16.txt"),
        (1000, "fp16_safe_large", "17.txt"),
        (10, "fp16_overflow", "18.txt"),
        (50, "fp16_overflow", "19.txt"),
        (20, "fp16_underflow", "20.txt"),
        (30, "mixed_sign", "21.txt"),
        (100, "mixed_sign", "22.txt"),
        (50, "cancellation", "23.txt"),
        (100, "cancellation", "24.txt"),
        (25, "powers_of_2", "25.txt"),
        (40, "small_range", "26.txt"),
        (60, "large_range", "27.txt"),
        (35, "integers", "28.txt"),
        (80, "integers", "29.txt"),
        (10, "extreme", "30.txt"),
        
        # 31-50: 边界和特殊场景 + 新增FP16完美case（类似case 8和9）
        (8, "very_small_n", "31.txt"),
        (12, "very_small_n", "32.txt"),
        (16, "very_small_n", "33.txt"),
        (24, "very_small_n", "34.txt"),
        (32, "very_small_n", "35.txt"),
        (48, "very_small_n", "36.txt"),
        (64, "very_small_n", "37.txt"),
        (65, "fp16_safe_large", "38.txt"),
        (66, "fp16_safe_large", "39.txt"),
        (128, "fp16_safe_large", "40.txt"),
        (256, "fp16_safe_large", "41.txt"),
        (512, "fp16_safe_large", "42.txt"),
        (750, "fp16_safe_large", "43.txt"),
        # 精简：删除1500和2000的case
        (25, "near_fp16_max", "46.txt"),
        (50, "near_fp16_max", "47.txt"),
        (30, "near_fp16_min", "48.txt"),
        (60, "near_fp16_min", "49.txt"),
        (40, "sparse_large", "50.txt"),
        
        # 51-70: 数据分布测试 + 新增FP16完美case
        (100, "sparse_large", "51.txt"),
        (80, "sparse_small", "52.txt"),
        (150, "sparse_small", "53.txt"),
        (45, "alternating", "54.txt"),
        (90, "alternating", "55.txt"),
        (70, "mostly_positive", "56.txt"),
        (140, "mostly_positive", "57.txt"),
        (55, "mostly_negative", "58.txt"),
        (110, "mostly_negative", "59.txt"),
        (35, "zero_mixed", "60.txt"),
        
        # 61-70: 数学序列和特殊模式（精简）
        (20, "exponential_growth", "61.txt"),
        (40, "exponential_growth", "62.txt"),
        (30, "exponential_decay", "63.txt"),
        (50, "exponential_decay", "64.txt"),
        (25, "harmonic", "65.txt"),
        (50, "harmonic", "66.txt"),
        (30, "fibonacci_like", "67.txt"),
        (20, "constant", "68.txt"),
        (40, "two_values", "69.txt"),
        (60, "precision_test", "70.txt"),
        
        # 71-80: 混合和复杂场景 + 新增FP16完美case（类似case 8和9）
        (100, "mixed_precision", "71.txt"),
        (200, "mixed_precision", "72.txt"),
        (85, "cancellation", "73.txt"),
        (120, "mixed_sign", "74.txt"),
        (180, "fp16_safe_large", "75.txt"),
        
        # 新增：类似case 8的FP16完美case（小范围2的幂次）
        (12, "fp16_perfect_small_range", "76.txt"),
        (18, "fp16_perfect_small_range", "77.txt"),
        (22, "fp16_perfect_small_range", "78.txt"),
        (28, "fp16_perfect_small_range", "79.txt"),
        (35, "fp16_perfect_small_range", "80.txt"),
        
        # 81-90: 新增类似case 9的FP16完美case（中等范围2的幂次）
        (75, "fp16_perfect_medium_range", "81.txt"),
        (85, "fp16_perfect_medium_range", "82.txt"),
        (95, "fp16_perfect_medium_range", "83.txt"),
        (110, "fp16_perfect_medium_range", "84.txt"),
        (130, "fp16_perfect_medium_range", "85.txt"),
        (150, "fp16_perfect_medium_range", "86.txt"),
        (170, "fp16_perfect_medium_range", "87.txt"),
        (190, "fp16_perfect_medium_range", "88.txt"),
        (220, "fp16_perfect_medium_range", "89.txt"),
        (250, "fp16_perfect_medium_range", "90.txt"),
        
        # 91-100: 新增混合FP16完美case + 保留少量大N case
        (15, "fp16_perfect_mixed_powers", "91.txt"),
        (25, "fp16_perfect_mixed_powers", "92.txt"),
        (45, "fp16_perfect_mixed_powers", "93.txt"),
        (65, "fp16_perfect_mixed_powers", "94.txt"),
        (90, "fp16_perfect_mixed_powers", "95.txt"),
        (120, "fp16_perfect_mixed_powers", "96.txt"),
        (160, "fp16_perfect_mixed_powers", "97.txt"),
        (200, "fp16_perfect_mixed_powers", "98.txt"),
        # 保留少量大N case用于性能测试
        (5000, "fp16_safe_large", "99.txt"),
        (10000, "fp16_safe_large", "100.txt"),
    ]
    
    for n, case_type, filename in test_cases:
        output_path = f"{cases_dir}/{filename}"
        generate_case(n, case_type, output_path)
    
    print(f"\nGenerated {len(test_cases)} test cases in {cases_dir}/")
    print(f"N range: 5 to {max(n for n, _, _ in test_cases)}")

if __name__ == "__main__":
    main()

