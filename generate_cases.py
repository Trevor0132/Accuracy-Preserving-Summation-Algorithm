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
    
    elif case_type == "poor_fp16_large_range":
        # 数据特征较差：大动态范围（>1000），导致FP16精度损失
        # 生成大动态范围的数值，导致FP16无法使用
        values = [10.0 ** random.uniform(-3, 4) for _ in range(n)]  # 10^-3 到 10^4
    
    elif case_type == "poor_fp16_non_simple":
        # 数据特征较差：非简单数值（非整数、非2的幂次），单值转换误差大
        # 生成随机小数，导致单值转换误差 > 1e-5
        values = [random.uniform(1.0, 1000.0) + random.uniform(0.0001, 0.9999) for _ in range(n)]
    
    elif case_type == "poor_fp16_low_simple_ratio":
        # 数据特征较差：简单数值比例低（<50%）
        # 大部分是非简单数值
        values = []
        for i in range(n):
            if i % 5 == 0:  # 只有20%是简单数值
                values.append(float(random.randint(1, 100)))
            else:
                values.append(random.uniform(1.0, 1000.0) + random.uniform(0.0001, 0.9999))
    
    elif case_type == "precision_loss_high_error":
        # 精度损失：即使使用FP64，也会因为计算顺序导致精度损失
        # 生成会导致累积误差的数值
        base = random.uniform(1000.0, 10000.0)
        values = [base + random.uniform(-0.1, 0.1) for _ in range(n)]
    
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
    
    elif case_type == "high_penalty_alternating":
        # 高P case：交替访问远距离索引
        # 通过将数据分成两部分，使得线段树左右子树索引范围差距大
        # 例如：前半部分索引1-50，后半部分索引51-100，但访问顺序会跳跃
        # 策略：生成两组数据，一组在开头，一组在中间，使得访问时跳跃大
        values = []
        mid = n // 2
        # 前半部分：小值
        for i in range(mid):
            values.append(random.uniform(1.0, 100.0))
        # 后半部分：大值（索引差距大）
        for i in range(mid, n):
            values.append(random.uniform(1000.0, 10000.0))
    
    elif case_type == "high_penalty_split":
        # 高P case：数据分成两部分，索引范围差距大
        # 前半部分索引1-n/2，后半部分索引n/2+1-n
        # 在线段树中，如果左右子树分别覆盖这两部分，访问顺序会产生大跳跃
        values = []
        split = n // 3
        # 第一部分：索引1到split
        for i in range(split):
            values.append(random.uniform(1.0, 100.0))
        # 第二部分：索引split+1到n（与第一部分差距大）
        for i in range(split, n):
            values.append(random.uniform(100.0, 1000.0))
    
    elif case_type == "high_penalty_scattered":
        # 高P case：数据分散，索引不连续
        # 通过特定的数据分布，使得访问顺序产生大跳跃
        # 策略：将数据分成多个块，块之间索引差距大
        values = []
        block_size = max(8, n // 8)  # 每个块的大小
        num_blocks = (n + block_size - 1) // block_size
        
        for block_idx in range(num_blocks):
            start = block_idx * block_size
            end = min(start + block_size, n)
            # 每个块使用不同的数值范围，使得访问时产生跳跃
            base_value = (block_idx % 4) * 1000.0  # 不同块使用不同基础值
            for i in range(start, end):
                values.append(base_value + random.uniform(1.0, 100.0))
    
    elif case_type == "high_penalty_extreme_split":
        # 高P case：极端分割，前半部分和后半部分索引差距极大
        # 例如：前半部分索引1-10，后半部分索引11-100
        # 在线段树中，如果左右子树分别覆盖这两部分，会产生极大的跳跃
        values = []
        split = n // 4  # 更小的前半部分
        # 前半部分：小值
        for i in range(split):
            values.append(random.uniform(1.0, 50.0))
        # 后半部分：大值（索引差距大）
        for i in range(split, n):
            values.append(random.uniform(5000.0, 10000.0))
    
    elif case_type == "high_penalty_reverse_order":
        # 高P case：数据顺序与访问顺序相反
        # 通过特定的数据分布，使得线段树的访问顺序产生大跳跃
        # 策略：数据按某种模式排列，但线段树的访问顺序会相反
        values = []
        # 生成两组数据，一组在开头，一组在末尾
        # 在线段树中，如果先访问一组，再访问另一组，会产生大跳跃
        mid = n // 2
        # 前半部分：索引1到mid
        for i in range(mid):
            values.append(random.uniform(1.0, 100.0))
        # 后半部分：索引mid+1到n（与前半部分差距大）
        for i in range(mid, n):
            values.append(random.uniform(10000.0, 50000.0))
    
    elif case_type == "high_penalty_mixed_range":
        # 高P case：混合范围，使得访问时产生大跳跃
        # 策略：将数据分成多个范围，范围之间索引差距大
        values = []
        # 分成4个范围
        range1_end = n // 4
        range2_end = n // 2
        range3_end = 3 * n // 4
        
        # 范围1：索引1到n/4
        for i in range(range1_end):
            values.append(random.uniform(1.0, 100.0))
        # 范围2：索引n/4+1到n/2（与范围1差距大）
        for i in range(range1_end, range2_end):
            values.append(random.uniform(1000.0, 5000.0))
        # 范围3：索引n/2+1到3n/4（与范围2差距大）
        for i in range(range2_end, range3_end):
            values.append(random.uniform(1.0, 100.0))
        # 范围4：索引3n/4+1到n（与范围3差距大）
        for i in range(range3_end, n):
            values.append(random.uniform(5000.0, 10000.0))
    
    elif case_type == "high_penalty_large_gap":
        # 高P case：大间隙，数据分成两部分，中间有大的索引间隙
        # 策略：前半部分索引1到n/3，后半部分索引2n/3+1到n
        # 中间部分（n/3+1到2n/3）用零填充，但实际N不变
        # 注意：这里不能真正改变N，所以通过数值分布模拟
        values = []
        gap_start = n // 3
        gap_end = 2 * n // 3
        
        # 第一部分：索引1到n/3
        for i in range(gap_start):
            values.append(random.uniform(1.0, 100.0))
        # 中间部分：用很小的值（模拟间隙）
        for i in range(gap_start, gap_end):
            values.append(random.uniform(0.0001, 0.001))
        # 第二部分：索引2n/3+1到n（与第一部分差距大）
        for i in range(gap_end, n):
            values.append(random.uniform(10000.0, 50000.0))
        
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
    
    # 生成系统测试类似的case（case 11-76，共66个case）
    # 策略：数据特征较差，FP16使用率低，小N比例高
    test_cases = [
        # (N, type, filename)
        # 01-10: 使用官方提供的测试case，不生成
        
        # 11-20: 小N case（N < 10），约30%比例，模拟系统测试
        (2, "poor_fp16_non_simple", "11.txt"),
        (3, "poor_fp16_large_range", "12.txt"),
        (4, "poor_fp16_low_simple_ratio", "13.txt"),
        (5, "poor_fp16_non_simple", "14.txt"),
        (6, "poor_fp16_large_range", "15.txt"),
        (7, "poor_fp16_low_simple_ratio", "16.txt"),
        (8, "poor_fp16_non_simple", "17.txt"),
        (9, "poor_fp16_large_range", "18.txt"),
        (2, "precision_loss_high_error", "19.txt"),
        (3, "poor_fp16_non_simple", "20.txt"),
        
        # 21-30: 中等N case（10 <= N < 50），数据特征较差
        (10, "poor_fp16_large_range", "21.txt"),
        (12, "poor_fp16_low_simple_ratio", "22.txt"),
        (15, "poor_fp16_non_simple", "23.txt"),
        (18, "poor_fp16_large_range", "24.txt"),
        (20, "poor_fp16_low_simple_ratio", "25.txt"),
        (25, "poor_fp16_non_simple", "26.txt"),
        (30, "poor_fp16_large_range", "27.txt"),
        (35, "poor_fp16_low_simple_ratio", "28.txt"),
        (40, "poor_fp16_non_simple", "29.txt"),
        (45, "poor_fp16_large_range", "30.txt"),
        
        # 31-40: 中等N case，混合特征
        (50, "poor_fp16_low_simple_ratio", "31.txt"),
        (55, "poor_fp16_non_simple", "32.txt"),
        (60, "poor_fp16_large_range", "33.txt"),
        (65, "poor_fp16_low_simple_ratio", "34.txt"),
        (70, "poor_fp16_non_simple", "35.txt"),
        (75, "poor_fp16_large_range", "36.txt"),
        (80, "poor_fp16_low_simple_ratio", "37.txt"),
        (85, "poor_fp16_non_simple", "38.txt"),
        (90, "poor_fp16_large_range", "39.txt"),
        (95, "poor_fp16_low_simple_ratio", "40.txt"),
        
        # 41-50: 大N case（N >= 100），数据特征较差
        (100, "poor_fp16_large_range", "41.txt"),
        (120, "poor_fp16_low_simple_ratio", "42.txt"),
        (150, "poor_fp16_non_simple", "43.txt"),
        (180, "poor_fp16_large_range", "44.txt"),
        (200, "poor_fp16_low_simple_ratio", "45.txt"),
        (250, "poor_fp16_non_simple", "46.txt"),
        (300, "poor_fp16_large_range", "47.txt"),
        (350, "poor_fp16_low_simple_ratio", "48.txt"),
        (400, "poor_fp16_non_simple", "49.txt"),
        (450, "poor_fp16_large_range", "50.txt"),
        
        # 51-60: 大N case，精度损失场景和高P测试case
        (500, "poor_fp16_low_simple_ratio", "51.txt"),
        (600, "precision_loss_high_error", "52.txt"),
        (700, "high_penalty_mixed_range", "53.txt"),  # 高P case：混合范围
        (800, "poor_fp16_large_range", "54.txt"),
        (900, "high_penalty_extreme_split", "55.txt"),  # 高P case：极端分割
        (1000, "poor_fp16_non_simple", "56.txt"),
        (1200, "high_penalty_scattered", "57.txt"),  # 高P case：分散数据
        (1500, "poor_fp16_low_simple_ratio", "58.txt"),
        (2000, "high_penalty_alternating", "59.txt"),  # 高P case：交替访问
        (2500, "poor_fp16_large_range", "60.txt"),
        
        # 61-70: 特殊场景（溢出、下溢、大数抵消等）和高P测试case
        (10, "fp16_overflow", "61.txt"),
        (20, "high_penalty_scattered", "62.txt"),  # 高P case：分散数据
        (15, "fp16_underflow", "63.txt"),
        (25, "high_penalty_reverse_order", "64.txt"),  # 高P case：反向顺序
        (30, "cancellation", "65.txt"),
        (50, "high_penalty_large_gap", "66.txt"),  # 高P case：大间隙
        (10000, "cancellation", "67.txt"),
        (10000, "high_penalty_alternating", "68.txt"),  # 高P case：交替访问
        (80, "mixed_sign", "69.txt"),
        (120, "high_penalty_split", "70.txt"),  # 高P case：数据分割
        
        # 71-76: 混合case，包括高P测试case和少量可能使用FP16的case
        (10, "fp16_perfect_small_range", "71.txt"),  # 唯一一个可能使用FP16的case
        (100, "fp16_perfect_medium_range", "72.txt"),  # 另一个可能使用FP16的case
        (20, "high_penalty_alternating", "73.txt"),  # 高P case：交替访问
        (30, "high_penalty_split", "74.txt"),  # 高P case：数据分割
        (50, "high_penalty_extreme_split", "75.txt"),  # 高P case：极端分割
        (80, "high_penalty_mixed_range", "76.txt"),  # 高P case：混合范围
        
        # 77-100: 新增挑战性case
        # 混合精度优化场景
        (150, "fp16_perfect_medium_range", "77.txt"),  # 中等N，可能使用混合精度
        (200, "fp16_perfect_mixed_powers", "78.txt"),  # 中等N，混合2的幂次
        (300, "integers", "79.txt"),  # 整数case，可能使用FP16
        (250, "powers_of_2", "80.txt"),  # 2的幂次，可能使用FP16
        
        # 大N挑战性case
        (5000, "cancellation", "81.txt"),  # 大N抵消case
        (3000, "mixed_sign", "82.txt"),  # 大N混合符号
        (2000, "precision_test", "83.txt"),  # 大N精度测试
        (1500, "small_range", "84.txt"),  # 大N小范围
        
        # 特殊数值模式
        (120, "harmonic", "85.txt"),  # 调和级数
        (180, "exponential_growth", "86.txt"),  # 指数增长
        (160, "exponential_decay", "87.txt"),  # 指数衰减
        (140, "sparse_large", "88.txt"),  # 稀疏大数
        (170, "sparse_small", "89.txt"),  # 稀疏小数
        
        # 高精度要求case
        (220, "precision_loss_high_error", "90.txt"),  # 高精度损失
        (190, "near_fp16_max", "91.txt"),  # 接近FP16最大值
        (210, "near_fp16_min", "92.txt"),  # 接近FP16最小值
        (240, "mixed_precision", "93.txt"),  # 混合精度范围
        
        # 边界测试case
        (500, "zero_mixed", "94.txt"),  # 包含零的混合
        (400, "constant", "95.txt"),  # 常数case
        (350, "two_values", "96.txt"),  # 只有两个值
        
        # 极端case
        (600, "large_range", "97.txt"),  # 大范围数值
        (450, "poor_fp16_large_range", "98.txt"),  # 差FP16大范围
        (550, "poor_fp16_non_simple", "99.txt"),  # 差FP16非简单数值
        (8000, "very_large_n", "100.txt"),  # 超大N性能测试
        
        # 101-130: 更困难的挑战性case
        # 超大N + 困难数据特征
        (10000, "poor_fp16_large_range", "101.txt"),  # 超大N + 差FP16大范围
        (10000, "cancellation", "102.txt"),  # 超大N + 大数抵消
        (10000, "high_penalty_alternating", "103.txt"),  # 超大N + 高P交替访问
        (10000, "high_penalty_scattered", "104.txt"),  # 超大N + 高P分散数据
        (10000, "precision_loss_high_error", "105.txt"),  # 超大N + 高精度损失
        (10000, "mixed_precision", "106.txt"),  # 超大N + 混合精度范围
        
        # 大N + 极端数据分布
        (5000, "high_penalty_extreme_split", "107.txt"),  # 大N + 极端分割
        (5000, "high_penalty_mixed_range", "108.txt"),  # 大N + 混合范围
        (5000, "high_penalty_large_gap", "109.txt"),  # 大N + 大间隙
        (5000, "large_range", "110.txt"),  # 大N + 大范围数值
        (5000, "poor_fp16_non_simple", "111.txt"),  # 大N + 差FP16非简单数值
        (5000, "poor_fp16_low_simple_ratio", "112.txt"),  # 大N + 差FP16低简单比例
        
        # 中等大N + 组合困难特征
        (3000, "high_penalty_alternating", "113.txt"),  # 中等大N + 高P交替
        (3000, "cancellation", "114.txt"),  # 中等大N + 大数抵消
        (3000, "precision_loss_high_error", "115.txt"),  # 中等大N + 精度损失
        (3000, "poor_fp16_large_range", "116.txt"),  # 中等大N + 差FP16大范围
        (3000, "mixed_precision", "117.txt"),  # 中等大N + 混合精度
        (3000, "high_penalty_scattered", "118.txt"),  # 中等大N + 高P分散
        
        # 超大N + 特殊数值模式
        (12000, "very_large_n", "119.txt"),  # 超大N性能测试
        (15000, "cancellation", "120.txt"),  # 超大N + 大数抵消
        (15000, "mixed_sign", "121.txt"),  # 超大N + 混合符号
        (12000, "high_penalty_mixed_range", "122.txt"),  # 超大N + 高P混合范围
        (15000, "poor_fp16_large_range", "123.txt"),  # 超大N + 差FP16大范围
        (12000, "precision_test", "124.txt"),  # 超大N + 精度测试
        
        # 极端困难组合
        (8000, "high_penalty_extreme_split", "125.txt"),  # 大N + 极端分割
        (8000, "cancellation", "126.txt"),  # 大N + 大数抵消
        (8000, "precision_loss_high_error", "127.txt"),  # 大N + 高精度损失
        (8000, "high_penalty_large_gap", "128.txt"),  # 大N + 大间隙
        (8000, "poor_fp16_non_simple", "129.txt"),  # 大N + 差FP16非简单数值
        (8000, "high_penalty_alternating", "130.txt"),  # 大N + 高P交替访问
    ]
    
    for n, case_type, filename in test_cases:
        output_path = f"{cases_dir}/{filename}"
        generate_case(n, case_type, output_path)
    
    print(f"\nGenerated {len(test_cases)} test cases in {cases_dir}/")
    print(f"N range: 2 to {max(n for n, _, _ in test_cases)}")
    print(f"Total cases: {len(test_cases)} (including 30 new challenging cases: 101-130)")

if __name__ == "__main__":
    main()

