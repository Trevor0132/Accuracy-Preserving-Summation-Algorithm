"""
基于Superaccumulator思想的精确求和算法
适配34期赛题的混合精度优化版本

参考：
- GitHub项目：https://github.com/aseldawy/sumn
- 论文：Parallel Algorithms for Summing Floating-Point Numbers (SPAA 2016)
- Small Superaccumulator: R. M. Neal, Fast Exact Summation using Small and Large Superaccumulators (2015)

核心思想：
1. 使用Superaccumulator（超累加器）避免舍入误差累积
2. 将数字按指数分组到不同的chunk中
3. 为每个chunk选择合适的精度（FP16/FP32/FP64）
4. 生成符合赛题要求的算法表达式

适配改进：
- 支持混合精度（FP16/FP32/FP64）
- 生成算法表达式
- 考虑内存惩罚优化
"""
import sys
import struct
import math
import random

# 精度限制
FP16_MAX = 65504.0
FP16_MIN = 6.103515625e-5
FP32_MAX = 3.4028235e+38
FP32_MIN = 1.175494e-38

# 精度权重
WEIGHT_H = 1.0
WEIGHT_S = 2.0
WEIGHT_D = 4.0

# Superaccumulator参数
CHUNK_SIZE = 32  # 每个chunk的位数（可以根据需要调整）
EXP_OFFSET = 1023  # IEEE 754 double的指数偏移

def float_to_fp16(x):
    """将双精度转换为半精度"""
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

def float_to_fp32(x):
    """将双精度转换为单精度"""
    packed = struct.pack('f', x)
    return struct.unpack('f', packed)[0]

def get_exponent(value):
    """提取浮点数的指数"""
    if value == 0.0:
        return -1023
    if math.isnan(value) or math.isinf(value):
        return 1024
    try:
        exp = math.floor(math.log2(abs(value)))
        return exp
    except (ValueError, OverflowError):
        return 1024

def get_mantissa(value, exp):
    """提取浮点数的尾数（归一化到[0.5, 1)）"""
    if value == 0.0 or exp == 1024:
        return 0.0
    try:
        mantissa = abs(value) / (2.0 ** exp)
        return mantissa
    except:
        return 0.0

class SuperAccumulatorChunk:
    """
    Superaccumulator的一个chunk（块）
    每个chunk覆盖一定范围的指数
    """
    def __init__(self, chunk_idx, exp_range_start, exp_range_end):
        self.chunk_idx = chunk_idx
        self.exp_range_start = exp_range_start
        self.exp_range_end = exp_range_end
        self.values = []  # 存储 (原始索引, 值, 指数)
        self.sum_fp64 = 0.0  # FP64精确和
        self.sum_fp32 = 0.0  # FP32和
        self.sum_fp16 = 0.0  # FP16和
        self.precision = None  # 选择的精度：'h', 's', 'd'
        self.algorithm_expr = None
        self.cnt16 = 0
        self.cnt32 = 0
        self.cnt64 = 0
    
    def add_value(self, idx, value, exp):
        """添加值到chunk中"""
        self.values.append((idx, value, exp))
        self.sum_fp64 += value
    
    def choose_precision(self):
        """
        为chunk选择合适精度（更保守的策略）
        策略：
        1. 如果chunk内数字少且都在FP16范围内，用FP16
        2. 如果超过FP16但不超过FP32，用FP32
        3. 否则用FP64
        4. 【新增】验证精度：如果相对误差 > 1e-15，强制使用FP64
        """
        if not self.values:
            self.precision = 'd'
            return
        
        # 按绝对值排序（减少舍入误差）
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        
        # 计算精确和（用于验证）
        exact_sum = sum(val for _, val, _ in sorted_values)
        
        # 检查FP16是否安全
        safe_fp16 = True
        temp_sum = 0.0
        
        for idx, val, exp in sorted_values:
            fp16_val = float_to_fp16(val)
            if math.isinf(fp16_val) or math.isnan(fp16_val):
                safe_fp16 = False
                break
            
            fp16_sum = float_to_fp16(temp_sum)
            if math.isinf(fp16_sum) or math.isnan(fp16_sum):
                safe_fp16 = False
                break
            
            intermediate = fp16_sum + fp16_val
            if abs(intermediate) > FP16_MAX or math.isinf(intermediate):
                safe_fp16 = False
                break
            
            temp_sum = float_to_fp16(intermediate)
            if math.isinf(temp_sum) or math.isnan(temp_sum):
                safe_fp16 = False
                break
        
        # 【新增】如果FP16安全，验证精度
        if safe_fp16:
            computed_sum = temp_sum
            if abs(exact_sum) > 0:
                rel_error = abs(computed_sum - exact_sum) / abs(exact_sum)
                # 如果相对误差 > 1e-15，认为精度不够，使用FP64
                if rel_error > 1e-15:
                    safe_fp16 = False
        
        # 检查FP32是否安全
        safe_fp32 = True
        temp_sum_fp32 = 0.0
        
        if not safe_fp16:
            for idx, val, exp in sorted_values:
                fp32_val = float_to_fp32(val)
                if math.isinf(fp32_val) or math.isnan(fp32_val):
                    safe_fp32 = False
                    break
                
                fp32_sum = float_to_fp32(temp_sum_fp32)
                if math.isinf(fp32_sum) or math.isnan(fp32_sum):
                    safe_fp32 = False
                    break
                
                intermediate = fp32_sum + fp32_val
                if abs(intermediate) > FP32_MAX or math.isinf(intermediate):
                    safe_fp32 = False
                    break
                
                temp_sum_fp32 = float_to_fp32(intermediate)
                if math.isinf(temp_sum_fp32) or math.isnan(temp_sum_fp32):
                    safe_fp32 = False
                    break
            
            # 【新增】如果FP32安全，验证精度
            if safe_fp32:
                computed_sum = temp_sum_fp32
                if abs(exact_sum) > 0:
                    rel_error = abs(computed_sum - exact_sum) / abs(exact_sum)
                    # 如果相对误差 > 1e-15，认为精度不够，使用FP64
                    if rel_error > 1e-15:
                        safe_fp32 = False
        
        # 选择精度
        if safe_fp16:
            self.precision = 'h'
            self.sum_fp16 = 0.0
            for idx, val, exp in sorted_values:
                fp16_val = float_to_fp16(val)
                self.sum_fp16 = float_to_fp16(self.sum_fp16 + fp16_val)
            self.cnt16 = len(sorted_values) - 1
        elif safe_fp32:
            self.precision = 's'
            self.sum_fp32 = 0.0
            for idx, val, exp in sorted_values:
                fp32_val = float_to_fp32(val)
                self.sum_fp32 = float_to_fp32(self.sum_fp32 + fp32_val)
            self.cnt32 = len(sorted_values) - 1
        else:
            self.precision = 'd'
            self.cnt64 = len(sorted_values) - 1
    
    def build_algorithm(self):
        """构建chunk的算法表达式"""
        if not self.values:
            return None
        
        # 按绝对值排序（减少舍入误差）
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        indices = [str(idx) for idx, _, _ in sorted_values]
        
        if len(indices) == 1:
            self.algorithm_expr = indices[0]
        else:
            self.algorithm_expr = "{" + self.precision + ":" + ",".join(indices) + "}"
        
        return self.algorithm_expr
    
    def get_sum(self):
        """获取chunk的和（根据选择的精度）"""
        if self.precision == 'h':
            return self.sum_fp16
        elif self.precision == 's':
            return self.sum_fp32
        else:
            return self.sum_fp64

class SparseSuperAccumulator:
    """
    稀疏Superaccumulator（适配赛题）
    核心思想：将数字按指数范围分组到不同的chunk中
    """
    def __init__(self, values, chunk_exp_range=4):
        """
        参数：
        - values: 输入值列表
        - chunk_exp_range: 每个chunk覆盖的指数范围（类似论文中的d参数）
        """
        self.values = values
        self.n = len(values)
        self.chunk_exp_range = chunk_exp_range
        
        # 计算指数范围
        self.exp_min = None
        self.exp_max = None
        self.chunks = {}
        
        # 第一步：提取所有数字的指数
        self._extract_exponents()
        
        # 第二步：创建chunk并分配数字
        self._create_chunks()
        
        # 第三步：为每个chunk选择精度
        self._choose_precisions()
        
        # 第四步：构建算法表达式
        self._build_algorithms()
    
    def _extract_exponents(self):
        """提取所有数字的指数"""
        exponents = []
        for i, val in enumerate(self.values):
            exp = get_exponent(val)
            exponents.append((i, val, exp))
            if exp != 1024 and exp != -1023:
                if self.exp_min is None or exp < self.exp_min:
                    self.exp_min = exp
                if self.exp_max is None or exp > self.exp_max:
                    self.exp_max = exp
        
        self.exponents = exponents
        
        # 如果所有都是特殊值，设置默认范围
        if self.exp_min is None:
            self.exp_min = -1022
            self.exp_max = 1023
    
    def _create_chunks(self):
        """创建chunk并分配数字（Superaccumulator核心：按指数分组）"""
        num_chunks = ((self.exp_max - self.exp_min) // self.chunk_exp_range) + 1
        
        for i, val, exp in self.exponents:
            if exp == 1024 or exp == -1023:
                # 特殊值放入第一个或最后一个chunk
                chunk_idx = 0 if exp == -1023 else num_chunks - 1
            else:
                chunk_idx = (exp - self.exp_min) // self.chunk_exp_range
            
            if chunk_idx not in self.chunks:
                exp_start = self.exp_min + chunk_idx * self.chunk_exp_range
                exp_end = exp_start + self.chunk_exp_range - 1
                self.chunks[chunk_idx] = SuperAccumulatorChunk(chunk_idx, exp_start, exp_end)
            
            self.chunks[chunk_idx].add_value(i + 1, val, exp)  # 索引从1开始
    
    def _choose_precisions(self):
        """为每个chunk选择精度"""
        for chunk in self.chunks.values():
            chunk.choose_precision()
    
    def _build_algorithms(self):
        """构建每个chunk的算法表达式"""
        for chunk in self.chunks.values():
            chunk.build_algorithm()
    
    def merge_chunks(self):
        """
        合并所有chunk（Superaccumulator的合并阶段）
        策略：按chunk的指数范围排序，然后递归合并
        """
        if len(self.chunks) == 0:
            return None
        
        if len(self.chunks) == 1:
            chunk = list(self.chunks.values())[0]
            return chunk.algorithm_expr
        
        # 按指数范围排序（减少舍入误差）
        sorted_chunks = sorted(
            self.chunks.values(),
            key=lambda c: (c.exp_range_start, c.exp_range_end)
        )
        
        # 递归合并：使用分层结构
        return self._merge_recursive(sorted_chunks)
    
    def _merge_recursive(self, chunks, block_size=16):
        """
        递归合并chunk（分层结构）
        参数：
        - chunks: 要合并的chunk列表
        - block_size: 每层的块大小（16，避免内存惩罚）
        """
        if len(chunks) == 1:
            return chunks[0].algorithm_expr
        
        # 按chunk的和的绝对值排序（减少舍入误差）
        sorted_chunks = sorted(chunks, key=lambda c: abs(c.get_sum()))
        
        # 分组
        groups = []
        for i in range(0, len(sorted_chunks), block_size):
            chunk_group = sorted_chunks[i:i + block_size]
            
            if len(chunk_group) == 1:
                groups.append(chunk_group[0])
            else:
                # 为组选择精度
                chunk_sums = [c.get_sum() for c in chunk_group]
                chunk_exprs = [c.algorithm_expr for c in chunk_group]
                
                # 计算组的累积和
                abs_sum = sum(abs(s) for s in chunk_sums)
                max_sum = max(abs(s) for s in chunk_sums)
                
                # 选择精度
                if abs_sum > FP32_MAX or max_sum > FP32_MAX:
                    precision = 'd'
                elif abs_sum > FP16_MAX or max_sum > FP16_MAX:
                    precision = 'd'  # 保守策略
                else:
                    # 检查是否所有chunk都是FP16
                    all_h = all(c.precision == 'h' for c in chunk_group)
                    if all_h:
                        # 模拟FP16求和过程
                        safe_fp16 = True
                        temp_sum = 0.0
                        for s in chunk_sums:
                            fp16_s = float_to_fp16(s)
                            if math.isinf(fp16_s) or math.isnan(fp16_s):
                                safe_fp16 = False
                                break
                            fp16_sum = float_to_fp16(temp_sum)
                            if math.isinf(fp16_sum) or math.isnan(fp16_sum):
                                safe_fp16 = False
                                break
                            intermediate = fp16_sum + fp16_s
                            if abs(intermediate) > FP16_MAX or math.isinf(intermediate):
                                safe_fp16 = False
                                break
                            temp_sum = float_to_fp16(intermediate)
                            if math.isinf(temp_sum) or math.isnan(temp_sum):
                                safe_fp16 = False
                                break
                        
                        precision = 'h' if safe_fp16 else 'd'
                    else:
                        precision = 'd'  # 保守策略
                
                # 创建组表达式
                group_expr = "{" + precision + ":" + ",".join(chunk_exprs) + "}"
                
                # 创建虚拟chunk表示组
                class GroupChunk:
                    def __init__(self, expr, precision, sum_val):
                        self.algorithm_expr = expr
                        self.precision = precision
                        self._sum = sum_val
                    def get_sum(self):
                        return self._sum
                
                group_sum = sum(chunk_sums)  # FP64精确和
                groups.append(GroupChunk(group_expr, precision, group_sum))
        
        # 递归合并
        return self._merge_recursive(groups, block_size)
    
    def get_total_weight(self):
        """计算总权重W"""
        W = 0.0
        for chunk in self.chunks.values():
            W += chunk.cnt16 * WEIGHT_H
            W += chunk.cnt32 * WEIGHT_S
            W += chunk.cnt64 * WEIGHT_D
        return W
    
    def get_accuracy_score(self):
        """计算精度得分A"""
        exact_sum = sum(self.values)
        computed_sum = 0.0
        for chunk in self.chunks.values():
            computed_sum += chunk.get_sum()
        
        eps1 = 1e-200
        eps2 = 1e-20
        expo = 0.05
        
        abs_diff = abs(computed_sum - exact_sum)
        
        if abs(exact_sum) >= eps1:
            normalized_error = abs_diff / abs(exact_sum) if abs(exact_sum) > 0 else abs_diff / eps1
        else:
            if abs(exact_sum) > 0:
                normalized_error = abs_diff / eps1
            else:
                normalized_error = abs(computed_sum) / eps1 if abs(computed_sum) > 0 else eps2
        
        normalized_error = max(normalized_error, eps2)
        A = normalized_error ** expo
        return max(0.1, A)

def optimize_chunk_exp_range(values, n):
    """
    根据数据分布优化chunk_exp_range的选择
    类似桶分组算法中的d参数优化
    """
    exponents = []
    for val in values:
        exp = get_exponent(val)
        if exp != 1024 and exp != -1023:
            exponents.append(exp)
    
    if not exponents:
        if n < 100:
            return 4
        elif n < 10000:
            return 8
        else:
            return 16
    
    exp_min = min(exponents)
    exp_max = max(exponents)
    exp_range = exp_max - exp_min + 1
    
    # 计算指数分布的方差
    if len(exponents) > 1:
        exp_mean = sum(exponents) / len(exponents)
        exp_variance = sum((e - exp_mean) ** 2 for e in exponents) / len(exponents)
        exp_std = math.sqrt(exp_variance)
    else:
        exp_std = 0
    
    # 根据N和分布选择chunk_exp_range
    if n < 100:
        if exp_std < 10:
            chunk_exp_range = 8
        elif exp_std < 50:
            chunk_exp_range = 4
        else:
            chunk_exp_range = 2
    elif n < 1000:
        if exp_std < 20:
            chunk_exp_range = 16
        elif exp_std < 100:
            chunk_exp_range = 8
        else:
            chunk_exp_range = 4
    elif n < 10000:
        if exp_std < 50:
            chunk_exp_range = 32
        elif exp_std < 200:
            chunk_exp_range = 16
        else:
            chunk_exp_range = 8
    else:
        if exp_std < 100:
            chunk_exp_range = 64
        elif exp_std < 500:
            chunk_exp_range = 32
        else:
            chunk_exp_range = 16
    
    # 限制范围
    chunk_exp_range = max(1, min(chunk_exp_range, exp_range // 2))
    
    return chunk_exp_range

def solve_superaccumulator(input_path, output_path):
    """
    主函数：使用Superaccumulator算法求解
    
    优化策略：
    1. 小N（N < 10）：直接使用FP64，不分组（避免精度损失）
    2. 中等N（10 <= N < 20）：使用单一精度，不分组
    3. 大N（N >= 20）：使用分组策略，但验证精度
    """
    with open(input_path, 'r') as f:
        content = f.read().split()
    
    if not content:
        return
    
    n = int(content[0])
    
    if n == 0:
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write("0\n")
        return
    
    if n == 1:
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write("1\n")
        return
    
    # 读取数据
    values = [float(content[i + 1]) for i in range(n)]
    
    # 【关键修复】小N保底策略：N < 10时，直接使用FP64，不分组
    # 原因：小N时分组会导致精度损失（A > 0.1），得分反而低于47.14
    if n < 10:
        indices = [str(i + 1) for i in range(n)]
        result = "{d:" + ",".join(indices) + "}"
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
        return
    
    # 【关键修复】中等N（10 <= N < 20）：使用单一精度，不分组
    # 原因：中等N时分组也可能导致精度损失，单一精度更安全
    if n < 20:
        # 检查是否可以使用FP16
        safe_fp16 = True
        temp_sum = 0.0
        sorted_values = sorted(enumerate(values), key=lambda x: abs(x[1]))
        
        for i, val in sorted_values:
            fp16_val = float_to_fp16(val)
            if math.isinf(fp16_val) or math.isnan(fp16_val):
                safe_fp16 = False
                break
            fp16_sum = float_to_fp16(temp_sum)
            if math.isinf(fp16_sum) or math.isnan(fp16_sum):
                safe_fp16 = False
                break
            intermediate = fp16_sum + fp16_val
            if abs(intermediate) > FP16_MAX or math.isinf(intermediate):
                safe_fp16 = False
                break
            temp_sum = float_to_fp16(intermediate)
            if math.isinf(temp_sum) or math.isnan(temp_sum):
                safe_fp16 = False
                break
        
        if safe_fp16:
            # 使用FP16，按绝对值排序
            sorted_indices = [str(i + 1) for i, _ in sorted_values]
            result = "{h:" + ",".join(sorted_indices) + "}"
        else:
            # 使用FP64，保持原始顺序（保证精度）
            indices = [str(i + 1) for i in range(n)]
            result = "{d:" + ",".join(indices) + "}"
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
        return
    
    # 大N（N >= 20）：使用分组策略
    # 根据数据分布优化chunk_exp_range
    chunk_exp_range = optimize_chunk_exp_range(values, n)
    
    # 使用Superaccumulator算法
    superaccumulator = SparseSuperAccumulator(values, chunk_exp_range=chunk_exp_range)
    
    # 生成算法表达式
    result = superaccumulator.merge_chunks()
    
    # 【关键修复】验证精度：如果精度A > 0.2，回退到FP64
    if result is not None:
        A = superaccumulator.get_accuracy_score()
        if A > 0.2:
            # 精度不够，回退到FP64
            indices = [str(i + 1) for i in range(n)]
            result = "{d:" + ",".join(indices) + "}"
    else:
        # 回退到简单FP64
        indices = [str(i + 1) for i in range(n)]
        result = "{d:" + ",".join(indices) + "}"
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python solution_superaccumulator.py <input_file> <output_file>")
        sys.exit(1)
    
    solve_superaccumulator(sys.argv[1], sys.argv[2])

