"""
基于第一性原理的桶分组算法 - 重新设计版本

核心设计理念（从第一性原理出发）：
1. 误差传播量化模型：量化每个精度选择的误差代价，而非简单的"是否安全"
2. 全局优化目标：直接优化 Score = D/A，而非分别优化 W 和 A
3. 自适应分组策略：基于误差传播特性分组，而非固定按指数分组
4. 误差代价驱动：精度选择基于误差代价 vs 成本节省的权衡
5. 混合优化框架：结合贪心、模拟退火等方法，统一优化分组和精度

关键改进：
- 从"安全检查"转向"误差代价量化"
- 从"局部优化"转向"全局优化"
- 从"固定策略"转向"自适应策略"
- 从"分离优化"转向"统一优化"

参考论文：Marko Lange. 2022. Toward Accurate and Fast Summation. 
ACM Trans. Math. Softw. 48, 3, Article 28.
"""
import sys
import struct
import math
import random
import re

# 精度限制
FP16_MAX = 65504.0
FP16_MIN = 6.103515625e-5
FP32_MAX = 3.4028235e+38
FP32_MIN = 1.175494e-38

# 精度权重
WEIGHT_H = 1.0
WEIGHT_S = 2.0
WEIGHT_D = 4.0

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
    """
    提取浮点数的指数（论文中的关键技术）
    使用数学方法，避免位操作（更通用）
    """
    if value == 0.0:
        return -1023  # 特殊值
    if math.isnan(value) or math.isinf(value):
        return 1024  # 特殊值
    try:
        exp = math.floor(math.log2(abs(value)))
        return exp
    except (ValueError, OverflowError):
        return 1024

def map_exponent_to_bucket(exp, d, exp_min):
    """
    将指数映射到桶索引（论文核心：每个桶覆盖d个连续指数）
    
    参数：
    - exp: 数字的指数
    - d: 每个桶覆盖的指数范围（论文中的关键参数）
    - exp_min: 最小指数
    """
    return (exp - exp_min) // d

class Bucket:
    """浮点桶（论文中的核心数据结构）"""
    def __init__(self, bucket_idx, exp_range_start, exp_range_end):
        self.bucket_idx = bucket_idx
        self.exp_range_start = exp_range_start
        self.exp_range_end = exp_range_end
        self.values = []  # 存储 (原始索引, 值, 指数)
        self.sum_fp64 = 0.0  # FP64精确和
        self.sum_fp32 = 0.0  # FP32和
        self.sum_fp16 = 0.0  # FP16和
        self.precision = None  # 选择的精度：'h', 's', 'd'
        self.algorithm_expr = None  # 算法表达式
        self.cnt16 = 0  # FP16操作计数
        self.cnt32 = 0  # FP32操作计数
        self.cnt64 = 0  # FP64操作计数
    
    def add_value(self, idx, value, exp):
        """添加值到桶中"""
        self.values.append((idx, value, exp))
        self.sum_fp64 += value
    
    def calculate_error_cost(self, precision, n_total):
        """
        计算使用指定精度的误差代价（第一性原理：量化误差传播）
        
        返回：(accuracy_score_A, is_safe, computed_sum)
        """
        if not self.values:
            return 1.0, False, 0.0
        
        # 按绝对值排序（减少舍入误差）
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        exact_sum = sum(val for _, val, _ in sorted_values)
        
        # 模拟求和过程
        computed_sum = 0.0
        is_safe = True
        
        if precision == 'h':
            # FP16求和
            for idx, val, exp in sorted_values:
                fp16_val = float_to_fp16(val)
                if math.isinf(fp16_val) or math.isnan(fp16_val):
                    is_safe = False
                    break
                
                fp16_sum = float_to_fp16(computed_sum)
                if math.isinf(fp16_sum) or math.isnan(fp16_sum):
                    is_safe = False
                    break
                
                intermediate = fp16_sum + fp16_val
                if abs(intermediate) > FP16_MAX or math.isinf(intermediate):
                    is_safe = False
                    break
                
                computed_sum = float_to_fp16(intermediate)
                if math.isinf(computed_sum) or math.isnan(computed_sum):
                    is_safe = False
                    break
        elif precision == 's':
            # FP32求和
            for idx, val, exp in sorted_values:
                fp32_val = float_to_fp32(val)
                if math.isinf(fp32_val) or math.isnan(fp32_val):
                    is_safe = False
                    break
                
                fp32_sum = float_to_fp32(computed_sum)
                if math.isinf(fp32_sum) or math.isnan(fp32_sum):
                    is_safe = False
                    break
                
                intermediate = fp32_sum + fp32_val
                if abs(intermediate) > FP32_MAX or math.isinf(intermediate):
                    is_safe = False
                    break
                
                computed_sum = float_to_fp32(intermediate)
                if math.isinf(computed_sum) or math.isnan(computed_sum):
                    is_safe = False
                    break
        else:  # 'd'
            # FP64求和（精确）
            computed_sum = exact_sum
            is_safe = True
        
        if not is_safe:
            return 1.0, False, 0.0
        
        # 计算精度得分A（按照赛题公式）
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
        A = max(0.1, A)
        
        return A, True, computed_sum
    
    def choose_precision_by_score(self, n_total, current_W=0.0, current_P=0.0):
        """
        基于Score优化的精度选择（第一性原理：直接优化 Score = D/A）
        
        参数：
        - n_total: 总元素数
        - current_W: 当前总权重（其他桶的权重）
        - current_P: 当前总惩罚（其他桶的惩罚，估算）
        
        返回：最优精度和对应的Score
        """
        if not self.values:
            self.precision = 'd'
            return 0.0
        
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        k = len(sorted_values) - 1  # 操作次数
        
        best_precision = 'd'
        best_score = -1.0
        
        # 尝试每种精度
        for precision in ['h', 's', 'd']:
            # 计算误差代价
            A_bucket, is_safe, computed_sum = self.calculate_error_cost(precision, n_total)
            
            if not is_safe:
                continue
            
            # 计算权重贡献
            if precision == 'h':
                W_bucket = WEIGHT_H * k
            elif precision == 's':
                W_bucket = WEIGHT_S * k
            else:
                W_bucket = WEIGHT_D * k
            
            # 估算总权重和惩罚（简化：不考虑P的精确计算）
            W_total = current_W + W_bucket
            P_total = current_P  # 简化：假设P不变
            
            # 计算Score
            if n_total > 1:
                C = (W_total + P_total) / (n_total - 1)
            else:
                C = W_total + P_total
            
            D = 10.0 / math.sqrt(C + 0.5)
            
            # 注意：A是全局的，这里用桶的A作为近似
            # 实际应该考虑所有桶的误差传播
            score = D / A_bucket
            
            if score > best_score:
                best_score = score
                best_precision = precision
        
        # 应用最优精度
        self.precision = best_precision
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        
        if best_precision == 'h':
            self.sum_fp16 = 0.0
            for idx, val, exp in sorted_values:
                fp16_val = float_to_fp16(val)
                self.sum_fp16 = float_to_fp16(self.sum_fp16 + fp16_val)
            self.cnt16 = k
            self.cnt32 = 0
            self.cnt64 = 0
        elif best_precision == 's':
            self.sum_fp32 = 0.0
            for idx, val, exp in sorted_values:
                fp32_val = float_to_fp32(val)
                self.sum_fp32 = float_to_fp32(self.sum_fp32 + fp32_val)
            self.cnt32 = k
            self.cnt16 = 0
            self.cnt64 = 0
        else:
            self.cnt64 = k
            self.cnt16 = 0
            self.cnt32 = 0
        
        return best_score
    
    def choose_precision(self):
        """
        为桶选择合适精度（保留兼容性，内部调用choose_precision_by_score）
        """
        # 使用基于Score的优化（简化：不考虑全局W和P）
        self.choose_precision_by_score(n_total=1000, current_W=0.0, current_P=0.0)
    
    def build_algorithm(self):
        """
        构建桶的算法表达式
        格式：{precision: idx1,idx2,...}
        """
        if not self.values:
            return None
        
        # 按绝对值排序（减少舍入误差，同时保持索引连续以降低内存惩罚）
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        indices = [str(idx) for idx, _, _ in sorted_values]
        
        if len(indices) == 1:
            self.algorithm_expr = indices[0]
        else:
            self.algorithm_expr = "{" + self.precision + ":" + ",".join(indices) + "}"
        
        return self.algorithm_expr
    
    def get_sum(self):
        """获取桶的和（根据选择的精度）"""
        if self.precision == 'h':
            return self.sum_fp16
        elif self.precision == 's':
            return self.sum_fp32
        else:
            return self.sum_fp64
    
    def set_precision(self, precision):
        """设置精度（用于模拟退火优化）"""
        self.precision = precision
        # 重新计算对应精度的和
        sorted_values = sorted(self.values, key=lambda x: abs(x[1]))
        if precision == 'h':
            self.sum_fp16 = 0.0
            for idx, val, exp in sorted_values:
                fp16_val = float_to_fp16(val)
                self.sum_fp16 = float_to_fp16(self.sum_fp16 + fp16_val)
            self.cnt16 = len(sorted_values) - 1
            self.cnt32 = 0
            self.cnt64 = 0
        elif precision == 's':
            self.sum_fp32 = 0.0
            for idx, val, exp in sorted_values:
                fp32_val = float_to_fp32(val)
                self.sum_fp32 = float_to_fp32(self.sum_fp32 + fp32_val)
            self.cnt32 = len(sorted_values) - 1
            self.cnt16 = 0
            self.cnt64 = 0
        else:  # 'd'
            self.cnt64 = len(sorted_values) - 1
            self.cnt16 = 0
            self.cnt32 = 0

class BucketSummation:
    """
    基于论文的桶求和算法（适配赛题）
    """
    def __init__(self, values, d=4, optimize_precisions=True):
        """
        参数：
        - values: 输入值列表
        - d: 每个桶覆盖的指数范围（论文中的关键参数）
        - optimize_precisions: 是否优化精度选择
        """
        self.values = values
        self.n = len(values)
        self.d = d
        
        # 计算指数范围
        self.exp_min = None
        self.exp_max = None
        self.buckets = {}
        
        # 第一步：提取所有数字的指数
        self._extract_exponents()
        
        # 第二步：创建桶并分配数字
        self._create_buckets()
        
        # 第三步：为每个桶选择精度（第一性原理：基于Score优化）
        if optimize_precisions:
            # 使用全局优化（考虑所有桶的相互影响）
            self._choose_precisions(use_global_optimization=True, n_total=self.n)
        else:
            # 简单策略：全部使用FP64
            for bucket in self.buckets.values():
                bucket.precision = 'd'
                bucket.cnt64 = len(bucket.values) - 1
        
        # 第四步：构建算法表达式
        self._build_algorithms()
    
    def _extract_exponents(self):
        """提取所有数字的指数（论文第一步）"""
        exponents = []
        for i, val in enumerate(self.values):
            exp = get_exponent(val)
            exponents.append((i, val, exp))
            if exp != 1024 and exp != -1023:  # 排除特殊值
                if self.exp_min is None or exp < self.exp_min:
                    self.exp_min = exp
                if self.exp_max is None or exp > self.exp_max:
                    self.exp_max = exp
        
        self.exponents = exponents
        
        # 如果所有都是特殊值，设置默认范围
        if self.exp_min is None:
            self.exp_min = -1022
            self.exp_max = 1023
    
    def _create_buckets(self):
        """创建桶并分配数字（论文核心：按指数分组）"""
        # 创建桶
        num_buckets = ((self.exp_max - self.exp_min) // self.d) + 1
        
        for i, val, exp in self.exponents:
            if exp == 1024 or exp == -1023:  # 特殊值（NaN/Inf/0），使用默认桶
                # 特殊值放入第一个桶或最后一个桶
                bucket_idx = 0 if exp == -1023 else num_buckets - 1
            else:
                bucket_idx = map_exponent_to_bucket(exp, self.d, self.exp_min)
            
            if bucket_idx not in self.buckets:
                if bucket_idx < 0 or bucket_idx >= num_buckets:
                    # 处理边界情况
                    exp_start = self.exp_min
                    exp_end = self.exp_min + self.d - 1
                else:
                    exp_start = self.exp_min + bucket_idx * self.d
                    exp_end = exp_start + self.d - 1
                self.buckets[bucket_idx] = Bucket(bucket_idx, exp_start, exp_end)
            
            self.buckets[bucket_idx].add_value(i + 1, val, exp)  # 索引从1开始
    
    def _choose_precisions(self, use_global_optimization=False, n_total=None):
        """
        为每个桶选择精度（第一性原理：基于Score优化）
        
        参数：
        - use_global_optimization: 是否使用全局优化
        - n_total: 总元素数（用于全局优化）
        """
        if use_global_optimization and n_total:
            # 先使用局部优化初始化
            for bucket in self.buckets.values():
                bucket.choose_precision()
            
            # 然后使用全局优化
            optimize_precisions_globally(self, n_total, iterations=20)
        else:
            # 局部优化：每个桶独立选择
            for bucket in self.buckets.values():
                bucket.choose_precision()
    
    def _build_algorithms(self):
        """构建每个桶的算法表达式"""
        for bucket in self.buckets.values():
            bucket.build_algorithm()
    
    def merge_buckets(self):
        """
        合并所有桶（论文的合并阶段）
        策略：按桶的指数范围排序，然后递归合并
        """
        if len(self.buckets) == 0:
            return None
        
        if len(self.buckets) == 1:
            bucket = list(self.buckets.values())[0]
            return bucket.algorithm_expr
        
        # 按指数范围排序（减少舍入误差）
        sorted_buckets = sorted(
            self.buckets.values(),
            key=lambda b: (b.exp_range_start, b.exp_range_end)
        )
        
        # 递归合并：使用分层结构
        return self._merge_recursive(sorted_buckets)
    
    def _merge_recursive(self, buckets, block_size=16):
        """
        递归合并桶（分层结构，类似论文的分层求和）
        参数：
        - buckets: 要合并的桶列表
        - block_size: 每层的块大小（16，避免内存惩罚）
        """
        if len(buckets) == 1:
            return buckets[0].algorithm_expr
        
        # 按桶的和的绝对值排序（减少舍入误差）
        sorted_buckets = sorted(buckets, key=lambda b: abs(b.get_sum()))
        
        # 分组
        groups = []
        for i in range(0, len(sorted_buckets), block_size):
            chunk = sorted_buckets[i:i + block_size]
            
            if len(chunk) == 1:
                groups.append(chunk[0])
            else:
                # 为组选择精度
                chunk_sums = [b.get_sum() for b in chunk]
                chunk_exprs = [b.algorithm_expr for b in chunk]
                
                # 计算组的累积和
                abs_sum = sum(abs(s) for s in chunk_sums)
                max_sum = max(abs(s) for s in chunk_sums)
                
                # 选择精度
                if abs_sum > FP32_MAX or max_sum > FP32_MAX:
                    precision = 'd'
                elif abs_sum > FP16_MAX or max_sum > FP16_MAX:
                    precision = 'd'  # 保守策略，用FP64
                else:
                    # 检查是否所有桶都是FP16
                    all_h = all(b.precision == 'h' for b in chunk)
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
                
                # 创建虚拟桶表示组
                class GroupBucket:
                    def __init__(self, expr, precision, sum_val):
                        self.algorithm_expr = expr
                        self.precision = precision
                        self._sum = sum_val
                    def get_sum(self):
                        return self._sum
                
                group_sum = sum(chunk_sums)  # FP64精确和
                groups.append(GroupBucket(group_expr, precision, group_sum))
        
        # 递归合并
        return self._merge_recursive(groups, block_size)
    
    def get_total_weight(self):
        """计算总权重W"""
        W = 0.0
        for bucket in self.buckets.values():
            W += bucket.cnt16 * WEIGHT_H
            W += bucket.cnt32 * WEIGHT_S
            W += bucket.cnt64 * WEIGHT_D
        return W
    
    def get_accuracy_score(self):
        """计算精度得分A"""
        # 计算精确和（FP64）
        exact_sum = sum(self.values)
        
        # 计算使用当前精度的和
        computed_sum = 0.0
        for bucket in self.buckets.values():
            computed_sum += bucket.get_sum()
        
        # 计算归一化误差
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

def _split_parts(content):
    """分割算法表达式的内容部分"""
    parts = []
    depth = 0
    current = ""
    
    for ch in content:
        if ch == '{':
            depth += 1
            current += ch
        elif ch == '}':
            depth -= 1
            current += ch
        elif ch == ',' and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    
    if current.strip():
        parts.append(current.strip())
    
    return parts

def extract_numbers_from_algorithm(algorithm):
    """从左到右提取算法中出现的所有数字"""
    numbers = []
    if not algorithm:
        return numbers
    
    algorithm = algorithm.strip()
    
    if re.match(r'^\d+$', algorithm):
        numbers.append(int(algorithm))
        return numbers
    
    match = re.match(r'\{([hsd]):(.+)\}$', algorithm)
    if match:
        content = match.group(2)
        parts = _split_parts(content)
        for part in parts:
            numbers.extend(extract_numbers_from_algorithm(part))
    
    return numbers

def calculate_penalty(algorithm):
    """计算内存读取惩罚P"""
    numbers = extract_numbers_from_algorithm(algorithm)
    
    if not numbers:
        return 0.0
    
    penalty_counter = 0
    total_penalty = 0.0
    
    for block_start in range(0, len(numbers), 16):
        block = numbers[block_start:block_start + 16]
        if not block:
            break
        
        i = block[0]
        for j in block[1:]:
            if abs(j - i) > 15:
                penalty_counter += 1
                penalty = penalty_counter / 20000.0
                total_penalty += penalty
    
    return total_penalty

def evaluate_solution(bucket_summation, n):
    """
    评估解决方案的得分（第一性原理：直接计算 Score = D/A）
    返回 (score, algorithm_str, W, P, A)
    """
    algorithm_str = bucket_summation.merge_buckets()
    if algorithm_str is None:
        return 0.0, None, 0.0, 0.0, 1.0
    
    W = bucket_summation.get_total_weight()
    P = calculate_penalty(algorithm_str)
    A = bucket_summation.get_accuracy_score()
    
    if n > 1:
        C = (W + P) / (n - 1)
    else:
        C = W + P
    
    D = 10.0 / math.sqrt(C + 0.5)
    score = D / A
    
    return score, algorithm_str, W, P, A

def optimize_precisions_globally(bucket_summation, n, iterations=20):
    """
    全局优化所有桶的精度选择（第一性原理：统一优化分组和精度）
    
    策略：
    1. 使用贪心策略：按Score增量选择精度
    2. 使用局部搜索：随机扰动并接受改进
    3. 考虑全局影响：每个桶的精度选择影响全局Score
    
    注意：这个函数会修改bucket_summation的状态
    """
    buckets = list(bucket_summation.buckets.values())
    if not buckets:
        return
    
    # 计算初始Score
    best_score, _, _, _, _ = evaluate_solution(bucket_summation, n)
    
    # 贪心优化：尝试改进每个桶的精度
    for iteration in range(iterations):
        improved = False
        
        # 随机打乱桶的顺序
        random.shuffle(buckets)
        
        for bucket in buckets:
            if len(bucket.values) <= 1:
                continue
            
            # 尝试所有精度
            old_precision = bucket.precision
            best_bucket_precision = old_precision
            best_bucket_score = best_score
            
            for precision in ['h', 's', 'd']:
                if precision == old_precision:
                    continue
                
                # 临时设置精度
                bucket.set_precision(precision)
                
                # 评估新Score（完整评估，包括P）
                new_score, _, _, _, _ = evaluate_solution(bucket_summation, n)
                
                if new_score > best_bucket_score:
                    best_bucket_score = new_score
                    best_bucket_precision = precision
                    improved = True
            
            # 应用最优精度
            bucket.set_precision(best_bucket_precision)
            
            if best_bucket_score > best_score:
                best_score = best_bucket_score
            else:
                # 回退
                bucket.set_precision(old_precision)
        
        # 如果没有改进，提前退出
        if not improved and iteration > 5:
            break

def optimize_d_by_distribution(values, n):
    """
    根据数据分布优化d的选择
    分析指数的分布，选择最合适的d
    """
    # 提取所有指数
    exponents = []
    for val in values:
        exp = get_exponent(val)
        if exp != 1024 and exp != -1023:
            exponents.append(exp)
    
    if not exponents:
        # 默认值
        if n < 100:
            return 4
        elif n < 10000:
            return 8
        else:
            return 16
    
    exp_min = min(exponents)
    exp_max = max(exponents)
    exp_range = exp_max - exp_min + 1
    
    # 计算指数分布的方差（衡量分散程度）
    if len(exponents) > 1:
        exp_mean = sum(exponents) / len(exponents)
        exp_variance = sum((e - exp_mean) ** 2 for e in exponents) / len(exponents)
        exp_std = math.sqrt(exp_variance)
    else:
        exp_std = 0
    
    # 根据N和分布选择d
    # 如果分布集中（std小），可以用更大的d
    # 如果分布分散（std大），用更小的d
    if n < 100:
        if exp_std < 10:
            d = 8
        elif exp_std < 50:
            d = 4
        else:
            d = 2
    elif n < 1000:
        if exp_std < 20:
            d = 16
        elif exp_std < 100:
            d = 8
        else:
            d = 4
    elif n < 10000:
        if exp_std < 50:
            d = 32
        elif exp_std < 200:
            d = 16
        else:
            d = 8
    else:
        if exp_std < 100:
            d = 64
        elif exp_std < 500:
            d = 32
        else:
            d = 16
    
    # 限制d的范围
    d = max(1, min(d, exp_range // 2))
    
    return d

def simulated_annealing_optimize(values, n, initial_d=None, iterations=50, initial_temp=1000.0, alpha=0.9):
    """
    使用模拟退火算法优化d和精度选择（第一性原理：直接优化 Score = D/A）
    
    改进：
    1. 目标函数：直接优化 Score，而非分别优化 W 和 A
    2. 状态空间：同时优化 d 和所有桶的精度
    3. 接受准则：基于 Score 的改进，而非简单的温度接受
    
    参数：
    - values: 输入值
    - n: 数据个数
    - initial_d: 初始d值（如果为None，则自动选择）
    - iterations: 迭代次数
    - initial_temp: 初始温度
    - alpha: 温度衰减系数
    """
    # 确定d的候选范围
    if initial_d is None:
        initial_d = optimize_d_by_distribution(values, n)
    
    # d的候选值（在初始值附近）
    d_candidates = []
    for offset in [-4, -2, -1, 0, 1, 2, 4]:
        d = initial_d + offset
        if d >= 1 and d <= 128:
            d_candidates.append(d)
    
    if not d_candidates:
        d_candidates = [initial_d]
    
    best_score = -1.0
    best_solution = None
    best_algorithm = None
    best_d = initial_d
    
    current_d = initial_d
    current_score = -1.0
    temperature = initial_temp
    
    # 初始化当前解
    try:
        bucket_summation = BucketSummation(values, d=current_d, optimize_precisions=True)
        current_score, algorithm_str, W, P, A = evaluate_solution(bucket_summation, n)
        best_score = current_score
        best_solution = bucket_summation
        best_algorithm = algorithm_str
        best_d = current_d
    except:
        pass
    
    for i in range(iterations):
        # 尝试新的d值
        if random.random() < 0.5 and len(d_candidates) > 1:
            # 从候选值中随机选择
            new_d = random.choice(d_candidates)
        else:
            # 在当前值附近扰动
            offset = random.randint(-2, 2)
            new_d = max(1, min(128, current_d + offset))
        
        # 创建新的解决方案
        try:
            bucket_summation = BucketSummation(values, d=new_d, optimize_precisions=True)
            
            # 【关键改进】使用全局优化优化精度选择
            optimize_precisions_globally(bucket_summation, n, iterations=10)
            
            score, algorithm_str, W, P, A = evaluate_solution(bucket_summation, n)
            
            # 更新最优解（基于Score）
            if score > best_score:
                best_score = score
                # 深拷贝最优解
                import copy
                best_solution = copy.deepcopy(bucket_summation)
                best_algorithm = algorithm_str
                best_d = new_d
            
            # 接受或拒绝（基于Score改进）
            delta = score - current_score
            if delta > 0 or (current_score > 0 and temperature > 0 and math.exp(delta / temperature) > random.random()):
                current_d = new_d
                current_score = score
        except Exception as e:
            # 如果出错，跳过
            continue
        
        # 降低温度
        temperature *= alpha
        
        # 尝试优化精度选择（如果d不变）
        if random.random() < 0.3 and best_solution is not None:
            # 随机改变一些桶的精度
            buckets_to_modify = random.sample(
                list(best_solution.buckets.values()),
                min(3, len(best_solution.buckets))
            )
            
            changes = []
            for bucket in buckets_to_modify:
                if len(bucket.values) > 1:
                    old_precision = bucket.precision
                    # 尝试改变精度
                    if old_precision == 'h':
                        new_precision = random.choice(['s', 'd'])
                    elif old_precision == 's':
                        new_precision = random.choice(['h', 'd'])
                    else:
                        new_precision = random.choice(['h', 's'])
                    
                    bucket.set_precision(new_precision)
                    changes.append((bucket, old_precision))
            
            # 评估新解
            try:
                score, algorithm_str, W, P, A = evaluate_solution(best_solution, n)
                if score > best_score:
                    best_score = score
                    best_algorithm = algorithm_str
                else:
                    # 回退
                    for bucket, old_precision in changes:
                        bucket.set_precision(old_precision)
            except:
                # 回退
                for bucket, old_precision in changes:
                    bucket.set_precision(old_precision)
    
    return best_solution, best_algorithm, best_d

def solve_bucket_based(input_path, output_path, use_optimization=True):
    """
    主函数：使用桶分组算法求解（带优化）
    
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
    if use_optimization and n >= 20:
        # 使用模拟退火优化
        # 根据N调整迭代次数
        if n < 100:
            iterations = 30
        elif n < 1000:
            iterations = 20
        else:
            iterations = 10
        
        best_solution, result, best_d = simulated_annealing_optimize(
            values, n, initial_d=None, iterations=iterations
        )
        
        # 【关键修复】验证精度：如果精度A > 0.2，回退到FP64
        if result is not None and best_solution is not None:
            A = best_solution.get_accuracy_score()
            if A > 0.2:
                # 精度不够，回退到FP64
                indices = [str(i + 1) for i in range(n)]
                result = "{d:" + ",".join(indices) + "}"
        elif result is None:
            # 回退到简单FP64
            indices = [str(i + 1) for i in range(n)]
            result = "{d:" + ",".join(indices) + "}"
    else:
        # 简单策略：根据N选择d
        d = optimize_d_by_distribution(values, n)
        bucket_summation = BucketSummation(values, d=d)
        result = bucket_summation.merge_buckets()
        
        # 【关键修复】验证精度：如果精度A > 0.2，回退到FP64
        if result is not None:
            A = bucket_summation.get_accuracy_score()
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
        print("Usage: python solution_bucket_based.py <input_file> <output_file>")
        sys.exit(1)
    
    solve_bucket_based(sys.argv[1], sys.argv[2])

