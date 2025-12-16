"""
浮点数求和精度保护优化 - 分组SA方案

核心思路：
1. 数据分组：按指数级 + 正负 + 尾数特征
2. 组内排序：按绝对值从小到大
3. SA选择精度：在保证A=0.1的前提下，最小化W

优化点：
- 不优化P（对得分影响很小）
- A是第一优先级，W是第二优先级
- 使用分层求和减少误差传播
"""
import sys
import struct
import math
import random
from decimal import Decimal, getcontext
from typing import List, Tuple, Dict, Optional

# 高精度设置
getcontext().prec = 50
random.seed(42)

# ======================== 常量 ========================
FP16_MAX = 65504.0
FP16_MIN = 6.103515625e-5
FP16_INT_PRECISE = 2048
FP32_MAX = 3.4028235e+38
MIN_VAL = 1e-20
TARGET_A = 0.1
A_TOLERANCE = 0.001  # A值容忍度

# 精度权重
WEIGHT = {'h': 1, 's': 2, 'd': 4}

# ======================== 工具函数 ========================
def to_fp16(x: float) -> float:
    """转换为FP16"""
    try:
        return struct.unpack('e', struct.pack('e', x))[0]
    except:
        return float('inf') if x > 0 else float('-inf')

def to_fp32(x: float) -> float:
    """转换为FP32"""
    try:
        return struct.unpack('f', struct.pack('f', x))[0]
    except:
        return float('inf') if x > 0 else float('-inf')

def compute_exact_sum(values: List[float]) -> float:
    """使用高精度计算精确和"""
    try:
        return float(sum(Decimal(str(v)) for v in values))
    except:
        return sum(values)

def compute_A(S_c: float, S_e: float) -> float:
    """计算评价函数A"""
    if not math.isfinite(S_c) or not math.isfinite(S_e):
        return float('inf')
    abs_err = abs(S_c - S_e)
    denom = max(abs(S_e), 1e-200)
    rel_err = max(abs_err / denom, MIN_VAL)
    return rel_err ** 0.05

def get_exponent(x: float) -> int:
    """获取浮点数的指数部分"""
    if x == 0:
        return -1000  # 特殊标记零值
    return int(math.floor(math.log2(abs(x))))

def can_fp16_represent_exactly(x: float) -> bool:
    """检查FP16是否能精确表示"""
    if x == 0:
        return True
    if abs(x) > FP16_MAX or abs(x) < FP16_MIN:
        return False
    # 检查是否是整数且在范围内
    if x == int(x) and abs(x) <= FP16_INT_PRECISE:
        return True
    # 检查是否是2的幂次
    if x > 0:
        log2_x = math.log2(x)
        if abs(log2_x - round(log2_x)) < 1e-10:
            return True
    # 检查转换误差
    return to_fp16(x) == x

# ======================== 分组策略 ========================
class DataGroup:
    """数据分组"""
    def __init__(self, group_id: str):
        self.group_id = group_id
        self.indices: List[int] = []  # 原始索引（1-based）
        self.values: List[float] = []
        self.precision = 'd'  # 默认FP64
    
    def add(self, idx: int, val: float):
        self.indices.append(idx)
        self.values.append(val)
    
    def sort_by_abs(self):
        """按绝对值排序"""
        pairs = sorted(zip(self.values, self.indices), key=lambda x: abs(x[0]))
        self.values = [p[0] for p in pairs]
        self.indices = [p[1] for p in pairs]
    
    def get_sum(self) -> float:
        """计算组内和"""
        return sum(self.values)
    
    def get_max_abs(self) -> float:
        """获取最大绝对值"""
        return max(abs(v) for v in self.values) if self.values else 0
    
    def can_use_fp16(self) -> bool:
        """检查是否可以安全使用FP16"""
        if not self.values:
            return True
        max_abs = self.get_max_abs()
        sum_abs = sum(abs(v) for v in self.values)
        # 检查范围
        if max_abs > FP16_MAX or sum_abs > FP16_MAX:
            return False
        # 检查所有值是否能被FP16精确表示
        return all(can_fp16_represent_exactly(v) for v in self.values)
    
    def can_use_fp32(self) -> bool:
        """检查是否可以安全使用FP32"""
        max_abs = self.get_max_abs()
        return max_abs <= FP32_MAX

def create_groups(values: List[float], indices: List[int]) -> List[DataGroup]:
    """
    创建数据分组
    分组策略：指数级 + 正负
    """
    groups: Dict[str, DataGroup] = {}
    
    for i, (val, idx) in enumerate(zip(values, indices)):
        # 确定符号
        if val == 0:
            sign = 'z'  # 零
        elif val > 0:
            sign = 'p'  # 正
        else:
            sign = 'n'  # 负
        
        # 确定指数级（以4为步长分组，减少组数）
        if val != 0:
            exp = get_exponent(val)
            exp_group = exp // 4  # 每4个指数级一组
        else:
            exp_group = 0
        
        # 生成组ID
        group_id = f"{sign}_{exp_group}"
        
        if group_id not in groups:
            groups[group_id] = DataGroup(group_id)
        
        groups[group_id].add(idx, val)
    
    # 转换为列表并排序
    group_list = list(groups.values())
    
    # 对每个组内部按绝对值排序
    for g in group_list:
        g.sort_by_abs()
    
    # 组间按绝对值和排序（小的先处理）
    group_list.sort(key=lambda g: sum(abs(v) for v in g.values))
    
    return group_list

# ======================== 求和计算 ========================
def sum_with_precision(values: List[float], precision: str) -> float:
    """使用指定精度求和"""
    result = 0.0
    for v in values:
        if precision == 'h':
            result = to_fp16(to_fp16(result) + to_fp16(v))
        elif precision == 's':
            result = to_fp32(to_fp32(result) + to_fp32(v))
        else:
            result = result + v
    return result

def compute_final_sum(groups: List[DataGroup], merge_precision: str = 'd') -> float:
    """
    计算最终和
    1. 先计算每个组的和（使用组的精度）
    2. 再合并所有组的和（使用merge_precision）
    """
    group_sums = []
    for g in groups:
        if g.values:
            group_sum = sum_with_precision(g.values, g.precision)
            group_sums.append(group_sum)
    
    # 合并组和
    result = 0.0
    for s in group_sums:
        if merge_precision == 'h':
            result = to_fp16(to_fp16(result) + to_fp16(s))
        elif merge_precision == 's':
            result = to_fp32(to_fp32(result) + to_fp32(s))
        else:
            result = result + s
    
    return result

def compute_total_W(groups: List[DataGroup], merge_precision: str = 'd') -> int:
    """计算总成本W"""
    W = 0
    for g in groups:
        if len(g.values) > 1:
            W += (len(g.values) - 1) * WEIGHT[g.precision]
    
    # 组间合并成本
    num_groups = sum(1 for g in groups if g.values)
    if num_groups > 1:
        W += (num_groups - 1) * WEIGHT[merge_precision]
    
    return W

# ======================== SA优化 ========================
class SAOptimizer:
    """模拟退火优化器"""
    
    def __init__(self, groups: List[DataGroup], S_e: float, n: int):
        self.groups = groups
        self.S_e = S_e
        self.n = n
        self.merge_precision = 'd'  # 组间合并精度
        
        # SA参数
        self.T_init = 1.0
        self.T_min = 0.001
        self.alpha = 0.95
        self.max_iter_per_temp = 50
    
    def evaluate(self) -> Tuple[float, float, float]:
        """评估当前配置，返回(A, W, Score)"""
        S_c = compute_final_sum(self.groups, self.merge_precision)
        A = compute_A(S_c, self.S_e)
        W = compute_total_W(self.groups, self.merge_precision)
        
        if A > TARGET_A + A_TOLERANCE or not math.isfinite(A):
            return A, W, -float('inf')  # 不满足A约束
        
        C = W / (self.n - 1) if self.n > 1 else W
        D = 10.0 / math.sqrt(C + 0.5)
        score = D / A
        
        return A, W, score
    
    def get_neighbor(self) -> Tuple[int, str, str]:
        """
        生成邻域操作
        返回: (group_idx, old_precision, new_precision)
        """
        # 随机选择一个组或合并精度
        if random.random() < 0.2:
            # 修改合并精度
            old_prec = self.merge_precision
            candidates = ['h', 's', 'd']
            candidates.remove(old_prec)
            new_prec = random.choice(candidates)
            return -1, old_prec, new_prec
        else:
            # 修改某个组的精度
            valid_groups = [i for i, g in enumerate(self.groups) if len(g.values) > 1]
            if not valid_groups:
                return -1, self.merge_precision, self.merge_precision
            
            idx = random.choice(valid_groups)
            old_prec = self.groups[idx].precision
            candidates = ['h', 's', 'd']
            candidates.remove(old_prec)
            new_prec = random.choice(candidates)
            return idx, old_prec, new_prec
    
    def apply_move(self, group_idx: int, new_prec: str):
        """应用邻域操作"""
        if group_idx == -1:
            self.merge_precision = new_prec
        else:
            self.groups[group_idx].precision = new_prec
    
    def optimize(self) -> Tuple[float, float, float]:
        """执行SA优化"""
        # 初始化：所有组使用FP64
        for g in self.groups:
            g.precision = 'd'
        self.merge_precision = 'd'
        
        current_A, current_W, current_score = self.evaluate()
        best_A, best_W, best_score = current_A, current_W, current_score
        best_config = self._save_config()
        
        T = self.T_init
        
        while T > self.T_min:
            for _ in range(self.max_iter_per_temp):
                # 生成邻域
                group_idx, old_prec, new_prec = self.get_neighbor()
                
                # 应用操作
                self.apply_move(group_idx, new_prec)
                
                # 评估
                new_A, new_W, new_score = self.evaluate()
                
                # 接受准则
                delta = new_score - current_score
                if new_score > current_score or (new_score > -float('inf') and random.random() < math.exp(delta / T)):
                    current_A, current_W, current_score = new_A, new_W, new_score
                    
                    if current_score > best_score:
                        best_A, best_W, best_score = current_A, current_W, current_score
                        best_config = self._save_config()
                else:
                    # 回滚
                    self.apply_move(group_idx, old_prec)
            
            T *= self.alpha
        
        # 恢复最佳配置
        self._restore_config(best_config)
        
        return best_A, best_W, best_score
    
    def _save_config(self) -> dict:
        """保存当前配置"""
        return {
            'group_precisions': [g.precision for g in self.groups],
            'merge_precision': self.merge_precision
        }
    
    def _restore_config(self, config: dict):
        """恢复配置"""
        for i, g in enumerate(self.groups):
            g.precision = config['group_precisions'][i]
        self.merge_precision = config['merge_precision']

# ======================== 贪心初始化 ========================
def greedy_init(groups: List[DataGroup], S_e: float, n: int):
    """
    贪心初始化：从FP64开始，尝试降级每个组
    """
    merge_prec = 'd'
    
    def evaluate_current():
        S_c = compute_final_sum(groups, merge_prec)
        A = compute_A(S_c, S_e)
        W = compute_total_W(groups, merge_prec)
        if A > TARGET_A + A_TOLERANCE:
            return A, W, -float('inf')
        C = W / (n - 1) if n > 1 else W
        D = 10.0 / math.sqrt(C + 0.5)
        return A, W, D / A
    
    # 所有组初始化为FP64
    for g in groups:
        g.precision = 'd'
    
    current_A, current_W, current_score = evaluate_current()
    
    # 尝试降级每个组
    for g in groups:
        if len(g.values) <= 1:
            continue
        
        # 尝试FP32
        if g.can_use_fp32():
            old_prec = g.precision
            g.precision = 's'
            new_A, new_W, new_score = evaluate_current()
            
            if new_A <= TARGET_A + A_TOLERANCE and new_score >= current_score:
                current_A, current_W, current_score = new_A, new_W, new_score
                
                # 继续尝试FP16
                if g.can_use_fp16():
                    g.precision = 'h'
                    new_A, new_W, new_score = evaluate_current()
                    
                    if new_A <= TARGET_A + A_TOLERANCE and new_score >= current_score:
                        current_A, current_W, current_score = new_A, new_W, new_score
                    else:
                        g.precision = 's'  # 回滚到FP32
            else:
                g.precision = old_prec  # 回滚到FP64
    
    return merge_prec

# ======================== 表达式生成 ========================
def build_expression(groups: List[DataGroup], merge_precision: str) -> str:
    """
    构建表达式
    结构：{merge_prec:{group1},{group2},...}
    每个group：{group_prec:idx1,idx2,...}
    """
    group_exprs = []
    
    for g in groups:
        if not g.values:
            continue
        
        if len(g.values) == 1:
            group_exprs.append(str(g.indices[0]))
        else:
            idx_str = ','.join(str(i) for i in g.indices)
            group_exprs.append(f"{{{g.precision}:{idx_str}}}")
    
    if len(group_exprs) == 0:
        return ""
    elif len(group_exprs) == 1:
        return group_exprs[0]
    else:
        return f"{{{merge_precision}:{','.join(group_exprs)}}}"

# ======================== 主求解函数 ========================
def solve(values: List[float], indices: List[int] = None) -> str:
    """主求解函数"""
    n = len(values)
    if n == 0:
        return ""
    if n == 1:
        return str(indices[0] if indices else 1)
    
    if indices is None:
        indices = list(range(1, n + 1))
    
    # 计算精确和
    S_e = compute_exact_sum(values)
    
    # 创建分组
    groups = create_groups(values, indices)
    
    # 贪心初始化
    merge_prec = greedy_init(groups, S_e, n)
    
    # SA优化（仅当N较小时使用，大N时贪心足够）
    if n <= 500:
        optimizer = SAOptimizer(groups, S_e, n)
        optimizer.merge_precision = merge_prec
        A, W, score = optimizer.optimize()
        merge_prec = optimizer.merge_precision
    
    # 生成表达式
    return build_expression(groups, merge_prec)

# ======================== 主函数 ========================
def main():
    if len(sys.argv) != 3:
        print("Usage: python solution_grouped_sa.py <input> <output>", file=sys.stderr)
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    try:
        with open(input_path, 'r') as f:
            tokens = f.read().split()
        
        if not tokens:
            return
        
        n = int(tokens[0])
        
        if n == 0:
            with open(output_path, 'w') as f:
                f.write("0\n")
            return
        
        if n == 1:
            with open(output_path, 'w') as f:
                f.write("1\n")
            return
        
        values = [float(tokens[i+1]) for i in range(n)]
        indices = list(range(1, n + 1))
        
        result = solve(values, indices)
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
    
    except Exception as e:
        import traceback
        sys.stderr.write(f"Error: {str(e)}\n")
        traceback.print_exc(file=sys.stderr)
        # 兜底：简单线性FP64
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            result = str(1)
            for i in range(2, n + 1):
                result = f"{{d:{result},{i}}}"
            f.write(result + '\n')

if __name__ == "__main__":
    main()

