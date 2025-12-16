"""
浮点数求和精度保护优化 - 两阶段方案

=== 方案概述 ===
阶段一（精度保障）：使用FP64确保达到A=0.1
阶段二（成本优化）：在保持A=0.1的前提下，贪心降级精度

=== 核心原理 ===
1. A=0.1 的条件：相对误差 ≤ 10^-20
   - 这意味着 |S_c - S_e| / max(|S_e|, 10^-200) ≤ 10^-20
   - 实际上就是要求S_c尽可能接近S_e

2. 成本计算：W = Σ(操作数 × 精度权重)
   - FP16: 权重1, FP32: 权重2, FP64: 权重4
   - P = 内存惩罚（索引跳跃产生）

3. 得分公式：Score = D/A
   - C = (W + P) / (N - 1)
   - D = 10 / √(C + 0.5)

=== 策略详解 ===
策略1 - 顺序优化：按绝对值从小到大排序，减少大数吃小数
策略2 - Kahan求和：使用补偿求和减少累积误差
策略3 - 精度降级：在保证A=0.1的前提下，从FP64→FP32→FP16
策略4 - 分块求和：16元素一块，减少内存惩罚P
"""
import sys
import struct
import math
from decimal import Decimal, getcontext
from typing import List, Tuple, Optional

# 高精度设置
getcontext().prec = 50

# ======================== 常量定义 ========================
FP16_MAX = 65504.0
FP16_MIN = 6.103515625e-5
FP16_INT_PRECISE = 2048       # FP16精确表示整数上限
FP32_MAX = 3.4028235e+38
FP32_INT_PRECISE = 16777216   # FP32精确表示整数上限
MIN_VAL = 1e-20
TARGET_A = 0.1
A_TOLERANCE = 0.001           # A值容忍度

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

def compute_score(W: float, P: float, A: float, n: int) -> float:
    """计算得分"""
    if A <= 0 or not math.isfinite(A):
        return 0.0
    C = (W + P) / (n - 1) if n > 1 else W + P
    D = 10.0 / math.sqrt(C + 0.5)
    return D / A

# ======================== 数据分析器 ========================
class DataAnalyzer:
    """分析输入数据特征"""
    
    def __init__(self, values: List[float]):
        self.values = values
        self.n = len(values)
        self.analyze()
    
    def analyze(self):
        if self.n == 0:
            self.max_abs = 0
            self.min_abs = 0
            self.total_sum = 0
            self.abs_sum = 0
            self.dynamic_range = 1
            self.fp16_safe = True
            self.fp32_safe = True
            return
        
        abs_vals = [abs(v) for v in self.values]
        non_zero = [v for v in abs_vals if v > 0]
        
        self.max_abs = max(abs_vals)
        self.min_abs = min(non_zero) if non_zero else 0
        self.total_sum = sum(self.values)
        self.abs_sum = sum(abs_vals)
        self.dynamic_range = self.max_abs / self.min_abs if self.min_abs > 0 else float('inf')
        
        # 安全性检查
        self.fp16_safe = self.max_abs <= FP16_MAX and self.abs_sum <= FP16_MAX * 10
        self.fp32_safe = self.max_abs <= FP32_MAX
        
        # 检查是否都是简单值（整数或2的幂次）
        self.simple_count = 0
        for v in self.values:
            if v == 0:
                self.simple_count += 1
            elif v == int(v) and abs(v) <= FP16_INT_PRECISE:
                self.simple_count += 1
            elif v > 0:
                log2 = math.log2(v) if v > 0 else 0
                if abs(log2 - round(log2)) < 1e-10:
                    self.simple_count += 1
        
        self.simple_ratio = self.simple_count / self.n if self.n > 0 else 0
    
    def recommend_strategy(self) -> str:
        """推荐策略"""
        if self.simple_ratio > 0.8 and self.fp16_safe and self.dynamic_range < 100:
            return "aggressive_fp16"
        elif self.fp16_safe and self.dynamic_range < 1000:
            return "mixed_precision"
        else:
            return "conservative_fp64"

# ======================== 阶段一：FP64精度保障 ========================
class Phase1_FP64Solver:
    """
    阶段一：使用FP64确保达到A=0.1
    策略：按绝对值排序 + 线性累加
    """
    
    def __init__(self, values: List[float], indices: List[int]):
        self.values = values
        self.indices = indices
        self.n = len(values)
        self.S_e = compute_exact_sum(values)
    
    def solve(self) -> Tuple[str, float, float]:
        """返回(表达式, A值, 成本W)"""
        if self.n == 0:
            return "", float('inf'), 0
        if self.n == 1:
            return str(self.indices[0]), 0.1, 0
        
        # 按绝对值排序
        pairs = sorted(zip(self.values, self.indices), key=lambda x: abs(x[0]))
        sorted_indices = [p[1] for p in pairs]
        
        # 构建线性表达式：{d:{d:{d:1,2},3},4}
        expr = str(sorted_indices[0])
        for idx in sorted_indices[1:]:
            expr = f"{{d:{expr},{idx}}}"
        
        # 计算A值
        # 模拟求和
        S_c = 0.0
        for p in pairs:
            S_c += p[0]
        
        A = compute_A(S_c, self.S_e)
        W = (self.n - 1) * 4  # 全FP64
        
        return expr, A, W

# ======================== 阶段二：精度降级优化 ========================
class Phase2_PrecisionOptimizer:
    """
    阶段二：在保持A=0.1的前提下降级精度
    使用线段树结构，支持动态精度调整
    """
    
    def __init__(self, values: List[float], indices: List[int]):
        self.values = values
        self.indices = indices
        self.n = len(values)
        self.S_e = compute_exact_sum(values)
        
        # 线段树
        self.tree_size = 1
        while self.tree_size < self.n:
            self.tree_size <<= 1
        
        self.nodes = None
        self.precision_map = {}  # node_idx -> precision ('h', 's', 'd')
    
    def build_tree(self, sorted_values: List[float], sorted_indices: List[int]):
        """构建线段树"""
        # 节点存储: (real_sum, proposed_sum, compensator, precision, cnt_h, cnt_s, cnt_d)
        self.nodes = {}
        self.sorted_values = sorted_values
        self.sorted_indices = sorted_indices
        
        # 初始化叶子
        for i in range(self.n):
            idx = self.tree_size + i
            self.nodes[idx] = {
                'real_sum': sorted_values[i],
                'proposed_sum': sorted_values[i],
                'compensator': 0.0,
                'precision': 'd',
                'cnt': {'h': 0, 's': 0, 'd': 0},
                'valid': True,
                'leaf_idx': sorted_indices[i]
            }
        
        # 自底向上构建
        for i in range(self.tree_size - 1, 0, -1):
            left_idx = i << 1
            right_idx = (i << 1) | 1
            left = self.nodes.get(left_idx)
            right = self.nodes.get(right_idx)
            
            if not left or not left.get('valid'):
                if right and right.get('valid'):
                    self.nodes[i] = right.copy()
                else:
                    self.nodes[i] = {'valid': False}
            elif not right or not right.get('valid'):
                self.nodes[i] = left.copy()
            else:
                # 合并
                self.nodes[i] = self._combine(left, right, 'd')
    
    def _kahan_add(self, a_sum, a_comp, b_sum, b_comp, prec):
        """精度感知的Kahan求和"""
        total = a_sum + a_comp + b_sum + b_comp
        if prec == 'h':
            result = to_fp16(total)
            comp = to_fp16(total - result)
        elif prec == 's':
            result = to_fp32(total)
            comp = to_fp32(total - result)
        else:
            # FP64 Kahan
            y = (b_sum + b_comp) - a_comp
            t = a_sum + y
            result = t
            comp = (t - a_sum) - y
        return result, comp
    
    def _combine(self, left, right, prec):
        """合并两个节点"""
        proposed_sum, compensator = self._kahan_add(
            left['proposed_sum'], left['compensator'],
            right['proposed_sum'], right['compensator'],
            prec
        )
        
        cnt = {k: left['cnt'][k] + right['cnt'][k] for k in ['h', 's', 'd']}
        cnt[prec] += 1
        
        return {
            'real_sum': left['real_sum'] + right['real_sum'],
            'proposed_sum': proposed_sum,
            'compensator': compensator,
            'precision': prec,
            'cnt': cnt,
            'valid': True
        }
    
    def _update_node(self, idx, new_prec):
        """更新节点精度并向上传播"""
        if idx >= self.tree_size:
            return  # 叶子节点不变
        
        left = self.nodes.get(idx << 1)
        right = self.nodes.get((idx << 1) | 1)
        
        if left and left.get('valid') and right and right.get('valid'):
            self.nodes[idx] = self._combine(left, right, new_prec)
        
        # 向上传播
        curr = idx >> 1
        while curr > 0:
            left = self.nodes.get(curr << 1)
            right = self.nodes.get((curr << 1) | 1)
            if left and left.get('valid') and right and right.get('valid'):
                self.nodes[curr] = self._combine(left, right, self.nodes[curr]['precision'])
            curr >>= 1
    
    def _get_current_A(self):
        """获取当前A值"""
        root = self.nodes.get(1)
        if not root or not root.get('valid'):
            return float('inf')
        
        S_c = root['proposed_sum'] + root['compensator']
        if root['precision'] == 'h':
            S_c = to_fp16(S_c)
        elif root['precision'] == 's':
            S_c = to_fp32(S_c)
        
        return compute_A(S_c, self.S_e)
    
    def _get_current_W(self):
        """获取当前成本W"""
        root = self.nodes.get(1)
        if not root:
            return 0
        cnt = root.get('cnt', {'h': 0, 's': 0, 'd': 0})
        return cnt['h'] * 1 + cnt['s'] * 2 + cnt['d'] * 4
    
    def _is_safe_downgrade(self, node, target_prec):
        """检查降级是否安全"""
        val = abs(node['real_sum'])
        
        if target_prec == 'h':
            if val > FP16_MAX:
                return False
            if val > FP16_INT_PRECISE:
                return False
            # 检查转换误差
            if val > 0:
                converted = to_fp16(node['real_sum'])
                if abs(converted) == float('inf'):
                    return False
                rel_err = abs(converted - node['real_sum']) / max(val, 1e-300)
                if rel_err > 1e-4:
                    return False
            return True
        
        elif target_prec == 's':
            if val > FP32_MAX:
                return False
            return True
        
        return True
    
    def optimize(self) -> Tuple[str, float, float]:
        """执行优化，返回(表达式, A值, 成本W)"""
        if self.n <= 1:
            return str(self.indices[0]) if self.n == 1 else "", 0.1, 0
        
        # 按绝对值排序
        pairs = sorted(zip(self.values, self.indices), key=lambda x: abs(x[0]))
        sorted_values = [p[0] for p in pairs]
        sorted_indices = [p[1] for p in pairs]
        
        # 构建FP64树
        self.build_tree(sorted_values, sorted_indices)
        
        initial_A = self._get_current_A()
        
        # 只有A接近0.1时才尝试降级
        if abs(initial_A - TARGET_A) > A_TOLERANCE:
            # 直接返回FP64结果
            return self._build_expression(), initial_A, self._get_current_W()
        
        # 贪心降级：自底向上
        for idx in range(self.tree_size - 1, 0, -1):
            node = self.nodes.get(idx)
            if not node or not node.get('valid'):
                continue
            
            current_prec = node['precision']
            current_A = self._get_current_A()
            current_W = self._get_current_W()
            
            # 保存当前状态
            saved_nodes = {k: v.copy() if isinstance(v, dict) else v 
                          for k, v in self.nodes.items()}
            
            # 尝试 FP64 -> FP32
            if current_prec == 'd':
                if self._is_safe_downgrade(node, 's'):
                    self._update_node(idx, 's')
                    new_A = self._get_current_A()
                    
                    if abs(new_A - TARGET_A) <= A_TOLERANCE:
                        current_prec = 's'
                    else:
                        # 回滚
                        self.nodes = saved_nodes
            
            # 尝试 FP32 -> FP16
            if current_prec == 's':
                saved_nodes = {k: v.copy() if isinstance(v, dict) else v 
                              for k, v in self.nodes.items()}
                
                if self._is_safe_downgrade(self.nodes[idx], 'h'):
                    self._update_node(idx, 'h')
                    new_A = self._get_current_A()
                    
                    if abs(new_A - TARGET_A) <= A_TOLERANCE:
                        pass  # 保持
                    else:
                        self.nodes = saved_nodes
        
        return self._build_expression(), self._get_current_A(), self._get_current_W()
    
    def _build_expression(self) -> str:
        """构建表达式"""
        def build(idx):
            if idx >= self.tree_size:
                leaf_i = idx - self.tree_size
                if leaf_i < self.n:
                    return str(self.sorted_indices[leaf_i])
                return ""
            
            node = self.nodes.get(idx)
            if not node or not node.get('valid'):
                return ""
            
            left = build(idx << 1)
            right = build((idx << 1) | 1)
            
            if not left and not right:
                return ""
            if not left:
                return right
            if not right:
                return left
            
            prec = node['precision']
            return f"{{{prec}:{left},{right}}}"
        
        return build(1)

# ======================== 综合求解器 ========================
def solve(values: List[float], indices: List[int] = None) -> str:
    """
    综合求解器
    1. 先用阶段一确保A=0.1
    2. 再用阶段二优化成本
    """
    n = len(values)
    if n == 0:
        return ""
    if n == 1:
        return str(indices[0] if indices else 1)
    
    if indices is None:
        indices = list(range(1, n + 1))
    
    analyzer = DataAnalyzer(values)
    strategy = analyzer.recommend_strategy()
    
    # 阶段一：FP64基准
    phase1 = Phase1_FP64Solver(values, indices)
    expr1, A1, W1 = phase1.solve()
    
    # 如果阶段一就达标，尝试阶段二优化
    if abs(A1 - TARGET_A) <= A_TOLERANCE:
        phase2 = Phase2_PrecisionOptimizer(values, indices)
        expr2, A2, W2 = phase2.optimize()
        
        # 选择更好的方案
        if abs(A2 - TARGET_A) <= A_TOLERANCE and W2 < W1:
            return expr2
    
    return expr1

# ======================== 主函数 ========================
def main():
    if len(sys.argv) != 3:
        print("Usage: python solution_two_phase.py <input> <output>", file=sys.stderr)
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
        sys.stderr.write(f"Error: {str(e)}\n")
        # 兜底
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            result = str(1)
            for i in range(2, n + 1):
                result = f"{{d:{result},{i}}}"
            f.write(result + '\n')

if __name__ == "__main__":
    main()

