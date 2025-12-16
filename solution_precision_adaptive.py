"""
浮点数求和精度保护优化 - 自适应精度方案

策略：
1. 阶段一（精度优先）：使用FP64 + Kahan求和，确保达到A=0.1
2. 阶段二（成本优化）：在保持A=0.1的前提下，贪心降级精度（FP64→FP32→FP16）
3. 同时考虑P（内存惩罚）：优化访问顺序，减少索引跳跃

核心算法：
- 使用线段树结构，支持动态精度选择
- Kahan求和减少累积误差
- 贪心降级：自底向上尝试降低精度
"""
import sys
import struct
import math
from decimal import Decimal, getcontext

# 设置高精度计算
getcontext().prec = 50

# ======================== 精度常量 ========================
FP16_MAX = 65504.0          # FP16最大正常数
FP16_MIN = 6.103515625e-5   # FP16最小正常数
FP16_INT_MAX = 2048         # FP16能精确表示的最大整数
FP32_MAX = 3.4028235e+38    # FP32最大正常数
FP32_INT_MAX = 16777216     # FP32能精确表示的最大整数

# 精度权重（成本计算）
WEIGHT = {'h': 1, 's': 2, 'd': 4}
MIN_VAL = 1e-20

# ======================== 精度转换工具 ========================
def float_to_fp16(x):
    """FP64 → FP16"""
    try:
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

def float_to_fp32(x):
    """FP64 → FP32"""
    try:
        packed = struct.pack('f', x)
        return struct.unpack('f', packed)[0]
    except (OverflowError, struct.error):
        return float('inf') if x > 0 else float('-inf')

def compute_S_e(values):
    """使用高精度计算精确和"""
    try:
        decimal_sum = sum(Decimal(str(v)) for v in values)
        return float(decimal_sum)
    except:
        return sum(values)

def compute_A(S_c, S_e):
    """计算评价函数A"""
    if not math.isfinite(S_c) or not math.isfinite(S_e):
        return float('inf')
    numerator = abs(S_c - S_e)
    denominator = max(abs(S_e), 1e-200)
    rel_error = numerator / denominator
    inner_max = max(rel_error, MIN_VAL)
    return math.pow(inner_max, 0.05)

# ======================== 节点结构 ========================
class TreeNode:
    """线段树节点"""
    def __init__(self, real_sum=0.0, proposed_sum=0.0, precision=2, idx=-1):
        self.real_sum = real_sum          # FP64精确值（用于验证）
        self.proposed_sum = proposed_sum  # 当前精度下的值
        self.compensator = 0.0            # Kahan补偿器
        self.precision = precision        # 0=FP16, 1=FP32, 2=FP64
        self.idx = idx                    # 原始索引（叶子节点）
        self.cnt = [0, 0, 0]             # [FP16操作数, FP32操作数, FP64操作数]
        self.valid = False                # 是否有效
    
    def copy(self):
        node = TreeNode(self.real_sum, self.proposed_sum, self.precision, self.idx)
        node.compensator = self.compensator
        node.cnt = self.cnt.copy()
        node.valid = self.valid
        return node

# ======================== Kahan求和 ========================
def kahan_add(a_sum, a_comp, b_sum, b_comp, precision):
    """精度感知的Kahan求和"""
    if precision == 0:  # FP16
        total = a_sum + a_comp + b_sum + b_comp
        result = float_to_fp16(total)
        comp = float_to_fp16(total - result)
        return result, comp
    elif precision == 1:  # FP32
        total = a_sum + a_comp + b_sum + b_comp
        result = float_to_fp32(total)
        comp = float_to_fp32(total - result)
        return result, comp
    else:  # FP64
        # 标准Kahan求和
        y = (b_sum + b_comp) - a_comp
        t = a_sum + y
        comp = (t - a_sum) - y
        return t, comp

def combine_nodes(left, right, precision):
    """合并两个节点"""
    result = TreeNode()
    
    if not left.valid and not right.valid:
        return result
    if not left.valid:
        return right.copy()
    if not right.valid:
        return left.copy()
    
    result.valid = True
    result.precision = precision
    result.real_sum = left.real_sum + right.real_sum
    result.cnt = [left.cnt[i] + right.cnt[i] for i in range(3)]
    result.cnt[precision] += 1
    
    # Kahan求和
    result.proposed_sum, result.compensator = kahan_add(
        left.proposed_sum, left.compensator,
        right.proposed_sum, right.compensator,
        precision
    )
    
    return result

# ======================== 线段树 ========================
class SegmentTree:
    def __init__(self, values, original_indices):
        """
        初始化线段树
        values: 数值列表
        original_indices: 对应的原始索引（1-based）
        """
        self.n = len(values)
        if self.n == 0:
            self.tree = []
            return
        
        # 扩展到2的幂次
        self.leaf_start = 1
        while self.leaf_start < self.n:
            self.leaf_start <<= 1
        
        self.tree = [TreeNode() for _ in range(self.leaf_start << 1)]
        
        # 初始化叶子节点
        for i in range(self.n):
            idx = self.leaf_start + i
            self.tree[idx] = TreeNode(
                real_sum=values[i],
                proposed_sum=values[i],
                precision=2,  # 默认FP64
                idx=original_indices[i]
            )
            self.tree[idx].valid = True
        
        # 自底向上构建
        for i in range(self.leaf_start - 1, 0, -1):
            left = self.tree[i << 1]
            right = self.tree[(i << 1) | 1]
            self.tree[i] = combine_nodes(left, right, 2)  # 默认FP64
    
    def update_precision(self, idx, new_precision):
        """更新节点精度并向上传播"""
        old_node = self.tree[idx].copy()
        
        # 重新合并子节点
        left = self.tree[idx << 1]
        right = self.tree[(idx << 1) | 1]
        self.tree[idx] = combine_nodes(left, right, new_precision)
        
        # 向上传播
        curr = idx >> 1
        while curr > 0:
            left = self.tree[curr << 1]
            right = self.tree[(curr << 1) | 1]
            self.tree[curr] = combine_nodes(left, right, self.tree[curr].precision)
            curr >>= 1
        
        return old_node
    
    def get_score(self, S_e):
        """计算当前得分"""
        if not self.tree or not self.tree[1].valid:
            return 0.0
        
        root = self.tree[1]
        S_c = root.proposed_sum + root.compensator
        
        # 转换到根节点精度
        if root.precision == 0:
            S_c = float_to_fp16(S_c)
        elif root.precision == 1:
            S_c = float_to_fp32(S_c)
        
        A = compute_A(S_c, S_e)
        if not math.isfinite(A) or A <= 0:
            return 0.0
        
        W = sum(root.cnt[i] * [1, 2, 4][i] for i in range(3))
        C = W / (self.n - 1) if self.n > 1 else W
        D = 10.0 / math.sqrt(C + 0.5)
        
        return D / A
    
    def get_A(self, S_e):
        """获取当前A值"""
        if not self.tree or not self.tree[1].valid:
            return float('inf')
        
        root = self.tree[1]
        S_c = root.proposed_sum + root.compensator
        
        if root.precision == 0:
            S_c = float_to_fp16(S_c)
        elif root.precision == 1:
            S_c = float_to_fp32(S_c)
        
        return compute_A(S_c, S_e)

# ======================== 精度安全检查 ========================
def is_safe_for_precision(node, target_precision):
    """检查降级是否安全"""
    val = abs(node.real_sum)
    
    if target_precision == 0:  # FP16
        # 检查范围
        if val > FP16_MAX or val > FP16_INT_MAX:
            return False
        # 检查转换精度
        if val > 0 and float_to_fp16(node.real_sum) != node.real_sum:
            # 允许一定的转换误差
            rel_err = abs(float_to_fp16(node.real_sum) - node.real_sum) / max(val, 1e-300)
            if rel_err > 1e-3:  # 转换误差超过0.1%
                return False
        return True
    
    elif target_precision == 1:  # FP32
        if val > FP32_MAX:
            return False
        # FP32通常是安全的
        return True
    
    return True

# ======================== 数据分析 ========================
def analyze_data(values):
    """分析数据特征，决定优化策略"""
    n = len(values)
    if n == 0:
        return {}
    
    abs_values = [abs(v) for v in values]
    non_zero = [v for v in abs_values if v > 0]
    
    result = {
        'n': n,
        'max_abs': max(abs_values),
        'min_abs': min(non_zero) if non_zero else 0,
        'sum_abs': sum(abs_values),
        'total_sum': sum(values),
        'dynamic_range': 0,
        'fp16_safe': True,
        'fp32_safe': True,
        'all_powers_of_2': True,
        'simple_ratio': 0.0,
    }
    
    if non_zero:
        result['dynamic_range'] = result['max_abs'] / result['min_abs']
    
    # 检查FP16/FP32安全性
    if result['max_abs'] > FP16_MAX or result['sum_abs'] > FP16_MAX:
        result['fp16_safe'] = False
    if result['max_abs'] > FP32_MAX:
        result['fp32_safe'] = False
    
    # 检查是否都是2的幂次（FP16精确表示）
    simple_count = 0
    for v in values:
        if v == 0:
            simple_count += 1
        elif v == int(v) and abs(v) <= FP16_INT_MAX:
            simple_count += 1
        else:
            # 检查是否是2的幂次
            if v > 0:
                log2_v = math.log2(v)
                if abs(log2_v - round(log2_v)) < 1e-10:
                    simple_count += 1
                else:
                    result['all_powers_of_2'] = False
            else:
                result['all_powers_of_2'] = False
    
    result['simple_ratio'] = simple_count / n if n > 0 else 0
    
    return result

# ======================== 主求解器 ========================
def solve_adaptive(values, original_indices=None):
    """
    自适应精度求解
    返回: (表达式字符串, 得分, A值)
    """
    n = len(values)
    if n == 0:
        return "", 0, float('inf')
    if n == 1:
        return str(original_indices[0] if original_indices else 1), float('inf'), 0.1
    
    if original_indices is None:
        original_indices = list(range(1, n + 1))
    
    # 计算精确和
    S_e = compute_S_e(values)
    
    # 数据分析
    data_info = analyze_data(values)
    
    # 阶段一：构建FP64树
    # 按绝对值排序，减少大数吃小数
    sorted_pairs = sorted(zip(values, original_indices), key=lambda x: abs(x[0]))
    sorted_values = [p[0] for p in sorted_pairs]
    sorted_indices = [p[1] for p in sorted_pairs]
    
    tree = SegmentTree(sorted_values, sorted_indices)
    initial_A = tree.get_A(S_e)
    initial_score = tree.get_score(S_e)
    
    # 阶段二：贪心降级精度
    # 只在A=0.1（或接近）时才降级
    if abs(initial_A - 0.1) < 0.001:
        # 自底向上尝试降级
        for idx in range(tree.leaf_start - 1, 0, -1):
            node = tree.tree[idx]
            if not node.valid:
                continue
            
            current_precision = node.precision
            current_score = tree.get_score(S_e)
            
            # 尝试降级到FP32
            if current_precision == 2:
                if is_safe_for_precision(node, 1):
                    old_node = tree.update_precision(idx, 1)
                    new_score = tree.get_score(S_e)
                    new_A = tree.get_A(S_e)
                    
                    # 检查是否仍保持A=0.1
                    if abs(new_A - 0.1) < 0.001 and new_score >= current_score:
                        current_precision = 1
                        current_score = new_score
                    else:
                        # 回滚
                        tree.tree[idx] = old_node
                        # 重新传播
                        curr = idx >> 1
                        while curr > 0:
                            left = tree.tree[curr << 1]
                            right = tree.tree[(curr << 1) | 1]
                            tree.tree[curr] = combine_nodes(left, right, tree.tree[curr].precision)
                            curr >>= 1
            
            # 尝试降级到FP16
            if current_precision == 1:
                if is_safe_for_precision(tree.tree[idx], 0):
                    old_node = tree.tree[idx].copy()
                    tree.update_precision(idx, 0)
                    new_score = tree.get_score(S_e)
                    new_A = tree.get_A(S_e)
                    
                    if abs(new_A - 0.1) < 0.001 and new_score >= current_score:
                        pass  # 保持降级
                    else:
                        # 回滚
                        tree.tree[idx] = old_node
                        curr = idx >> 1
                        while curr > 0:
                            left = tree.tree[curr << 1]
                            right = tree.tree[(curr << 1) | 1]
                            tree.tree[curr] = combine_nodes(left, right, tree.tree[curr].precision)
                            curr >>= 1
    
    # 生成表达式
    def build_expr(idx):
        if idx >= tree.leaf_start:
            leaf_idx = idx - tree.leaf_start
            if leaf_idx < n:
                return str(sorted_indices[leaf_idx])
            return ""
        
        left = build_expr(idx << 1)
        right = build_expr((idx << 1) | 1)
        
        if not left and not right:
            return ""
        if not left:
            return right
        if not right:
            return left
        
        prec = ['h', 's', 'd'][tree.tree[idx].precision]
        return f"{{{prec}:{left},{right}}}"
    
    expr = build_expr(1)
    final_score = tree.get_score(S_e)
    final_A = tree.get_A(S_e)
    
    return expr, final_score, final_A

# ======================== 替代方案：线性链表结构（保证顺序精确）========================
def solve_linear_fp64(values, original_indices=None):
    """
    线性FP64求和（保证最高精度）
    按绝对值从小到大累加，减少大数吃小数
    """
    n = len(values)
    if n == 0:
        return ""
    if n == 1:
        return str(original_indices[0] if original_indices else 1)
    
    if original_indices is None:
        original_indices = list(range(1, n + 1))
    
    # 按绝对值排序
    sorted_pairs = sorted(zip(values, original_indices), key=lambda x: abs(x[0]))
    sorted_indices = [p[1] for p in sorted_pairs]
    
    # 构建线性链表：{d:{d:{d:1,2},3},4}
    result = str(sorted_indices[0])
    for idx in sorted_indices[1:]:
        result = f"{{d:{result},{idx}}}"
    
    return result

# ======================== 替代方案：智能精度选择 ========================
def solve_smart_precision(values, original_indices=None):
    """
    智能精度选择
    根据数据特征选择最佳策略
    """
    n = len(values)
    if n == 0:
        return ""
    if n == 1:
        return str(original_indices[0] if original_indices else 1)
    
    if original_indices is None:
        original_indices = list(range(1, n + 1))
    
    data_info = analyze_data(values)
    
    # 策略选择
    if data_info['all_powers_of_2'] and data_info['fp16_safe']:
        # 全部是2的幂次且范围安全，可以使用FP16
        precision = 'h'
    elif data_info['dynamic_range'] < 1000 and data_info['simple_ratio'] > 0.5:
        # 动态范围小且简单数值比例高，尝试FP16
        precision = 'h'
    elif data_info['fp16_safe']:
        # FP16安全但不确定精度，使用FP32
        precision = 's'
    else:
        # 默认FP64
        precision = 'd'
    
    # 按绝对值排序
    sorted_pairs = sorted(zip(values, original_indices), key=lambda x: abs(x[0]))
    sorted_indices = [p[1] for p in sorted_pairs]
    
    # 分块求和（块大小16，减少惩罚P）
    block_size = 16
    
    def build_block(indices, prec):
        if len(indices) == 1:
            return str(indices[0])
        return f"{{{prec}:{','.join(str(i) for i in indices)}}}"
    
    # 构建块
    blocks = []
    for i in range(0, n, block_size):
        block_indices = sorted_indices[i:i+block_size]
        # 检查块内安全性
        block_values = [values[original_indices.index(idx)] for idx in block_indices if idx in original_indices]
        
        # 动态选择块精度
        block_max = max(abs(v) for v in block_values) if block_values else 0
        block_sum = sum(block_values) if block_values else 0
        
        if block_max > FP16_MAX or abs(block_sum) > FP16_MAX:
            block_prec = 'd'
        elif precision == 'h':
            block_prec = 'h'
        else:
            block_prec = precision
        
        blocks.append((build_block(block_indices, block_prec), block_prec, block_sum))
    
    # 合并块
    if len(blocks) == 1:
        return blocks[0][0]
    
    # 递归合并
    while len(blocks) > 1:
        new_blocks = []
        for i in range(0, len(blocks), block_size):
            chunk = blocks[i:i+block_size]
            if len(chunk) == 1:
                new_blocks.append(chunk[0])
            else:
                # 选择合并精度
                chunk_sums = [b[2] for b in chunk]
                total = sum(chunk_sums)
                if abs(total) > FP16_MAX:
                    merge_prec = 'd'
                else:
                    merge_prec = 'd'  # 保守选择FP64
                
                merged = f"{{{merge_prec}:{','.join(b[0] for b in chunk)}}}"
                new_blocks.append((merged, merge_prec, total))
        blocks = new_blocks
    
    return blocks[0][0]

# ======================== 主函数 ========================
def main():
    if len(sys.argv) != 3:
        print("Usage: python solution_precision_adaptive.py <input> <output>", file=sys.stderr)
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
        original_indices = list(range(1, n + 1))
        
        # 使用线性FP64方案（最保守，保证精度）
        # result = solve_linear_fp64(values, original_indices)
        
        # 使用自适应方案
        result, score, A = solve_adaptive(values, original_indices)
        
        # 如果自适应方案失败，回退到线性FP64
        if not result or A > 0.15:
            result = solve_linear_fp64(values, original_indices)
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
    
    except Exception as e:
        sys.stderr.write(f"Error: {str(e)}\n")
        import traceback
        traceback.print_exc(file=sys.stderr)
        # 兜底：简单线性FP64
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            result = str(1)
            for i in range(2, n + 1):
                result = f"{{d:{result},{i}}}"
            f.write(result + '\n')

if __name__ == "__main__":
    main()

