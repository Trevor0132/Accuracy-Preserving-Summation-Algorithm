"""
多策略择优的精度保护求和算法

核心思想：
1. 尝试多种累加策略（原始顺序、排序、分组等）
2. 使用高精度计算 S_e 作为目标
3. 选择能达到最小误差的策略
4. 在误差相同时，选择成本最低的策略

策略列表：
- 原始顺序线性累加
- 按绝对值从小到大排序
- 按绝对值从大到小排序  
- 正负分离后合并
- 二叉树平衡累加
"""
import sys
import struct
import math
import random
from decimal import Decimal, getcontext

# 设置高精度计算
getcontext().prec = 100

FP16_MAX = 65504.0
FP16_MIN = 6.103515625e-5
FP32_MAX = 3.4028235e+38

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

def compute_exact_sum(values, raw_strings=None):
    """
    使用高精度计算精确和，然后转换为 FP64
    
    参数:
    - values: float 列表
    - raw_strings: 原始字符串列表（可选，用于更高精度）
    """
    if raw_strings:
        decimal_sum = Decimal(0)
        for s in raw_strings:
            decimal_sum += Decimal(s)
        return float(decimal_sum)
    else:
        decimal_sum = Decimal(0)
        for v in values:
            decimal_sum += Decimal(str(v))
        return float(decimal_sum)

def compute_accuracy(Sc, Se):
    """计算精度 A"""
    eps1 = 1e-200
    eps2 = 1e-20
    expo = 0.05
    
    if not math.isfinite(Sc) or not math.isfinite(Se):
        return 1.0
    
    abs_diff = abs(Sc - Se)
    
    if abs(Se) >= eps1:
        normalized_error = abs_diff / abs(Se) if abs(Se) > 0 else abs_diff / eps1
    else:
        normalized_error = abs_diff / eps1 if abs(Se) > 0 else (abs(Sc) / eps1 if abs(Sc) > 0 else eps2)
    
    normalized_error = max(normalized_error, eps2)
    A = normalized_error ** expo
    
    return max(0.1, A)

# ============= 累加策略 =============

class Strategy:
    """累加策略基类"""
    def __init__(self, name):
        self.name = name
    
    def get_order(self, values):
        """返回累加顺序（索引列表，0-based）"""
        raise NotImplementedError
    
    def build_expression(self, order, precision='d'):
        """构建累加表达式"""
        raise NotImplementedError

class LinearStrategy(Strategy):
    """线性累加策略"""
    def __init__(self, name, sort_key=None, reverse=False):
        super().__init__(name)
        self.sort_key = sort_key
        self.reverse = reverse
    
    def get_order(self, values):
        indices = list(range(len(values)))
        if self.sort_key:
            indices.sort(key=lambda i: self.sort_key(values[i]), reverse=self.reverse)
        return indices
    
    def build_expression(self, order, precision='d'):
        """构建线性累加表达式：((...((a1+a2)+a3)+...)+an)"""
        if len(order) == 0:
            return ""
        if len(order) == 1:
            return str(order[0] + 1)  # 1-based
        
        # 从左到右线性累加
        result = str(order[0] + 1)
        for i in range(1, len(order)):
            result = f"{{{precision}:{result},{order[i] + 1}}}"
        return result

class TreeStrategy(Strategy):
    """二叉树累加策略"""
    def __init__(self, name, sort_key=None, reverse=False):
        super().__init__(name)
        self.sort_key = sort_key
        self.reverse = reverse
    
    def get_order(self, values):
        indices = list(range(len(values)))
        if self.sort_key:
            indices.sort(key=lambda i: self.sort_key(values[i]), reverse=self.reverse)
        return indices
    
    def build_expression(self, order, precision='d'):
        """构建二叉树累加表达式"""
        if len(order) == 0:
            return ""
        if len(order) == 1:
            return str(order[0] + 1)
        
        # 递归构建平衡二叉树
        def build_tree(indices):
            if len(indices) == 1:
                return str(indices[0] + 1)
            if len(indices) == 2:
                return f"{{{precision}:{indices[0] + 1},{indices[1] + 1}}}"
            mid = len(indices) // 2
            left = build_tree(indices[:mid])
            right = build_tree(indices[mid:])
            return f"{{{precision}:{left},{right}}}"
        
        return build_tree(order)

class SignSeparateStrategy(Strategy):
    """正负分离策略"""
    def __init__(self, name, pos_first=True):
        super().__init__(name)
        self.pos_first = pos_first
    
    def get_order(self, values):
        pos = [i for i, v in enumerate(values) if v >= 0]
        neg = [i for i, v in enumerate(values) if v < 0]
        # 按绝对值从小到大排序
        pos.sort(key=lambda i: abs(values[i]))
        neg.sort(key=lambda i: abs(values[i]))
        if self.pos_first:
            return pos + neg
        else:
            return neg + pos
    
    def build_expression(self, order, precision='d'):
        """线性累加"""
        if len(order) == 0:
            return ""
        if len(order) == 1:
            return str(order[0] + 1)
        
        result = str(order[0] + 1)
        for i in range(1, len(order)):
            result = f"{{{precision}:{result},{order[i] + 1}}}"
        return result

class KahanLinearStrategy(Strategy):
    """Kahan 求和线性策略（使用 FP64，但表达式结构优化）"""
    def __init__(self, name, sort_key=None, reverse=False):
        super().__init__(name)
        self.sort_key = sort_key
        self.reverse = reverse
    
    def get_order(self, values):
        indices = list(range(len(values)))
        if self.sort_key:
            indices.sort(key=lambda i: self.sort_key(values[i]), reverse=self.reverse)
        return indices
    
    def build_expression(self, order, precision='d'):
        """线性累加"""
        if len(order) == 0:
            return ""
        if len(order) == 1:
            return str(order[0] + 1)
        
        result = str(order[0] + 1)
        for i in range(1, len(order)):
            result = f"{{{precision}:{result},{order[i] + 1}}}"
        return result

def evaluate_expression(expr, values):
    """
    评估表达式，返回计算结果
    
    表达式格式：
    - 数字：索引（1-based）
    - {p:left,right}：使用精度 p 计算 left + right
    """
    def parse_and_eval(s):
        s = s.strip()
        if not s:
            return 0.0
        
        # 检查是否是简单数字
        if s.isdigit():
            return values[int(s) - 1]
        
        # 解析表达式 {p:left,right}
        if s.startswith('{') and s.endswith('}'):
            inner = s[1:-1]
            # 找到精度标识
            colon_pos = inner.find(':')
            precision = inner[:colon_pos]
            rest = inner[colon_pos + 1:]
            
            # 找到逗号分隔符（需要处理嵌套）
            depth = 0
            comma_pos = -1
            for i, c in enumerate(rest):
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                elif c == ',' and depth == 0:
                    comma_pos = i
                    break
            
            left_str = rest[:comma_pos]
            right_str = rest[comma_pos + 1:]
            
            left_val = parse_and_eval(left_str)
            right_val = parse_and_eval(right_str)
            
            # 根据精度计算
            if precision == 'h':
                return float_to_fp16(float_to_fp16(left_val) + float_to_fp16(right_val))
            elif precision == 's':
                return float_to_fp32(float_to_fp32(left_val) + float_to_fp32(right_val))
            else:  # 'd'
                return left_val + right_val
        
        return 0.0
    
    return parse_and_eval(expr)

def count_operations(expr):
    """计算表达式的操作成本 W"""
    cnt_h = expr.count('{h:')
    cnt_s = expr.count('{s:')
    cnt_d = expr.count('{d:')
    return cnt_h * WEIGHT_H + cnt_s * WEIGHT_S + cnt_d * WEIGHT_D

def calculate_penalty(order, n):
    """计算内存访问惩罚 P"""
    if len(order) <= 1:
        return 0.0
    
    penalty = 0.0
    for i in range(1, len(order)):
        jump = abs(order[i] - order[i-1])
        if jump > 1:
            penalty += math.log2(jump)
    
    return penalty

# ============= 主函数 =============

def create_strategies():
    """创建所有策略"""
    strategies = []
    
    # 1. 原始顺序线性累加
    strategies.append(LinearStrategy("原始顺序-线性"))
    
    # 2. 原始顺序二叉树累加
    strategies.append(TreeStrategy("原始顺序-树"))
    
    # 3. 按绝对值从小到大排序-线性
    strategies.append(LinearStrategy("绝对值升序-线性", sort_key=lambda x: abs(x), reverse=False))
    
    # 4. 按绝对值从大到小排序-线性
    strategies.append(LinearStrategy("绝对值降序-线性", sort_key=lambda x: abs(x), reverse=True))
    
    # 5. 按绝对值从小到大排序-树
    strategies.append(TreeStrategy("绝对值升序-树", sort_key=lambda x: abs(x), reverse=False))
    
    # 6. 正负分离（正先）
    strategies.append(SignSeparateStrategy("正负分离-正先", pos_first=True))
    
    # 7. 正负分离（负先）
    strategies.append(SignSeparateStrategy("正负分离-负先", pos_first=False))
    
    # 8. 按值从小到大排序-线性
    strategies.append(LinearStrategy("值升序-线性", sort_key=lambda x: x, reverse=False))
    
    # 9. 按值从大到小排序-线性
    strategies.append(LinearStrategy("值降序-线性", sort_key=lambda x: x, reverse=True))
    
    # 10. 逆序线性累加
    strategies.append(LinearStrategy("逆序-线性", sort_key=lambda x: 0))  # 使用自定义排序
    
    return strategies

def solve():
    """主函数"""
    if len(sys.argv) < 3:
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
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
    raw_strings = [content[i + 1] for i in range(n)]
    
    # 计算精确和
    Se = compute_exact_sum(values, raw_strings)
    
    # 创建策略列表
    strategies = create_strategies()
    
    # 添加逆序策略
    class ReverseLinearStrategy(LinearStrategy):
        def get_order(self, values):
            return list(range(len(values) - 1, -1, -1))
    strategies.append(ReverseLinearStrategy("逆序-线性"))
    
    # 评估每个策略
    best_result = None
    best_A = float('inf')
    best_W = float('inf')
    best_strategy_name = ""
    
    for strategy in strategies:
        try:
            order = strategy.get_order(values)
            expr = strategy.build_expression(order, 'd')
            
            if not expr:
                continue
            
            Sc = evaluate_expression(expr, values)
            A = compute_accuracy(Sc, Se)
            W = count_operations(expr)
            
            # 选择最优策略：首先最小化 A，然后最小化 W
            if A < best_A or (A == best_A and W < best_W):
                best_A = A
                best_W = W
                best_result = expr
                best_strategy_name = strategy.name
        except Exception as e:
            continue
    
    # 如果还没达到 A=0.1，尝试随机搜索
    if best_A > 0.1 and n <= 20:
        # 对于小 N，尝试更多随机排列
        for _ in range(min(1000, math.factorial(min(n, 8)))):
            order = list(range(n))
            random.shuffle(order)
            
            # 尝试线性累加
            expr = LinearStrategy("随机").build_expression(order, 'd')
            Sc = evaluate_expression(expr, values)
            A = compute_accuracy(Sc, Se)
            W = count_operations(expr)
            
            if A < best_A or (A == best_A and W < best_W):
                best_A = A
                best_W = W
                best_result = expr
                best_strategy_name = "随机搜索"
            
            if best_A <= 0.1:
                break
    
    # 如果仍未达到 A=0.1，尝试逐对交换优化
    if best_A > 0.1 and n <= 50:
        # 从最佳策略开始，尝试局部优化
        current_order = strategies[0].get_order(values)
        improved = True
        max_iterations = 100
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            for i in range(n):
                for j in range(i + 1, n):
                    # 尝试交换
                    new_order = current_order.copy()
                    new_order[i], new_order[j] = new_order[j], new_order[i]
                    
                    expr = LinearStrategy("局部优化").build_expression(new_order, 'd')
                    Sc = evaluate_expression(expr, values)
                    A = compute_accuracy(Sc, Se)
                    W = count_operations(expr)
                    
                    if A < best_A or (A == best_A and W < best_W):
                        best_A = A
                        best_W = W
                        best_result = expr
                        best_strategy_name = "局部优化"
                        current_order = new_order
                        improved = True
                    
                    if best_A <= 0.1:
                        break
                if best_A <= 0.1:
                    break
            if best_A <= 0.1:
                break
    
    # 写入结果
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(best_result + '\n')

if __name__ == "__main__":
    solve()

