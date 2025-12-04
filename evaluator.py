"""
本地评估器 - 估算解决方案的得分
注意：这是近似评估，实际得分以官方评测为准
"""
import re
import sys
import math
import struct


# 精度权重
PRECISION_WEIGHT = {'h': 1, 's': 2, 'd': 4}


def float_to_fp16(x):
    """将双精度转换为半精度（近似）"""
    try:
        # 使用struct进行近似转换
        packed = struct.pack('e', x)
        return struct.unpack('e', packed)[0]
    except (OverflowError, struct.error):
        # 超出fp16范围
        return float('inf') if x > 0 else float('-inf')


def float_to_fp32(x):
    """将双精度转换为单精度"""
    packed = struct.pack('f', x)
    return struct.unpack('f', packed)[0]


class AlgorithmEvaluator:
    def __init__(self, values):
        """values: 1-indexed的浮点数列表"""
        self.values = values  # 1-indexed
        self.n = len(values) - 1  # 有效元素数量
        self.access_order = []  # 记录访问顺序
    
    def evaluate_expr(self, expr, precision='d'):
        """评估表达式，返回结果"""
        expr = expr.strip()
        
        # 检查是否是数字索引
        if re.match(r'^\d+$', expr):
            idx = int(expr)
            self.access_order.append(idx)
            return self.values[idx]
        
        # 解析 {precision: content}
        match = re.match(r'\{([hsd]):(.+)\}$', expr)
        if not match:
            raise ValueError(f"无法解析表达式: {expr}")
        
        prec = match.group(1)
        content = match.group(2)
        
        # 分割内容（需要处理嵌套的大括号）
        parts = self._split_parts(content)
        
        # 递归评估每个部分
        results = [self.evaluate_expr(part, prec) for part in parts]
        
        # 根据精度进行求和
        total = 0.0
        for val in results:
            if prec == 'h':
                total = float_to_fp16(float_to_fp16(total) + float_to_fp16(val))
            elif prec == 's':
                total = float_to_fp32(float_to_fp32(total) + float_to_fp32(val))
            else:  # 'd'
                total = total + val
        
        return total
    
    def _split_parts(self, content):
        """分割逗号分隔的部分，考虑嵌套大括号"""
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
    
    def count_operations(self, expr):
        """计算加权操作数 W"""
        expr = expr.strip()
        
        if re.match(r'^\d+$', expr):
            return 0
        
        match = re.match(r'\{([hsd]):(.+)\}$', expr)
        if not match:
            return 0
        
        prec = match.group(1)
        content = match.group(2)
        parts = self._split_parts(content)
        
        # 当前层的加法次数 = len(parts) - 1
        ops = (len(parts) - 1) * PRECISION_WEIGHT[prec]
        
        # 递归计算子表达式
        for part in parts:
            ops += self.count_operations(part)
        
        return ops
    
    def calculate_penalty(self):
        """计算内存访问惩罚 P"""
        if not self.access_order:
            return 0
        
        penalty = 0
        # 按16元素块计算
        block_accesses = {}
        
        for i, idx in enumerate(self.access_order):
            block_id = (idx - 1) // 16
            if block_id not in block_accesses:
                block_accesses[block_id] = []
            block_accesses[block_id].append((i, idx))
        
        # 计算非连续访问惩罚
        for block_id, accesses in block_accesses.items():
            if len(accesses) > 1:
                # 检查是否为连续访问
                positions = [a[0] for a in accesses]
                indices = [a[1] for a in accesses]
                
                # 如果访问顺序不是单调的，增加惩罚
                for i in range(1, len(positions)):
                    if positions[i] != positions[i-1] + 1 or \
                       abs(indices[i] - indices[i-1]) != 1:
                        penalty += 1
        
        return penalty


def evaluate_solution(input_path, output_path):
    """评估解决方案"""
    # 读取输入
    with open(input_path, 'r') as f:
        data = f.read().split()
    
    n = int(data[0])
    values = [0.0] + [float(x) for x in data[1:n+1]]  # 1-indexed
    
    # 读取输出
    with open(output_path, 'r') as f:
        algorithm = f.read().strip()
    
    # 创建评估器
    evaluator = AlgorithmEvaluator(values)
    
    # 计算结果
    result = evaluator.evaluate_expr(algorithm)
    
    # 计算精确结果（双精度）
    exact = sum(values[1:])
    
    # 计算相对误差
    if exact != 0:
        relative_error = abs(result - exact) / abs(exact)
    else:
        relative_error = abs(result)
    
    # 计算精度得分 A
    if relative_error < 1e-15:
        A = 0.1
    else:
        A = max(0.1, 1.0 + 0.1 * math.log10(relative_error + 1e-20))
    
    # 计算操作成本 W
    W = evaluator.count_operations(algorithm)
    
    # 计算内存惩罚 P（简化版）
    P = evaluator.calculate_penalty()
    
    # 计算得分
    C = (W + P) / (n - 1) if n > 1 else 0
    D = 10.0 / math.sqrt(C + 0.5)
    score = D / A
    
    return {
        'n': n,
        'result': result,
        'exact': exact,
        'relative_error': relative_error,
        'A': A,
        'W': W,
        'P': P,
        'C': C,
        'D': D,
        'score': score
    }


def main():
    if len(sys.argv) < 3:
        print("Usage: python evaluator.py <input_file> <output_file>")
        sys.exit(1)
    
    result = evaluate_solution(sys.argv[1], sys.argv[2])
    
    print(f"N = {result['n']}")
    print(f"计算结果: {result['result']:.15e}")
    print(f"精确结果: {result['exact']:.15e}")
    print(f"相对误差: {result['relative_error']:.2e}")
    print(f"精度得分 A: {result['A']:.4f}")
    print(f"操作成本 W: {result['W']}")
    print(f"内存惩罚 P: {result['P']}")
    print(f"单位成本 C: {result['C']:.4f}")
    print(f"数据得分 D: {result['D']:.4f}")
    print(f"总分 D/A: {result['score']:.4f}")


if __name__ == "__main__":
    main()

