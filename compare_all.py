"""
综合评估脚本 - 比较所有版本的解决方案

根据赛题规则：S_e 需要"as precisely as we can"计算，然后存储为 binary64
"""
import subprocess
import sys
import os
import re
import math
import struct
from datetime import datetime
from decimal import Decimal, getcontext

# 设置高精度计算（足够精确以避免舍入误差）
getcontext().prec = 100


# 精度权重
PRECISION_WEIGHT = {'h': 1, 's': 2, 'd': 4}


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


class AlgorithmEvaluator:
    def __init__(self, values):
        self.values = values
        self.n = len(values) - 1
        self.access_order = []
    
    def evaluate_expr(self, expr, precision='d'):
        expr = expr.strip()
        
        if re.match(r'^\d+$', expr):
            idx = int(expr)
            self.access_order.append(idx)
            return self.values[idx]
        
        match = re.match(r'\{([hsd]):(.+)\}$', expr)
        if not match:
            raise ValueError(f"无法解析表达式: {expr}")
        
        prec = match.group(1)
        content = match.group(2)
        parts = self._split_parts(content)
        results = [self.evaluate_expr(part, prec) for part in parts]
        
        total = 0.0
        for val in results:
            if prec == 'h':
                total = float_to_fp16(float_to_fp16(total) + float_to_fp16(val))
            elif prec == 's':
                total = float_to_fp32(float_to_fp32(total) + float_to_fp32(val))
            else:
                total = total + val
        
        return total
    
    def _split_parts(self, content):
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
        expr = expr.strip()
        
        if re.match(r'^\d+$', expr):
            return 0
        
        match = re.match(r'\{([hsd]):(.+)\}$', expr)
        if not match:
            return 0
        
        prec = match.group(1)
        content = match.group(2)
        parts = self._split_parts(content)
        
        ops = (len(parts) - 1) * PRECISION_WEIGHT[prec]
        
        for part in parts:
            ops += self.count_operations(part)
        
        return ops
    
    def extract_numbers(self, expr):
        """从左到右提取算法中出现的所有数字（忽略花括号）"""
        numbers = []
        expr = expr.strip()
        
        # 递归提取数字
        if re.match(r'^\d+$', expr):
            # 如果是单个数字，直接返回
            numbers.append(int(expr))
        else:
            # 如果是算法表达式，提取其中的数字
            match = re.match(r'\{([hsd]):(.+)\}$', expr)
            if match:
                content = match.group(2)
                parts = self._split_parts(content)
                for part in parts:
                    # 递归提取每个部分中的数字
                    numbers.extend(self.extract_numbers(part))
        
        return numbers


def calculate_penalty(algorithm):
    """
    计算内存读取惩罚P
    根据赛题要求：
    1. 从左到右列出算法中出现的所有数字（忽略花括号）
    2. 将这些数字分成连续的16个元素的块
    3. 每个块的第一个元素i启动内存读取
    4. 对于块中的其他元素j，如果|j-i|>15，则产生惩罚
    5. 惩罚是递增的：第x个惩罚是x/20000，x是全局计数器
    """
    evaluator = AlgorithmEvaluator([])  # 只需要提取数字，不需要values
    numbers = evaluator.extract_numbers(algorithm)
    
    if not numbers:
        return 0.0
    
    # 将数字分成16个元素的块
    penalty_counter = 0  # 全局惩罚计数器
    total_penalty = 0.0
    
    for block_start in range(0, len(numbers), 16):
        block = numbers[block_start:block_start + 16]
        if not block:
            break
        
        # 第一个元素i启动内存读取
        i = block[0]
        
        # 检查块中的其他元素
        for j in block[1:]:
            if abs(j - i) > 15:
                # 产生惩罚
                penalty_counter += 1
                penalty = penalty_counter / 20000.0
                total_penalty += penalty
    
    return total_penalty


def evaluate_solution(input_path, output_path):
    """
    评估解决方案 - 严格按照赛题PDF中的公式
    
    赛题公式：
    A = (max(|Sc-Se|/max(|Se|, 10^-200), 10^-20))^0.05
    C = (W + P) / (N - 1)
    D = 10.0 / sqrt(C + 0.5)
    Score = D / A
    """
    with open(input_path, 'r') as f:
        data = f.read().split()
    
    n = int(data[0])
    values = [0.0] + [float(x) for x in data[1:n+1]]
    
    with open(output_path, 'r') as f:
        algorithm = f.read().strip()
    
    evaluator = AlgorithmEvaluator(values)
    result = evaluator.evaluate_expr(algorithm)
    
    # 使用高精度计算 S_e（根据赛题："as precisely as we can"）
    # 读取原始字符串数据，使用 Decimal 精确计算
    with open(input_path, 'r') as f:
        raw_data = f.read().split()
    decimal_sum = Decimal(0)
    for i in range(1, n + 1):
        decimal_sum += Decimal(raw_data[i])
    exact = float(decimal_sum)  # 转换为 binary64 存储
    
    # 计算 |Sc-Se|
    abs_error = abs(result - exact)
    
    # 计算 normalized_error = |Sc-Se|/max(|Se|, 10^-200)
    # 根据赛题规则：如果 |Se| >= 10^-200，分母是 |Se|；否则分母是 10^-200
    if abs(exact) >= 1e-200:
        normalized_error = abs_error / abs(exact)  # 相对误差
    else:
        if abs(exact) > 0:
            # |Se| < 10^-200，分母使用 10^-200
            normalized_error = abs_error / 1e-200
        else:
            # 精确值为0的情况
            normalized_error = abs(result) / 1e-200
    
    # 取 max(..., 10^-20)
    normalized_error = max(normalized_error, 1e-20)
    
    # 计算 A = (normalized_error)^0.05
    A = normalized_error ** 0.05
    A = max(0.1, A)  # 最小值是0.1（当完全精确时，A = (10^-20)^0.05 = 0.1）
    
    # 计算相对误差（用于显示和调试）
    if exact != 0:
        relative_error = abs_error / abs(exact)
    else:
        relative_error = abs(result)
    
    W = evaluator.count_operations(algorithm)
    P = calculate_penalty(algorithm)  # 严格计算惩罚
    
    C = (W + P) / (n - 1) if n > 1 else 0
    D = 10.0 / math.sqrt(C + 0.5)
    score = D / A
    
    return {
        'n': n,
        'relative_error': relative_error,
        'A': A,
        'W': W,
        'P': P,
        'C': C,
        'D': D,
        'score': score
    }


def run_solution(solution_file, input_file, output_file):
    cmd = [sys.executable, solution_file, input_file, output_file]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0


def main():
    cases_dir = "cases"
    # 只选择带solution前缀的.py文件
    solutions = [
        # 测试原始顺序方案
        # ("solution_original", "solution_original_order.py"),
        # ("solution_grouped_sa", "solution_grouped_sa.py"),
        ("solution_public", "solution_public.py"),
        # ("solution_public_sorted", "solution_public_sorted.py"),
        # ("solution_multi", "solution_multi_strategy.py"),
        # ("solution_gpt", "solution_gpt.py"),
        # ("solution_gemini", "solution_gemini.py"),
        ("solution_top1", "solution_top1_predicted.py"),
    ]
    
    # 只选择真正的测试用例文件，排除输出文件（如*_check.txt）
    case_files = sorted([f for f in os.listdir(cases_dir) 
                        if f.endswith('.txt') and not f.endswith('_check.txt')])
    
    # 创建输出文件
    output_file = f"comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    file_handle = open(output_file, 'w', encoding='utf-8')
    
    try:
        def output(text):
            """同时输出到控制台和文件"""
            print(text)
            file_handle.write(text + '\n')
            file_handle.flush()
        
        # 打印表头
        output("\n" + "="*100)
        output("各版本解决方案评估结果对比")
        output(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        output("="*100)
        
        # 初始化统计变量
        total_scores = {name: 0 for name, _ in solutions}
        win_counts = {name: 0 for name, _ in solutions}
        all_results = {}  # 保存所有结果，避免重复计算
        
        # 按测试用例分组显示（同时收集统计数据）
        for case_file in case_files:
            input_path = os.path.join(cases_dir, case_file)
            
            with open(input_path, 'r') as f:
                data = f.read().split()
            n = int(data[0])
            
            output(f"\n{'─'*100}")
            output(f"测试用例: {case_file} (N={n})")
            output(f"{'─'*100}")
            output(f"{'版本':<15} {'操作成本W':>10} {'惩罚P':>10} {'单位成本C':>12} {'相对误差':>15} {'精度A':>8} {'得分D/A':>12}")
            output(f"{'─'*100}")
            
            results = []
            for name, solution in solutions:
                if not os.path.exists(solution):
                    continue
                
                output_path = f"temp_output_{case_file}"
                
                if run_solution(solution, input_path, output_path):
                    try:
                        result = evaluate_solution(input_path, output_path)
                        results.append((name, result))
                        # 保存结果用于总体统计
                        if case_file not in all_results:
                            all_results[case_file] = {}
                        all_results[case_file][name] = result
                        # 累加总分
                        total_scores[name] += result['score']
                        
                        err_str = f"{result['relative_error']:.2e}" if result['relative_error'] > 0 else "0"
                        output(f"{name:<15} {result['W']:>10} {result['P']:>10.4f} {result['C']:>12.4f} {err_str:>15} {result['A']:>8.4f} {result['score']:>12.4f}")
                    except Exception as e:
                        output(f"{name:<15} 评估失败: {e}")
                else:
                    output(f"{name:<15} 运行失败")
                
                if os.path.exists(output_path):
                    os.remove(output_path)
            
            # 找出最佳版本
            if results:
                best = max(results, key=lambda x: x[1]['score'])
                output(f"{'─'*100}")
                output(f"  [BEST] 最佳版本: {best[0]} (得分: {best[1]['score']:.4f})")
                win_counts[best[0]] += 1
        
        # 总体统计（使用已收集的数据，无需重复计算）
        output("\n" + "="*100)
        output("总体评估汇总")
        output("="*100)
        
        output(f"\n{'版本':<15} {'总分':>15} {'获胜次数':>10}")
        output(f"{'─'*45}")
        
        sorted_versions = sorted(total_scores.items(), key=lambda x: x[1], reverse=True)
        for name, score in sorted_versions:
            if score > 0:
                output(f"{name:<15} {score:>15.4f} {win_counts[name]:>10}")
        
        output("\n" + "="*100)
        output(f"\n结果已保存到: {output_file}")
    finally:
        # 确保文件被关闭
        file_handle.close()


if __name__ == "__main__":
    main()

