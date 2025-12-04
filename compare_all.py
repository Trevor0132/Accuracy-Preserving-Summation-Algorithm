"""
综合评估脚本 - 比较所有版本的解决方案
"""
import subprocess
import sys
import os
import re
import math
import struct
from datetime import datetime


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


def evaluate_solution(input_path, output_path):
    """评估解决方案"""
    with open(input_path, 'r') as f:
        data = f.read().split()
    
    n = int(data[0])
    values = [0.0] + [float(x) for x in data[1:n+1]]
    
    with open(output_path, 'r') as f:
        algorithm = f.read().strip()
    
    evaluator = AlgorithmEvaluator(values)
    result = evaluator.evaluate_expr(algorithm)
    exact = sum(values[1:])
    
    if exact != 0:
        relative_error = abs(result - exact) / abs(exact)
    else:
        relative_error = abs(result)
    
    if relative_error < 1e-15:
        A = 0.1
    else:
        A = max(0.1, 1.0 + 0.1 * math.log10(relative_error + 1e-20))
    
    W = evaluator.count_operations(algorithm)
    P = 0  # 简化处理
    
    C = (W + P) / (n - 1) if n > 1 else 0
    D = 10.0 / math.sqrt(C + 0.5)
    score = D / A
    
    return {
        'n': n,
        'relative_error': relative_error,
        'A': A,
        'W': W,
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
        (os.path.splitext(f)[0], f)
        for f in sorted(os.listdir('.'))
        if f.startswith("solution") and f.endswith('.py') and f != os.path.basename(__file__)
    ]
    
    case_files = sorted([f for f in os.listdir(cases_dir) if f.endswith('.txt')])
    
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
        
        # 按测试用例分组显示
        for case_file in case_files:
            input_path = os.path.join(cases_dir, case_file)
            
            with open(input_path, 'r') as f:
                data = f.read().split()
            n = int(data[0])
            
            output(f"\n{'─'*100}")
            output(f"测试用例: {case_file} (N={n})")
            output(f"{'─'*100}")
            output(f"{'版本':<15} {'操作成本W':>10} {'单位成本C':>12} {'相对误差':>15} {'精度A':>8} {'得分D/A':>12}")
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
                        
                        err_str = f"{result['relative_error']:.2e}" if result['relative_error'] > 0 else "0"
                        output(f"{name:<15} {result['W']:>10} {result['C']:>12.4f} {err_str:>15} {result['A']:>8.4f} {result['score']:>12.4f}")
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
                output(f"  🏆 最佳版本: {best[0]} (得分: {best[1]['score']:.4f})")
        
        # 总体统计
        output("\n" + "="*100)
        output("总体评估汇总")
        output("="*100)
        
        total_scores = {name: 0 for name, _ in solutions}
        win_counts = {name: 0 for name, _ in solutions}
        
        for case_file in case_files:
            input_path = os.path.join(cases_dir, case_file)
            
            results = []
            for name, solution in solutions:
                if not os.path.exists(solution):
                    continue
                
                output_path = f"temp_output_{case_file}"
                
                if run_solution(solution, input_path, output_path):
                    try:
                        result = evaluate_solution(input_path, output_path)
                        results.append((name, result))
                        total_scores[name] += result['score']
                    except:
                        pass
                
                if os.path.exists(output_path):
                    os.remove(output_path)
            
            if results:
                best = max(results, key=lambda x: x[1]['score'])
                win_counts[best[0]] += 1
        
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

