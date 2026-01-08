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
        """计算操作权重总和 W（与 C++ 判题器一致）"""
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
    
    def count_commas(self, expr):
        """计算遇到 ',' 的次数（nCounted），与 C++ 判题器一致"""
        expr = expr.strip()
        
        if re.match(r'^\d+$', expr):
            return 0
        
        match = re.match(r'\{([hsd]):(.+)\}$', expr)
        if not match:
            return 0
        
        content = match.group(2)
        parts = self._split_parts(content)
        
        # 每个 ',' 对应一次操作
        comma_count = len(parts) - 1
        
        # 递归计算子表达式的逗号数
        for part in parts:
            comma_count += self.count_commas(part)
        
        return comma_count
    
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
    评估解决方案 - 严格按照 checker_publish.cpp 判题器的逻辑
    
    C++ 判题器公式：
    mantissaBits = max(|calculatedSum-expectedSum|/max(|expectedSum|, 10^-200), 10^-20)
    excution_time = (W + penalty) / nCounted
    score = 10.0 * sqrt(1.0/(excution_time + 0.5)) / pow(mantissaBits, 0.05)
    
    其中：
    - W: 操作权重总和（h=1, s=2, d=4）
    - penalty: 内存跳跃惩罚
    - nCounted: 遇到 ',' 的次数（即加法操作的次数）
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
    # 使用 Kahan 求和（与 C++ 判题器一致）
    # 注意：C++ 判题器使用排序后的 Kahan 求和
    with open(input_path, 'r') as f:
        raw_data = f.read().split()
    
    # 使用 Decimal 精确计算（更精确）
    decimal_sum = Decimal(0)
    for i in range(1, n + 1):
        decimal_sum += Decimal(raw_data[i])
    exact = float(decimal_sum)  # 转换为 binary64 存储
    
    # 计算 mantissaBits（与 C++ 判题器一致）
    if math.isinf(result) or math.isinf(exact):
        mantissa_bits = 1.0e20
    elif math.isnan(result) or math.isnan(exact):
        mantissa_bits = 1.0e20
    elif result == exact:
        mantissa_bits = 1.0e-20
    else:
        abs_error = abs(result - exact)
        denominator = max(abs(exact), 1.0e-200)
        normalized_error = abs_error / denominator
        mantissa_bits = max(normalized_error, 1.0e-20)
    
    # 计算 A = mantissaBits^0.05（用于显示）
    A = mantissa_bits ** 0.05
    
    # 计算相对误差（用于显示和调试）
    if exact != 0:
        relative_error = abs(result - exact) / abs(exact)
    else:
        relative_error = abs(result)
    
    # 计算 W（操作权重总和）
    W = evaluator.count_operations(algorithm)
    
    # 计算 P（惩罚）
    P = calculate_penalty(algorithm)
    
    # 计算 nCounted（遇到 ',' 的次数，即加法操作的次数）
    nCounted = evaluator.count_commas(algorithm)
    if nCounted == 0:
        nCounted = 1  # 防止除零
    
    # 计算 excution_time（与 C++ 判题器一致）
    # excution_time = (W + P) / nCounted
    excution_time = (W + P) / nCounted
    
    # 计算分数（与 C++ 判题器一致）
    # score = 10.0 * sqrt(1.0/(excution_time + 0.5)) / pow(mantissaBits, 0.05)
    timeBonus = 1.0
    mantissaPow = 0.05
    newExeTime = timeBonus / (excution_time + 0.5)
    score = 10.0 * math.sqrt(newExeTime) / (mantissa_bits ** mantissaPow)
    
    if math.isnan(score) or math.isinf(score):
        score = 0.0
    
    # 计算 C 和 D（用于显示，但实际分数使用上面的公式）
    C = excution_time  # 单位成本
    D = 10.0 / math.sqrt(C + 0.5)  # 用于显示
    
    return {
        'n': n,
        'relative_error': relative_error,
        'A': A,
        'mantissa_bits': mantissa_bits,
        'W': W,
        'P': P,
        'C': C,
        'D': D,
        'nCounted': nCounted,
        'excution_time': excution_time,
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
        # ("solution_robust", "solution_final_robust.py"),
        ("solution_ds", "solution_ds.py"),
        ("solution", "solution.py"),
        ("solution_sa", "solution_sa_improved.py"),
        # ("solution_sequential", "solution_sequential.py"),
        # ("solution_public_sorted", "solution_public_sorted.py"),
        # ("solution_multi", "solution_multi_strategy.py"),
        # ("solution_gpt", "solution_gpt.py"),
        # ("solution_gemini", "solution_gemini.py"),
        # ("solution_top1", "solution_top1_predicted.py"),
    ]
    
    # 只选择真正的测试用例文件，排除输出文件（如*_check.txt）
    case_files = sorted([f for f in os.listdir(cases_dir)])
    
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
        case_counter = 0
        early_stop_threshold = 3  # 前N个测试用例
        low_score_threshold = 10.0  # 低分数阈值
        target_version = "solution_genetic_optimized"  # 需要重点关注的版本
        stop_all = False  # 是否停止所有测试
        
        # 按测试用例分组显示（同时收集统计数据）
        for case_file in case_files:
            case_counter += 1
            input_path = os.path.join(cases_dir, case_file)
            
            with open(input_path, 'r') as f:
                data = f.read().split()
            n = int(data[0])
            
            output(f"\n{'─'*100}")
            output(f"测试用例: {case_file} (N={n})")
            output(f"{'─'*100}")
            output(f"{'版本':<15} {'操作成本W':>10} {'惩罚P':>10} {'nCounted':>10} {'单位成本C':>12} {'相对误差':>15} {'精度A':>8} {'得分':>12}")
            output(f"{'─'*100}")
            
            results = []
            target_version_score = None  # 记录重点版本的得分
            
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
                        output(f"{name:<15} {result['W']:>10} {result['P']:>10.4f} {result['nCounted']:>10} {result['C']:>12.4f} {err_str:>15} {result['A']:>8.4f} {result['score']:>12.4f}")
                        
                        # 记录重点版本的得分
                        if name == target_version:
                            target_version_score = result['score']
                    except Exception as e:
                        output(f"{name:<15} 评估失败: {e}")
                        # 记录评估失败
                        if name == target_version:
                            target_version_score = 0.0
                else:
                    output(f"{name:<15} 运行失败")
                    # 记录运行失败
                    if name == target_version:
                        target_version_score = 0.0
                
                if os.path.exists(output_path):
                    os.remove(output_path)
            
            # 检查重点版本是否在前几个测试用例中得分过低
            if case_counter <= early_stop_threshold and target_version_score is not None:
                if target_version_score < low_score_threshold:
                    output(f"\n{'─'*100}")
                    output(f"重点版本 {target_version} 在前 {case_counter} 个测试用例中得分过低 ({target_version_score:.4f} < {low_score_threshold})")
                    output(f"提前终止所有测试")
                    stop_all = True
                    break
            
            # 找出最佳版本
            if results:
                best = max(results, key=lambda x: x[1]['score'])
                output(f"{'─'*100}")
                output(f"  [BEST] 最佳版本: {best[0]} (得分: {best[1]['score']:.4f})")
                win_counts[best[0]] += 1
        
        # 如果提前停止了所有测试，不再显示总体统计
        if stop_all:
            output(f"\n{'─'*100}")
            output(f"测试已提前终止，未生成完整的总体统计")
            return
        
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