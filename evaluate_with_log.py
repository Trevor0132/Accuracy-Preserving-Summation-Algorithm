"""
带详细日志的评估脚本
用于分析精度损失的原因
"""
import sys
import os
import re
import math
import struct

# 导入 compare_all.py 中的函数
from compare_all import float_to_fp16, float_to_fp32, AlgorithmEvaluator, calculate_penalty

FP16_MAX = 65504.0
FP32_MAX = 3.4028235e+38

class DetailedEvaluator(AlgorithmEvaluator):
    """带详细日志的评估器"""
    
    def __init__(self, values, verbose=True):
        super().__init__(values)
        self.verbose = verbose
        self.step_count = 0
    
    def evaluate_expr(self, expr, precision='d', depth=0):
        """评估表达式，带详细日志"""
        expr = expr.strip()
        indent = "  " * depth
        
        if self.verbose:
            print(f"{indent}[Step {self.step_count}] Evaluating: {expr[:80]}...", file=sys.stderr)
        
        if re.match(r'^\d+$', expr):
            idx = int(expr)
            self.access_order.append(idx)
            val = self.values[idx]
            if self.verbose:
                print(f"{indent}  -> Value[{idx}] = {val:.6e}", file=sys.stderr)
            return val
        
        match = re.match(r'\{([hsd]):(.+)\}$', expr)
        if not match:
            raise ValueError(f"无法解析表达式: {expr}")
        
        prec = match.group(1)
        content = match.group(2)
        parts = self._split_parts(content)
        
        if self.verbose:
            print(f"{indent}  Precision: {prec}, Parts: {len(parts)}", file=sys.stderr)
        
        # 递归评估每个部分
        results = []
        for i, part in enumerate(parts):
            self.step_count += 1
            result = self.evaluate_expr(part, prec, depth + 1)
            results.append(result)
            if self.verbose:
                print(f"{indent}  Part {i+1} result: {result:.6e}", file=sys.stderr)
                if abs(result) == float('inf'):
                    print(f"{indent}    ❌ INF detected!", file=sys.stderr)
                if abs(result) == float('nan'):
                    print(f"{indent}    ❌ NaN detected!", file=sys.stderr)
        
        # 按精度求和
        total = 0.0
        if self.verbose:
            print(f"{indent}  Summing {len(results)} values with precision {prec}:", file=sys.stderr)
        
        for i, val in enumerate(results):
            old_total = total
            
            if prec == 'h':
                fp16_total = float_to_fp16(total)
                fp16_val = float_to_fp16(val)
                fp16_sum = float_to_fp16(fp16_total + fp16_val)
                total = fp16_sum
                
                if self.verbose:
                    print(f"{indent}    [{i+1}] {old_total:.6e} + {val:.6e}", file=sys.stderr)
                    print(f"{indent}         -> FP16: {fp16_total:.6e} + {fp16_val:.6e} = {fp16_sum:.6e}", file=sys.stderr)
                    if abs(fp16_sum) == float('inf'):
                        print(f"{indent}         ❌ FP16 overflow!", file=sys.stderr)
                    if abs(fp16_total) > FP16_MAX or abs(fp16_val) > FP16_MAX:
                        print(f"{indent}         ⚠️  Input > FP16_MAX", file=sys.stderr)
                        
            elif prec == 's':
                fp32_total = float_to_fp32(total)
                fp32_val = float_to_fp32(val)
                fp32_sum = float_to_fp32(fp32_total + fp32_val)
                total = fp32_sum
                
                if self.verbose:
                    print(f"{indent}    [{i+1}] {old_total:.6e} + {val:.6e}", file=sys.stderr)
                    print(f"{indent}         -> FP32: {fp32_total:.6e} + {fp32_val:.6e} = {fp32_sum:.6e}", file=sys.stderr)
                    if abs(fp32_sum) == float('inf'):
                        print(f"{indent}         ❌ FP32 overflow!", file=sys.stderr)
                    if abs(fp32_total) > FP32_MAX or abs(fp32_val) > FP32_MAX:
                        print(f"{indent}         ⚠️  Input > FP32_MAX", file=sys.stderr)
                    # 检查中间和是否超过FP32_MAX
                    intermediate_sum = fp32_total + fp32_val
                    if abs(intermediate_sum) > FP32_MAX:
                        print(f"{indent}         ❌ Intermediate sum {intermediate_sum:.6e} > FP32_MAX!", file=sys.stderr)
                        
            else:  # 'd'
                total = total + val
                if self.verbose:
                    print(f"{indent}    [{i+1}] {old_total:.6e} + {val:.6e} = {total:.6e}", file=sys.stderr)
        
        if self.verbose:
            print(f"{indent}  Final result: {total:.6e}", file=sys.stderr)
            if abs(total) == float('inf'):
                print(f"{indent}  ❌ Final result is INF!", file=sys.stderr)
            if abs(total) == float('nan'):
                print(f"{indent}  ❌ Final result is NaN!", file=sys.stderr)
        
        return total


def evaluate_with_log(input_path, output_path):
    """带详细日志的评估"""
    with open(input_path, 'r') as f:
        data = f.read().split()
    
    n = int(data[0])
    values = [0.0] + [float(x) for x in data[1:n+1]]
    
    with open(output_path, 'r') as f:
        algorithm = f.read().strip()
    
    print("=" * 80, file=sys.stderr)
    print("详细评估日志", file=sys.stderr)
    print("=" * 80, file=sys.stderr)
    print(f"输入文件: {input_path}", file=sys.stderr)
    print(f"输出文件: {output_path}", file=sys.stderr)
    print(f"N = {n}", file=sys.stderr)
    print(f"算法长度: {len(algorithm)} 字符", file=sys.stderr)
    print(f"算法预览: {algorithm[:200]}...", file=sys.stderr)
    print("=" * 80, file=sys.stderr)
    print(file=sys.stderr)
    
    evaluator = DetailedEvaluator(values, verbose=True)
    
    try:
        result = evaluator.evaluate_expr(algorithm)
        exact = sum(values[1:])
        
        print(file=sys.stderr)
        print("=" * 80, file=sys.stderr)
        print("评估结果", file=sys.stderr)
        print("=" * 80, file=sys.stderr)
        print(f"计算结果: {result:.6e}", file=sys.stderr)
        print(f"精确值:   {exact:.6e}", file=sys.stderr)
        
        if abs(result) == float('inf'):
            print("❌ 计算结果为 INF!", file=sys.stderr)
        elif abs(result) == float('nan'):
            print("❌ 计算结果为 NaN!", file=sys.stderr)
        else:
            if exact != 0:
                relative_error = abs(result - exact) / abs(exact)
                print(f"相对误差: {relative_error:.6e}", file=sys.stderr)
            else:
                relative_error = abs(result)
                print(f"绝对误差: {relative_error:.6e}", file=sys.stderr)
        
    except Exception as e:
        print(f"❌ 评估失败: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        raise


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("使用方法: python evaluate_with_log.py <input_file> <output_file>", file=sys.stderr)
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    if not os.path.exists(input_path):
        print(f"错误: 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)
    
    if not os.path.exists(output_path):
        print(f"错误: 输出文件不存在: {output_path}", file=sys.stderr)
        sys.exit(1)
    
    evaluate_with_log(input_path, output_path)

