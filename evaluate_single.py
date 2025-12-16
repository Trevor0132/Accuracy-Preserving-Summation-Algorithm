"""
单个测试用例评分脚本

使用方法：
    python evaluate_single.py <input_file> <output_file>

功能：
    - 评估单个测试用例的解决方案
    - 显示详细的评分信息（精度A、操作成本W、惩罚P、单位成本C、数据得分D、总分）
    - 帮助调试和优化解决方案
"""
import sys
import os

# 导入 compare_all.py 中的评估函数
from compare_all import evaluate_solution


def format_number(num, precision=6):
    """格式化数字显示"""
    if abs(num) == float('inf'):
        return "INF"
    if abs(num) < 1e-10 and abs(num) > 0:
        return f"{num:.2e}"
    return f"{num:.{precision}f}"


def main():
    if len(sys.argv) != 3:
        print("使用方法: python evaluate_single.py <input_file> <output_file>", file=sys.stderr)
        print("示例: python evaluate_single.py cases/01.txt output.txt", file=sys.stderr)
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    # 检查文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)
    
    if not os.path.exists(output_path):
        print(f"错误: 输出文件不存在: {output_path}", file=sys.stderr)
        sys.exit(1)
    
    try:
        # 评估解决方案
        result = evaluate_solution(input_path, output_path)
        
        # 显示结果
        print("=" * 80)
        print("测试用例评估结果")
        print("=" * 80)
        print(f"输入文件: {input_path}")
        print(f"输出文件: {output_path}")
        print(f"数据规模: N = {result['n']}")
        print()
        
        print("评分详情:")
        print("-" * 80)
        print(f"  相对误差:     {format_number(result['relative_error'], 10)}")
        print(f"  精度得分 A:   {format_number(result['A'], 6)}")
        print("-" * 80)
        print()
        
        # 详细分析 - 只关注精度
        print("详细分析:")
        print("-" * 80)
        
        # 精度分析
        if result['A'] <= 0.1:
            print(f"  ✓ 精度要求达标 (A ≤ 0.1)")
            print(f"    相对误差: {format_number(result['relative_error'], 10)}")
        else:
            print(f"  ⚠️  精度要求未达标 (A = {format_number(result['A'], 6)} > 0.1)")
            print(f"    相对误差: {format_number(result['relative_error'], 10)}")
            print(f"    建议: 优化算法以减少误差")
        
        print("=" * 80)
        
    except Exception as e:
        print(f"错误: 评估失败", file=sys.stderr)
        print(f"详细信息: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()