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
        print(f"  操作成本 W:   {result['W']}")
        print(f"  内存惩罚 P:   {format_number(result['P'], 6)}")
        print(f"  单位成本 C:   {format_number(result['C'], 6)}")
        print(f"  数据得分 D:   {format_number(result['D'], 6)}")
        print(f"  总分 Score:   {format_number(result['score'], 6)}")
        print("-" * 80)
        print()
        
        # 详细分析
        print("详细分析:")
        print("-" * 80)
        
        # 精度分析
        if result['relative_error'] < 1e-15:
            print(f"  ✓ 精度完美 (相对误差 < 1e-15)")
            print(f"    A = 0.1 (最优)")
        else:
            print(f"  ⚠️  精度损失 (相对误差 = {format_number(result['relative_error'], 10)})")
            print(f"    A = {format_number(result['A'], 6)}")
            if result['A'] > 0.1:
                print(f"    建议: 优化算法以减少误差")
        
        # 成本分析
        print()
        print(f"  操作成本 W = {result['W']}")
        if result['P'] > 0:
            print(f"  内存惩罚 P = {format_number(result['P'], 6)}")
            print(f"    ⚠️  存在内存惩罚，建议优化内存访问模式")
        else:
            print(f"  内存惩罚 P = 0")
            print(f"    ✓ 无内存惩罚")
        
        print(f"  单位成本 C = (W + P) / (N - 1) = {format_number(result['C'], 6)}")
        
        # 得分分析
        print()
        print(f"  数据得分 D = 10.0 / sqrt(C + 0.5) = {format_number(result['D'], 6)}")
        print(f"  总分 Score = D / A = {format_number(result['score'], 6)}")
        
        # 理论分析
        print()
        print("理论参考:")
        print("-" * 80)
        if result['n'] <= 256:
            print(f"  小N策略 (N ≤ 256):")
            print(f"    理论上限: Score = 47.14 (全FP64, C=4.0, A=0.1)")
        else:
            print(f"  大N策略 (N > 256):")
            print(f"    理论上限: Score = 81.65 (全FP16, C=1.0, A=0.1)")
        
        current_score = result['score']
        if result['n'] <= 256:
            theoretical_max = 47.14
        else:
            theoretical_max = 81.65
        
        efficiency = (current_score / theoretical_max) * 100 if theoretical_max > 0 else 0
        print(f"  当前得分: {format_number(current_score, 6)}")
        print(f"  理论效率: {format_number(efficiency, 2)}%")
        
        if efficiency >= 95:
            print(f"    ✓ 接近理论上限，表现优秀！")
        elif efficiency >= 80:
            print(f"    ✓ 表现良好，仍有优化空间")
        elif efficiency >= 60:
            print(f"    ⚠️  表现一般，建议优化")
        else:
            print(f"    ⚠️  表现较差，需要大幅优化")
        
        print("=" * 80)
        
    except Exception as e:
        print(f"错误: 评估失败", file=sys.stderr)
        print(f"详细信息: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

