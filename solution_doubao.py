import sys
import math
import random
from decimal import Decimal, getcontext
from typing import List, Tuple

# 全局配置（与之前一致）
TARGET_A: float = 0.1
MIN_VAL: float = 1e-20
BLOCK_SIZE: int = 1000
RANDOM_STEPS: int = 50
MAX_ITER: int = 1
getcontext().prec = 50
random.seed(42)

# ------------------------------ 核心函数（复用之前的算法） ------------------------------
def compute_S_e(seq: List[float]) -> float:
    try:
        decimal_seq = [Decimal(str(num)) for num in seq]
        return float(sum(decimal_seq))
    except:
        return float('inf')  # 处理溢出场景

def compute_Sc(seq: List[float]) -> float:
    sc = 0.0
    for num in seq:
        sc += num
    return sc

def compute_A(S_c: float, S_e: float) -> float:
    if math.isinf(S_c) or math.isinf(S_e) or math.isnan(S_c) or math.isnan(S_e):
        return float('nan')
    numerator = abs(S_c - S_e)
    denominator = max(abs(S_e), MIN_VAL)
    rel_error = numerator / denominator
    inner_max = max(rel_error, MIN_VAL)
    return math.pow(inner_max, 0.05)

def block_random_greedy(seq: List[float], S_e: float) -> List[float]:
    n = len(seq)
    best_seq = seq.copy()
    best_A = compute_A(compute_Sc(best_seq), S_e)
    # 扩大随机交换范围（非仅相邻）+ 增加迭代次数
    for _ in range(MAX_ITER * 100):  # 提升迭代次数
        # 随机交换两个不相邻元素
        i = random.randint(0, n-1)
        j = random.randint(0, n-1)
        while i == j:
            j = random.randint(0, n-1)
        # 交换并评估
        seq[i], seq[j] = seq[j], seq[i]
        current_A = compute_A(compute_Sc(seq), S_e)
        if abs(current_A - TARGET_A) < abs(best_A - TARGET_A):
            best_A = current_A
            best_seq = seq.copy()
        else:
            # 还原交换
            seq[i], seq[j] = seq[j], seq[i]
        # 提前终止（达标时）
        if abs(best_A - TARGET_A) < 1e-4:
            break
    return best_seq

def solve(seq: List[float]) -> Tuple[float, float, bool]:
    S_e = compute_S_e(seq)
    optimized_seq = block_random_greedy(seq.copy(), S_e)
    final_Sc = compute_Sc(optimized_seq)
    final_A = compute_A(final_Sc, S_e)
    is_achieved = abs(final_A - TARGET_A) < 0.001 if not math.isnan(final_A) else False
    return final_A, compute_Sc(optimized_seq), is_achieved

def build_expression_from_order(values: List[float], order_indices: List[int]) -> str:
    """
    根据优化后的索引顺序构建表达式
    全用fp64（所有节点使用'd'精度）
    使用线性链表结构，保持累加顺序
    
    参数：
    - values: 原始值数组
    - order_indices: 优化后的索引顺序（1-based）
    
    返回：表达式字符串
    """
    if len(order_indices) == 0:
        return ""
    if len(order_indices) == 1:
        return str(order_indices[0])
    
    # 使用线性链表结构：{d:{d:{d:1,2},3},4}
    # 完全保持优化的线性累加顺序 ((a+b)+c)+d
    result = str(order_indices[0])
    for idx in order_indices[1:]:
        result = f"{{d:{result},{idx}}}"
    
    return result

# ------------------------------ 失效case生成 ------------------------------
def generate_failed_cases() -> List[Tuple[int, List[float], str]]:
    failed_cases = []
    # 失效Case1：极大数+极小数，极小数被吞噬
    n1 = 100
    seq1 = [1e30] + [(-1)**i * 1e-15 for i in range(n1-1)]
    failed_cases.append((n1, seq1, "极大数+极小数，极小数被吞噬"))

    # 失效Case2：大量近似抵消对，误差累积
    n2 = 1000
    seq2 = []
    for _ in range(500):
        seq2.append(1e20)
        seq2.append(-1e20 + 1e-5)  # 每对残留1e-5误差
    failed_cases.append((n2, seq2, "大量近似抵消对，误差累积"))

    # 失效Case3：极端跨度+下溢数
    n3 = 100000
    seq3 = [random.uniform(1e20, 1e30) for _ in range(n3//2)]  # 大数
    seq3 += [random.uniform(1e-310, 1e-300) for _ in range(n3//2)]  # 下溢数（FP64视为0）
    random.shuffle(seq3)
    failed_cases.append((n3, seq3, "极端跨度+下溢数，信息丢失"))

    # 失效Case4：数值溢出
    n4 = 10
    seq4 = [1.8e308] * 5  # FP64最大值≈1.8e308，5个求和溢出为inf
    failed_cases.append((n4, seq4, "数值溢出，求和结果为inf"))

    return failed_cases

# ------------------------------ 主函数：适配题目输入输出格式 ------------------------------
def main():
    """
    主函数：读取输入，应用算法，生成输出
    输入格式：第一行是N，接下来N行是浮点数
    输出格式：表达式字符串，如 {d:{d:1,2},3}
    """
    if len(sys.argv) != 3:
        print("Usage: python solution_doubao.py <input> <output>", file=sys.stderr)
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    try:
        with open(input_path, 'r') as f:
            tokens = f.read().split()
        
        if not tokens:
            return
        
        n = int(tokens[0])
        
        # 边界情况处理
        if n == 0:
            with open(output_path, 'w') as f:
                f.write("0\n")
            return
        if n == 1:
            with open(output_path, 'w') as f:
                f.write("1\n")
            return
        
        # 读取数值
        values = [float(tokens[i+1]) for i in range(n)]
        
        # 创建带索引的值列表（用于后续映射）
        indexed_values = [(i+1, values[i]) for i in range(n)]
        
        # 应用排序算法优化顺序
        S_e = compute_S_e(values)
        optimized_values = block_random_greedy(values.copy(), S_e)
        
        # 将优化后的值映射回原始索引
        # 由于可能有重复值，我们需要更精确的映射
        value_to_indices = {}
        for idx, val in indexed_values:
            if val not in value_to_indices:
                value_to_indices[val] = []
            value_to_indices[val].append(idx)
        
        # 为每个值维护一个使用计数器
        value_counters = {val: 0 for val in value_to_indices.keys()}
        
        # 按照优化后的值顺序，提取对应的索引
        order_indices = []
        for val in optimized_values:
            if val in value_to_indices:
                idx_list = value_to_indices[val]
                counter = value_counters[val]
                if counter < len(idx_list):
                    order_indices.append(idx_list[counter])
                    value_counters[val] += 1
        
        # 构建表达式（全用fp64）
        result = build_expression_from_order(values, order_indices)
        
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
    
    except Exception as e:
        # 发生任何错误时，兜底输出线性FP64
        sys.stderr.write(f"Error: {str(e)}\n")
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            # 简单的线性链表结构
            indices = ','.join([str(i) for i in range(1, n + 1)])
            f.write(f"{{d:{indices}}}\n")

# ------------------------------ 测试执行（保留用于调试） ------------------------------
if __name__ == "__main__":
    # 如果提供了命令行参数，则作为正式解决方案运行
    if len(sys.argv) == 3:
        main()
    else:
        # 否则运行测试用例
        failed_cases = generate_failed_cases()
        print("="*80)
        print("算法失效case测试结果（目标A=0.1，误差<0.001视为达标）")
        print("="*80)
        for idx, (n, seq, desc) in enumerate(failed_cases, 1):
            print(f"\n【失效Case{idx}】{desc}，N={n}")
            final_A, final_Sc, is_achieved = solve(seq)
            print(f"最终A值：{final_A:.6f}" if not math.isnan(final_A) else "最终A值：nan")
            print(f"最终S_c：{final_Sc:.6e}" if not math.isinf(final_Sc) else "最终S_c：inf")
            print(f"是否达到目标：{'❌ 未达标' if not is_achieved else '✅ 达标'}")
            if not is_achieved:
                if not math.isnan(final_A):
                    print(f"A值与目标误差：{abs(final_A - TARGET_A):.2e}（远超0.001）")
                else:
                    print(f"失效原因：求和溢出，A值无意义")
        print("\n" + "="*80)