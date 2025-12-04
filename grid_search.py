"""
参数网格搜索脚本
用于找到能够获得最高分的参数组合
"""
import sys
import subprocess
import os
import itertools
from compare_all import evaluate_solution

# 参数搜索空间
PARAM_GRID = {
    'B1': [8, 16, 32],
    'B2': [8, 16, 32],
    'N_THRESHOLD': [32, 48, 64, 80, 96],
    'FP16_MAX': [60000, 65000, 70000],
    'FP16_MIN': [1e-5, 1e-4, 1e-3],
    'SUM_CHECK_MULTIPLIER': [1.0, 1.5, 2.0, 2.5, 3.0],
    'SMALL_N_USE_FP64': [True, False],
}

# 粗搜索参数（减少搜索空间）
COARSE_GRID = {
    'B1': [16],  # 固定，避免内存惩罚
    'B2': [16],  # 固定，避免内存惩罚
    'N_THRESHOLD': [32, 48, 64, 80, 96],
    'FP16_MAX': [65000],  # 固定标准值
    'FP16_MIN': [1e-4],   # 固定标准值
    'SUM_CHECK_MULTIPLIER': [1.0, 1.5, 2.0, 2.5, 3.0],
    'SMALL_N_USE_FP64': [True, False],
}

# 优化搜索参数（基于粗搜索结果分析）
# 分析发现：
# 1. SMALL_N_USE_FP64=True时得分高1122分，必须固定为True
# 2. SUM_CHECK_MULTIPLIER=1.0最优，固定为1.0
# 3. N_THRESHOLD越大越好，96最优，尝试更大值
# 4. 需要搜索FP16_MAX和FP16_MIN的边界值
OPTIMIZED_GRID = {
    'B1': [16],  # 固定，避免内存惩罚
    'B2': [16],  # 固定，避免内存惩罚
    'N_THRESHOLD': [96, 112, 128, 144, 160],  # 96最优，尝试更大值
    'FP16_MAX': [60000, 65000, 70000],  # 搜索边界值
    'FP16_MIN': [1e-5, 1e-4, 1e-3],  # 搜索边界值
    'SUM_CHECK_MULTIPLIER': [1.0],  # 固定最优值
    'SMALL_N_USE_FP64': [True],  # 固定最优值
}

# 进一步优化搜索（基于优化搜索结果）
# 分析发现：N_THRESHOLD=160最优，但可以尝试更大值
# FP16_MAX=60000最优，FP16_MIN=1e-5最优
FINE_TUNED_GRID = {
    'B1': [16],  # 固定
    'B2': [16],  # 固定
    'N_THRESHOLD': [160, 176, 192, 224, 256],  # 160最优，尝试更大值
    'FP16_MAX': [60000],  # 固定最优值
    'FP16_MIN': [1e-5],  # 固定最优值
    'SUM_CHECK_MULTIPLIER': [1.0],  # 固定
    'SMALL_N_USE_FP64': [True],  # 固定
}

def generate_solution_code(params):
    """根据参数生成solution.py代码"""
    # 转义参数值
    fp16_min_str = f"{params['FP16_MIN']:.10e}" if params['FP16_MIN'] < 1 else str(params['FP16_MIN'])
    
    # 使用字符串拼接而不是f-string，避免格式化问题
    code = '''"""
Accuracy-Preserving Summation Algorithm - Grid Search Version
参数: ''' + str(params) + '''
"""
import sys

B1 = ''' + str(params['B1']) + '''
B2 = ''' + str(params['B2']) + '''
N_THRESHOLD = ''' + str(params['N_THRESHOLD']) + '''
FP16_MAX = ''' + str(params['FP16_MAX']) + '''
FP16_MIN = ''' + fp16_min_str + '''
SUM_CHECK_MULTIPLIER = ''' + str(params['SUM_CHECK_MULTIPLIER']) + '''
SMALL_N_USE_FP64 = ''' + str(params['SMALL_N_USE_FP64']) + '''

def is_fp16_safe(chunk_values):
    """检查块是否安全使用FP16"""
    if not chunk_values:
        return True
    
    max_abs = max(abs(v) for _, v in chunk_values)
    abs_sum = sum(abs(v) for _, v in chunk_values)
    
    if max_abs > FP16_MAX or abs_sum > FP16_MAX:
        return False
    
    non_zero = [abs(v) for _, v in chunk_values if abs(v) > 0]
    if non_zero and min(non_zero) < FP16_MIN:
        return False
    
    return True

def check_global_fp16_safe(values):
    """全局检测"""
    if not values:
        return True
    
    max_abs = max(abs(v) for _, v in values)
    
    if max_abs > FP16_MAX:
        return False
    
    pos_sum = sum(v for _, v in values if v > 0)
    neg_sum = abs(sum(v for _, v in values if v < 0))
    max_possible_sum = max(pos_sum, neg_sum)
    
    # 使用可调的累加和检查倍数
    if max_possible_sum > FP16_MAX * SUM_CHECK_MULTIPLIER:
        return False
    
    non_zero = [abs(v) for _, v in values if abs(v) > 0]
    if non_zero and min(non_zero) < FP16_MIN:
        return False
    
    return True

def build_leaf_blocks(values, block_size):
    """构建叶子块，块内排序"""
    blocks = []
    for i in range(0, len(values), block_size):
        chunk = values[i:min(i + block_size, len(values))]
        chunk = sorted(chunk, key=lambda x: abs(x[1]))
        
        indices = [x[0] for x in chunk]
        val = sum(x[1] for x in chunk)
        
        if is_fp16_safe(chunk):
            precision = 'h'
        else:
            max_abs = max(abs(x[1]) for x in chunk)
            precision = 's' if max_abs <= 3.4e38 else 'd'
        
        if len(indices) == 1:
            blocks.append((indices[0], val, precision))
        else:
            expr = "{" + precision + ":" + ",".join(indices) + "}"
            blocks.append((expr, val, precision))
    return blocks

def reduce_level(blocks, use_fp16=True, block_size=B2):
    """递归归约，全局排序"""
    if len(blocks) == 1:
        return blocks[0][0]
    
    blocks.sort(key=lambda x: abs(x[1]))
    
    all_h = all(x[2] == 'h' for x in blocks)
    
    groups = []
    for i in range(0, len(blocks), block_size):
        chunk = blocks[i:min(i + block_size, len(blocks))]
        parts = [x[0] for x in chunk]
        val = sum(x[1] for x in chunk)
        
        if len(parts) == 1:
            groups.append((parts[0], val, chunk[0][2]))
        else:
            if use_fp16 and all_h and len(blocks) <= block_size:
                precision = 'h'
            else:
                precision = 'd'
            expr = "{" + precision + ":" + ",".join(parts) + "}"
            groups.append((expr, val, precision))
    
    if len(groups) == 1:
        return groups[0][0]
    return reduce_level(groups, use_fp16, block_size)

def solve():
    if len(sys.argv) < 3:
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    with open(input_path, 'r') as file:
        content = file.read().split()
    
    if not content:
        return
    
    N = int(content[0])
    
    if N == 0:
        with open(output_path, 'w') as file: file.write("0")
        return
    if N == 1:
        with open(output_path, 'w') as file: file.write("1")
        return
    
    values = []
    for i in range(N):
        values.append((str(i + 1), float(content[i + 1])))
    
    # 根据参数决定小N策略
    if N <= N_THRESHOLD:
        if SMALL_N_USE_FP64:
            # 强制用FP64
            indices_str = ",".join(str(i) for i in range(1, N + 1))
            result = "{" + "d:" + indices_str + "}"
            with open(output_path, 'w') as file: file.write(result + '\\n')
            return
        else:
            # 检查FP16安全性
            if check_global_fp16_safe(values):
                # 按绝对值排序
                sorted_values = sorted(values, key=lambda x: abs(x[1]))
                sorted_indices = [x[0] for x in sorted_values]
                indices_str = ",".join(sorted_indices)
                result = "{" + "h:" + indices_str + "}"
                with open(output_path, 'w') as file: file.write(result + '\\n')
                return
            else:
                # FP16不安全，用FP64
                indices_str = ",".join(str(i) for i in range(1, N + 1))
                result = "{" + "d:" + indices_str + "}"
                with open(output_path, 'w') as file: file.write(result + '\\n')
                return
    
    # 大N：检查是否可以用FP16
    use_fp16_globally = check_global_fp16_safe(values)
    
    blocks = build_leaf_blocks(values, B1)
    result = reduce_level(blocks, use_fp16_globally, B2)
    
    with open(output_path, 'w') as file:
        file.write(result + '\\n')

if __name__ == "__main__":
    solve()
'''
    return code

def evaluate_params(params, cases_dir="cases", max_cases=None):
    """评估参数组合的总分"""
    # 生成临时solution文件
    temp_solution = "solution_grid_search_temp.py"
    with open(temp_solution, 'w', encoding='utf-8') as f:
        f.write(generate_solution_code(params))
    
    try:
        case_files = sorted([f for f in os.listdir(cases_dir) if f.endswith('.txt')])
        if max_cases:
            case_files = case_files[:max_cases]
        
        total_score = 0.0
        success_count = 0
        
        for case_file in case_files:
            input_path = os.path.join(cases_dir, case_file)
            output_path = f"temp_output_{case_file}"
            
            # 运行solution
            cmd = [sys.executable, temp_solution, input_path, output_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0 and os.path.exists(output_path):
                try:
                    eval_result = evaluate_solution(input_path, output_path)
                    total_score += eval_result['score']
                    success_count += 1
                except:
                    pass
            
            if os.path.exists(output_path):
                os.remove(output_path)
        
        return total_score, success_count
    finally:
        if os.path.exists(temp_solution):
            os.remove(temp_solution)

def grid_search(grid_config, cases_dir="cases", max_cases=None, verbose=True):
    """执行网格搜索"""
    # 生成所有参数组合
    param_names = list(grid_config.keys())
    param_values = list(grid_config.values())
    all_combinations = list(itertools.product(*param_values))
    
    total_combinations = len(all_combinations)
    print(f"开始网格搜索，共 {total_combinations} 种参数组合")
    print("="*80)
    
    best_score = -1
    best_params = None
    results = []
    
    for idx, combination in enumerate(all_combinations, 1):
        params = dict(zip(param_names, combination))
        
        if verbose:
            print(f"[{idx}/{total_combinations}] 测试参数: {params}")
        
        try:
            score, success_count = evaluate_params(params, cases_dir, max_cases)
            
            if verbose:
                print(f"  得分: {score:.4f} (成功: {success_count}/{len(os.listdir(cases_dir)) if not max_cases else max_cases})")
            
            results.append((params, score, success_count))
            
            if score > best_score:
                best_score = score
                best_params = params
                if verbose:
                    print(f"  ⭐ 新的最佳得分!")
        
        except Exception as e:
            if verbose:
                print(f"  错误: {e}")
        
        if verbose:
            print()
    
    # 排序结果
    results.sort(key=lambda x: x[1], reverse=True)
    
    print("="*80)
    print("网格搜索完成!")
    print(f"最佳参数组合: {best_params}")
    print(f"最佳得分: {best_score:.4f}")
    print()
    print("Top 10 参数组合:")
    print("-"*80)
    for i, (params, score, success) in enumerate(results[:10], 1):
        print(f"{i}. 得分: {score:.4f} | 参数: {params}")
    
    return best_params, best_score, results

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='参数网格搜索')
    parser.add_argument('--coarse', action='store_true', help='使用粗搜索（减少搜索空间）')
    parser.add_argument('--optimized', action='store_true', help='使用优化搜索（基于粗搜索结果分析）')
    parser.add_argument('--fine-tuned', action='store_true', help='使用精细搜索（基于优化搜索结果，尝试更大的N_THRESHOLD）')
    parser.add_argument('--max-cases', type=int, default=None, help='最大测试用例数（用于快速测试）')
    parser.add_argument('--verbose', action='store_true', default=True, help='显示详细信息')
    
    args = parser.parse_args()
    
    if args.fine_tuned:
        grid = FINE_TUNED_GRID
    elif args.optimized:
        grid = OPTIMIZED_GRID
    elif args.coarse:
        grid = COARSE_GRID
    else:
        grid = PARAM_GRID
    
    best_params, best_score, results = grid_search(
        grid, 
        max_cases=args.max_cases,
        verbose=args.verbose
    )
    
    # 保存结果
    with open('grid_search_results.txt', 'w', encoding='utf-8') as f:
        f.write(f"最佳参数组合: {best_params}\n")
        f.write(f"最佳得分: {best_score:.4f}\n\n")
        f.write("所有结果（按得分排序）:\n")
        f.write("-"*80 + "\n")
        for params, score, success in results:
            f.write(f"得分: {score:.4f} | 参数: {params}\n")

if __name__ == "__main__":
    main()

