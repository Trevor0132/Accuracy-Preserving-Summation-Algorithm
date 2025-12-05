"""
Accuracy-Preserving Summation Algorithm - All FP16 Version (Optimized)

策略说明：
- 尽量使用FP16分层求和，降低成本
- 按绝对值全局排序后分层，提升精度
- 添加安全检查：当块和超过FP16_MAX时，自动降级到FP32或FP64
- 避免INF错误，同时尽量保持低成本

优化点：
- 检测块和是否超过FP16_MAX，自动选择合适精度
- 单个值超过FP16_MAX时使用FP32
- 块和超过FP16_MAX时使用FP32
- 块和超过FP32_MAX时使用FP64
"""
import sys
import struct

# FP16限制
FP16_MAX = 65504.0  # IEEE 754 binary16 最大正常数
FP16_MIN = 6.103515625e-5  # IEEE 754 binary16 最小正常数
FP32_MAX = 3.4028235e+38  # IEEE 754 binary32 最大正常数

def float_to_fp16(x):
    """将双精度转换为半精度，用于检测溢出"""
    try:
        packed = struct.pack('e', x)
        result = struct.unpack('e', packed)[0]
        if abs(result) == float('inf') and abs(x) != float('inf'):
            log_error(f"  FP16溢出: {x:.6e} -> INF")
        return result
    except (OverflowError, struct.error):
        log_error(f"  FP16转换异常: {x:.6e} -> INF")
        return float('inf') if x > 0 else float('-inf')

def float_to_fp32(x):
    """将双精度转换为单精度，用于检测溢出"""
    try:
        packed = struct.pack('f', x)
        result = struct.unpack('f', packed)[0]
        if abs(result) == float('inf') and abs(x) != float('inf'):
            log_error(f"  FP32溢出: {x:.6e} -> INF")
        return result
    except (OverflowError, struct.error):
        log_error(f"  FP32转换异常: {x:.6e} -> INF")
        return float('inf') if x > 0 else float('-inf')

def log_info(msg):
    """输出日志到stderr"""
    print(f"[INFO] {msg}", file=sys.stderr)

def log_warning(msg):
    """输出警告到stderr"""
    print(f"[WARNING] {msg}", file=sys.stderr)

def log_error(msg):
    """输出错误到stderr"""
    print(f"[ERROR] {msg}", file=sys.stderr)

B1 = 16  # 块大小

def check_block_safe_for_precision(values, precision):
    """
    检查块内求和过程是否安全使用指定精度
    模拟求和过程，检查中间累积值是否超过精度限制
    """
    if precision == 'h':
        max_allowed = FP16_MAX
    elif precision == 's':
        max_allowed = FP32_MAX
    else:
        return True  # FP64 总是安全的
    
    # 模拟求和过程，检查中间累积值
    total = 0.0
    for val in values:
        if precision == 'h':
            fp_total = float_to_fp16(total)
            fp_val = float_to_fp16(val)
            # 检查中间和是否超过限制
            intermediate = fp_total + fp_val
            if abs(intermediate) > max_allowed:
                return False
            total = float_to_fp16(intermediate)
        elif precision == 's':
            fp_total = float_to_fp32(total)
            fp_val = float_to_fp32(val)
            intermediate = fp_total + fp_val
            if abs(intermediate) > max_allowed:
                return False
            total = float_to_fp32(intermediate)
    
    return True

def choose_precision(max_val, block_sum, block_values=None):
    """
    根据最大值、块和以及块内求和过程选择合适精度
    返回: 'h', 's', 或 'd'
    """
    # 如果单个值超过FP32_MAX，必须用FP64
    if abs(max_val) > FP32_MAX:
        return 'd'
    
    # 如果块和超过FP32_MAX，必须用FP64
    if abs(block_sum) > FP32_MAX:
        return 'd'
    
    # 如果单个值或块和超过FP16_MAX，先尝试FP32
    if abs(max_val) > FP16_MAX or abs(block_sum) > FP16_MAX:
        # 检查FP32是否安全
        if block_values and not check_block_safe_for_precision(block_values, 's'):
            return 'd'  # FP32也不安全，必须用FP64
        return 's'
    
    # 尝试使用FP16，但需要检查块内求和过程是否安全
    if block_values:
        if not check_block_safe_for_precision(block_values, 'h'):
            # FP16不安全，尝试FP32
            if not check_block_safe_for_precision(block_values, 's'):
                return 'd'  # FP32也不安全，必须用FP64
            return 's'
    
    # FP16安全
    return 'h'

def build_all_half_hierarchical(n, sorted_indices, values_dict, level=0):
    """
    智能精度分层求和
    按绝对值排序后的索引列表，分层求和，根据数据范围自动选择精度
    """
    block_size = 16
    
    if n <= 1:
        return "1"
    
    # 如果N <= 16，直接返回
    if n <= block_size:
        idx_str = ','.join(sorted_indices)
        # 检查块内数据
        block_values = [values_dict[idx] for idx in sorted_indices]
        block_sum = sum(block_values)
        max_val = max(abs(v) for v in block_values)
        
        precision = choose_precision(max_val, block_sum)
        
        log_info(f"Level {level}: Final block (n={n})")
        log_info(f"  Indices: {sorted_indices}")
        log_info(f"  Max abs value: {max_val:.6e}")
        log_info(f"  Block sum: {block_sum:.6e}")
        log_info(f"  Selected precision: {precision}")
        
        if precision != 'h':
            log_warning(f"  ⚠️  Using {precision} instead of h (max={max_val:.6e}, sum={block_sum:.6e})")
        
        return f"{{{precision}:{idx_str}}}"
    
    # 第一层：16元素块
    current_level = []
    current_level_precisions = []  # 记录每个块的精度
    current_level_sums = []  # 记录每个块的和值（用于中间层精度选择）
    log_info(f"Level {level}: Building leaf blocks (n={n}, blocks={n//block_size + (1 if n%block_size else 0)})")
    
    for i in range(0, n, block_size):
        block_indices = sorted_indices[i:i + block_size]
        block_values = [values_dict[idx] for idx in block_indices]
        block_sum = sum(block_values)
        max_val = max(abs(v) for v in block_values)
        min_val = min(abs(v) for v in block_values if abs(v) > 0) if any(abs(v) > 0 for v in block_values) else 0
        
        # 智能选择精度（考虑块内求和过程）
        precision = choose_precision(max_val, block_sum, block_values)
        
        # 测试精度转换
        test_fp16 = float_to_fp16(block_sum) if precision == 'h' else None
        test_fp32 = float_to_fp32(block_sum) if precision == 's' else None
        
        block_num = i // block_size + 1
        log_info(f"  Block {block_num}: indices={block_indices[:3]}...{block_indices[-3:] if len(block_indices) > 6 else block_indices}")
        log_info(f"    Max abs: {max_val:.6e}, Min abs: {min_val:.6e}, Sum: {block_sum:.6e}")
        log_info(f"    Selected precision: {precision}")
        
        # 检查溢出风险
        if max_val > FP16_MAX:
            log_warning(f"    ⚠️  Max value {max_val:.6e} > FP16_MAX {FP16_MAX}")
        if abs(block_sum) > FP16_MAX:
            log_warning(f"    ⚠️  Block sum {block_sum:.6e} > FP16_MAX {FP16_MAX}")
        if abs(block_sum) > FP32_MAX:
            log_error(f"    ❌ Block sum {block_sum:.6e} > FP32_MAX {FP32_MAX:.6e} -> 必须用FP64!")
        if min_val > 0 and min_val < FP16_MIN:
            log_warning(f"    ⚠️  Min value {min_val:.6e} < FP16_MIN {FP16_MIN} -> 可能下溢!")
        
        # 显示转换测试结果
        if test_fp16 is not None:
            if abs(test_fp16) == float('inf'):
                log_error(f"    ❌ FP16转换测试: {block_sum:.6e} -> INF!")
            else:
                log_info(f"    ✓ FP16转换测试: {block_sum:.6e} -> {test_fp16:.6e}")
        if test_fp32 is not None:
            if abs(test_fp32) == float('inf'):
                log_error(f"    ❌ FP32转换测试: {block_sum:.6e} -> INF!")
            else:
                log_info(f"    ✓ FP32转换测试: {block_sum:.6e} -> {test_fp32:.6e}")
        
        if precision != 'h':
            log_warning(f"    ⚠️  Using {precision} instead of h to avoid overflow")
        
        if len(block_indices) > 1:
            idx_str = ','.join(block_indices)
            current_level.append(f"{{{precision}:{idx_str}}}")
            current_level_precisions.append(precision)
            current_level_sums.append(block_sum)
        else:
            current_level.append(block_indices[0])
            current_level_precisions.append('h')  # 单个元素默认h
            current_level_sums.append(block_values[0] if block_values else 0)
    
    # 继续分层，智能选择精度
    level_num = level + 1
    while len(current_level) > 1:
        log_info(f"Level {level_num}: Reducing {len(current_level)} blocks")
        
        if len(current_level) <= block_size:
            # 最后一层，直接合并
            block_str = ','.join(current_level)
            
            # 计算合并后的总和对精度选择的影响
            # 注意：需要考虑正负号，不能简单用绝对值
            total_sum_abs = sum(abs(s) for s in current_level_sums)
            total_sum_actual = sum(current_level_sums)  # 实际和（考虑正负）
            max_block_sum = max(abs(s) for s in current_level_sums) if current_level_sums else 0
            
            log_info(f"  Final merge: {len(current_level)} blocks")
            log_info(f"    Block sums: {[f'{s:.6e}' for s in current_level_sums]}")
            log_info(f"    Total sum (abs): {total_sum_abs:.6e}")
            log_info(f"    Total sum (actual): {total_sum_actual:.6e}")
            log_info(f"    Max block sum: {max_block_sum:.6e}")
            
            # 选择精度：根据累积和
            if total_sum_abs > FP32_MAX or max_block_sum > FP32_MAX:
                final_precision = 'd'
                log_error(f"    ❌ Total sum {total_sum_abs:.6e} > FP32_MAX -> 必须用FP64!")
            elif total_sum_abs > FP16_MAX or max_block_sum > FP16_MAX or any(p != 'h' for p in current_level_precisions):
                final_precision = 'd'  # 累积和超过FP16_MAX，用d保证精度
                log_warning(f"    ⚠️  Total sum {total_sum_abs:.6e} > FP16_MAX -> 使用FP64")
            else:
                final_precision = 'h'
            
            # 测试最终结果的精度转换
            if final_precision == 'h':
                test_result = float_to_fp16(total_sum_actual)
                if abs(test_result) == float('inf'):
                    log_error(f"    ❌ 最终结果FP16转换: {total_sum_actual:.6e} -> INF! 改用FP64")
                    final_precision = 'd'
            elif final_precision == 's':
                test_result = float_to_fp32(total_sum_actual)
                if abs(test_result) == float('inf'):
                    log_error(f"    ❌ 最终结果FP32转换: {total_sum_actual:.6e} -> INF! 改用FP64")
                    final_precision = 'd'
            
            log_info(f"    Selected precision: {final_precision}")
            if final_precision != 'h':
                log_warning(f"    ⚠️  Using {final_precision} for final merge")
            return f"{{{final_precision}:{block_str}}}"
        
        # 下一层：继续16块一组
        next_level = []
        next_level_precisions = []
        next_level_sums = []
        blocks_in_level = (len(current_level) + block_size - 1) // block_size
        log_info(f"  Grouping into {blocks_in_level} groups of {block_size}")
        
        for i in range(0, len(current_level), block_size):
            chunk = current_level[i:i + block_size]
            chunk_precisions = current_level_precisions[i:i + block_size]
            chunk_sums = current_level_sums[i:i + block_size]
            group_num = i // block_size + 1
            
            # 计算组内累积和（考虑正负号）
            group_sum_abs = sum(abs(s) for s in chunk_sums)
            group_sum_actual = sum(chunk_sums)  # 实际和（考虑正负）
            max_group_block_sum = max(abs(s) for s in chunk_sums) if chunk_sums else 0
            
            log_info(f"  Group {group_num}: {len(chunk)} blocks")
            log_info(f"    Block sums: {[f'{s:.6e}' for s in chunk_sums]}")
            log_info(f"    Group sum (abs): {group_sum_abs:.6e}")
            log_info(f"    Group sum (actual): {group_sum_actual:.6e}")
            log_info(f"    Max block sum: {max_group_block_sum:.6e}")
            
            # 选择精度：根据组内累积和和块精度
            if group_sum_abs > FP32_MAX or max_group_block_sum > FP32_MAX:
                group_precision = 'd'
                log_error(f"    ❌ Group sum {group_sum_abs:.6e} > FP32_MAX -> 必须用FP64!")
            elif group_sum_abs > FP16_MAX or max_group_block_sum > FP16_MAX or any(p != 'h' for p in chunk_precisions):
                group_precision = 'd'  # 组内累积和超过FP16_MAX，用d保证精度
                log_warning(f"    ⚠️  Group sum {group_sum_abs:.6e} > FP16_MAX -> 使用FP64")
            else:
                group_precision = 'h'
            
            # 测试组结果的精度转换
            if group_precision == 'h':
                test_result = float_to_fp16(group_sum_actual)
                if abs(test_result) == float('inf'):
                    log_error(f"    ❌ 组结果FP16转换: {group_sum_actual:.6e} -> INF! 改用FP64")
                    group_precision = 'd'
            elif group_precision == 's':
                test_result = float_to_fp32(group_sum_actual)
                if abs(test_result) == float('inf'):
                    log_error(f"    ❌ 组结果FP32转换: {group_sum_actual:.6e} -> INF! 改用FP64")
                    group_precision = 'd'
            
            log_info(f"    Selected precision: {group_precision}")
            if group_precision != 'h':
                log_warning(f"    ⚠️  Using {group_precision}")
            
            if len(chunk) > 1:
                chunk_str = ','.join(chunk)
                next_level.append(f"{{{group_precision}:{chunk_str}}}")
                next_level_precisions.append(group_precision)
                next_level_sums.append(group_sum_actual)  # 记录组内实际和（考虑正负）
            else:
                next_level.append(chunk[0])
                next_level_precisions.append(chunk_precisions[0] if chunk_precisions else 'h')
                next_level_sums.append(chunk_sums[0] if chunk_sums else 0)
        
        current_level = next_level
        current_level_precisions = next_level_precisions
        current_level_sums = next_level_sums
        level_num += 1
    
    log_info(f"Level {level_num}: Final result (single block)")
    return current_level[0]

def main():
    if len(sys.argv) != 3:
        print("Usage: python solution_all_f16.py <input_file> <output_file>", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    with open(input_path, 'r') as f:
        data = f.read().split()

    if not data:
        return

    n = int(data[0])
    
    if n == 0:
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write("0\n")
        return
    
    if n == 1:
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write("1\n")
        return

    # 读取数据
    values = []
    values_dict = {}  # 索引到值的映射
    for i in range(n):
        val = float(data[i + 1])
        idx = str(i + 1)
        values.append((idx, val))
        values_dict[idx] = val
    
    # 数据统计分析
    log_info("=" * 80)
    log_info(f"Processing case: {input_path}")
    log_info(f"N = {n}")
    
    all_values = [v for _, v in values]
    max_val = max(all_values, key=abs)
    non_zero_vals = [abs(v) for v in all_values if abs(v) > 0]
    min_val = min(non_zero_vals) if non_zero_vals else 0.0
    pos_sum = sum(v for v in all_values if v > 0)
    neg_sum = sum(v for v in all_values if v < 0)
    abs_sum = sum(abs(v) for v in all_values)
    total_sum = sum(all_values)
    
    log_info(f"Data Statistics:")
    log_info(f"  Max abs value: {abs(max_val):.6e} (value: {max_val:.6e})")
    log_info(f"  Min abs value: {abs(min_val):.6e} (value: {min_val:.6e})")
    log_info(f"  Positive sum: {pos_sum:.6e}")
    log_info(f"  Negative sum: {neg_sum:.6e}")
    log_info(f"  Absolute sum: {abs_sum:.6e}")
    log_info(f"  Total sum: {total_sum:.6e}")
    
    # FP16安全检查
    log_info(f"FP16 Safety Check:")
    log_info(f"  FP16_MAX = {FP16_MAX:.6e}")
    log_info(f"  FP16_MIN = {FP16_MIN:.6e}")
    
    if abs(max_val) > FP16_MAX:
        log_warning(f"  ❌ Max value {abs(max_val):.6e} > FP16_MAX -> 会溢出!")
    else:
        log_info(f"  ✓ Max value OK")
    
    if abs(min_val) > 0 and abs(min_val) < FP16_MIN:
        log_warning(f"  ⚠️  Min value {abs(min_val):.6e} < FP16_MIN -> 可能下溢")
    elif abs(min_val) > 0:
        log_info(f"  ✓ Min value OK")
    
    if abs_sum > FP16_MAX:
        log_warning(f"  ⚠️  Absolute sum {abs_sum:.6e} > FP16_MAX -> 累积可能溢出!")
    else:
        log_info(f"  ✓ Absolute sum OK")
    
    if abs(pos_sum) > FP16_MAX or abs(neg_sum) > FP16_MAX:
        log_warning(f"  ⚠️  Partial sum (pos={pos_sum:.6e}, neg={neg_sum:.6e}) > FP16_MAX -> 可能溢出!")
    
    # 测试FP16转换
    fp16_max = float_to_fp16(max_val)
    fp16_total = float_to_fp16(total_sum)
    if abs(fp16_max) == float('inf'):
        log_error(f"  ❌ Max value {max_val:.6e} -> FP16 INF!")
    if abs(fp16_total) == float('inf'):
        log_error(f"  ❌ Total sum {total_sum:.6e} -> FP16 INF!")
    
    log_info("-" * 80)
    
    # 所有case都使用全FP16分层求和
    # 按绝对值全局排序（提升精度）
    sorted_values = sorted(values, key=lambda x: abs(x[1]))
    sorted_indices = [x[0] for x in sorted_values]
    
    log_info(f"Sorting by absolute value:")
    log_info(f"  First 5 indices: {sorted_indices[:5]}")
    log_info(f"  Last 5 indices: {sorted_indices[-5:]}")
    
    # 全FP16分层求和
    log_info("Building hierarchical structure:")
    result = build_all_half_hierarchical(n, sorted_indices, values_dict, level=0)
    
    log_info("=" * 80)
    log_info(f"Final result length: {len(result)} characters")
    log_info(f"Result preview: {result[:100]}..." if len(result) > 100 else f"Result: {result}")
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(result + '\n')
    
    log_info(f"Output written to: {output_path}")
    log_info("=" * 80)

if __name__ == "__main__":
    main()

