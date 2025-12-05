"""
Accuracy-Preserving Summation Algorithm - All FP16 Version

策略说明：
- 所有case都使用全FP16分层求和
- 按绝对值全局排序后分层，所有层都用h
- 不做任何安全检查，直接使用FP16
- 理论上成本C≈1.0，得分81.65（理论上限）
- 但可能在某些case上出现精度损失或inf错误

注意：这是一个激进版本，用于测试FP16的极限性能
"""
import sys

B1 = 16  # 块大小

def build_all_half_hierarchical(n, sorted_indices):
    """
    全FP16分层求和
    按绝对值排序后的索引列表，分层求和，所有层都用h
    """
    block_size = 16
    
    if n <= 1:
        return "1"
    
    # 如果N <= 16，直接返回
    if n <= block_size:
        idx_str = ','.join(sorted_indices)
        return f"{{h:{idx_str}}}"
    
    # 第一层：16元素块
    current_level = []
    for i in range(0, n, block_size):
        block_indices = sorted_indices[i:i + block_size]
        if len(block_indices) > 1:
            idx_str = ','.join(block_indices)
            current_level.append(f"{{h:{idx_str}}}")
        else:
            current_level.append(block_indices[0])
    
    # 继续分层，全用半精度
    while len(current_level) > 1:
        if len(current_level) <= block_size:
            # 最后一层，直接合并
            block_str = ','.join(current_level)
            return f"{{h:{block_str}}}"
        
        # 下一层：继续16块一组
        next_level = []
        for i in range(0, len(current_level), block_size):
            chunk = current_level[i:i + block_size]
            if len(chunk) > 1:
                chunk_str = ','.join(chunk)
                next_level.append(f"{{h:{chunk_str}}}")
            else:
                next_level.append(chunk[0])
        current_level = next_level
    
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
    for i in range(n):
        values.append((str(i + 1), float(data[i + 1])))
    
    # 所有case都使用全FP16分层求和
    # 按绝对值全局排序（提升精度）
    sorted_values = sorted(values, key=lambda x: abs(x[1]))
    sorted_indices = [x[0] for x in sorted_values]
    
    # 全FP16分层求和
    result = build_all_half_hierarchical(n, sorted_indices)
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    main()

