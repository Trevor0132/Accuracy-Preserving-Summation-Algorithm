"""
全半精度版本 - 测试精度极限
如果能保持精度，这将是成本最低的方案
C ≈ 1.0，理论最高得分
"""
import sys


def parse_input(input_path):
    with open(input_path, 'r') as f:
        data = f.read().split()
    n = int(data[0])
    values = [(i, float(data[i])) for i in range(1, n + 1)]
    return n, values


def build_all_half(n, values):
    """
    全半精度分层求和
    按绝对值排序后分层
    """
    block_size = 16
    
    if n <= 1:
        return "1"
    
    # 按绝对值排序
    sorted_values = sorted(values, key=lambda x: abs(x[1]))
    sorted_indices = [v[0] for v in sorted_values]
    
    if n <= block_size:
        idx_str = ','.join(str(i) for i in sorted_indices)
        return f"{{h:{idx_str}}}"
    
    # 第一层
    current_level = []
    for i in range(0, n, block_size):
        block_indices = sorted_indices[i:i + block_size]
        if len(block_indices) > 1:
            idx_str = ','.join(str(i) for i in block_indices)
            current_level.append(f"{{h:{idx_str}}}")
        else:
            current_level.append(str(block_indices[0]))
    
    # 继续分层，全用半精度
    while len(current_level) > 1:
        if len(current_level) <= block_size:
            block_str = ','.join(current_level)
            return f"{{h:{block_str}}}"
        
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
        print("Usage: python solution_v9_all_half.py <input_file> <output_file>", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    n, values = parse_input(input_path)
    output = build_all_half(n, values)

    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(output + '\n')

    print(f"Solution written to {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

