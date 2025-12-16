import sys

def solve_pairwise_summation(n):
    """
    构建全双精度平衡二叉树（Pairwise Summation Tree）。
    策略：
    1. 初始化所有叶子节点为字符串列表 ['1', '2', ..., 'n']。
    2. 循环处理列表，每次取两个相邻节点合并为一个父节点 '{d:left,right}'。
    3. 如果某层节点数为奇数，最后一个节点直接保留至下一层处理。
    4. 直到只剩下一个根节点。
    """
    # 1. 初始化叶子节点（保持顺序以消除惩罚 P）
    nodes = [str(i) for i in range(1, n + 1)]

    # 2. 自底向上构建树
    while len(nodes) > 1:
        next_level_nodes = []
        
        # 成对处理
        for i in range(0, len(nodes), 2):
            if i + 1 < len(nodes):
                # 存在右兄弟，创建 fp64 父节点
                left = nodes[i]
                right = nodes[i+1]
                # 构造格式：{d:child1,child2}
                new_node = f"{{d:{left},{right}}}"
                next_level_nodes.append(new_node)
            else:
                # 奇数个节点时的落单节点，直接晋级到下一层
                next_level_nodes.append(nodes[i])
        
        nodes = next_level_nodes

    # 返回最终的根节点字符串
    return nodes[0]

def main():
    # === 参数校验 ===
    if len(sys.argv) != 3:
        print("Usage: python solution.py <input_file> <output_file>", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    # === 读取输入 ===
    try:
        with open(input_path, 'r') as f:
            content = f.read().split()
            if not content:
                raise ValueError("Input file is empty")
            n = int(content[0])
    except Exception as e:
        print(f"Error reading input: {e}", file=sys.stderr)
        sys.exit(1)

    # === 核心逻辑：生成最优树结构 ===
    # 特殊情况处理：如果 N=1，直接输出 "1" 或根据评测机要求处理
    # 但根据题目约束内部节点 k>=2，通常 N >= 2。
    if n == 1:
        result = "1"
    else:
        result = solve_pairwise_summation(n)

    # === 写入输出 (UTF-8 无 BOM) ===
    try:
        with open(output_path, 'w', encoding='utf-8', newline='') as f:
            f.write(result + '\n')
        print(f"Solution (N={n}) written to {output_path}", file=sys.stderr)
    except Exception as e:
        print(f"Error writing output: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()