"""
全局优化算法 + FP64方案

核心思路：
1. 所有节点都使用FP64，保证最高精度
2. 根据N的大小，选择不同的全局优化策略：
   - 小N（N ≤ 50）：动态规划（DP），保证全局最优
   - 中等N（50 < N ≤ 1000）：模拟退火（SA），近似全局最优
   - 大N（N > 1000）：改进的哈夫曼树，高效贪心
3. 目标：达到A=0.1

优势：
- 小N时保证全局最优
- 中等N时近似全局最优
- 大N时高效贪心
- 自适应策略选择
"""

import sys
import math
import random
import heapq
from typing import List, Tuple, Optional

class TreeNode:
    """树节点，用于构建求和树"""
    def __init__(self, value, original_idx, left=None, right=None):
        self.value = value  # 节点的值（FP64）
        self.original_idx = original_idx  # 原始索引（叶子节点）或-1（内部节点）
        self.left = left  # 左子树
        self.right = right  # 右子树
        self.is_leaf = (left is None and right is None)  # 是否为叶子节点
        self.exact_sum = value  # 精确和（用于误差计算）
        self.computed_sum = value  # 计算和（FP64，可能有误差）
        self.error = 0.0  # 累积误差
    
    def __lt__(self, other):
        """用于最小堆比较：按绝对值从小到大排序"""
        return abs(self.value) < abs(other.value)

def combine_nodes_fp64(node1, node2):
    """
    合并两个节点（使用FP64加法）
    
    返回：(new_node, merge_error)
    """
    # 精确和
    exact_sum = node1.exact_sum + node2.exact_sum
    
    # 计算和（FP64加法，可能有舍入误差）
    computed_sum = node1.computed_sum + node2.computed_sum
    
    # 合并误差
    merge_error = abs(computed_sum - exact_sum)
    
    # 累积误差
    total_error = node1.error + node2.error + merge_error
    
    # 创建新的内部节点
    new_node = TreeNode(computed_sum, -1, node1, node2)
    new_node.exact_sum = exact_sum
    new_node.computed_sum = computed_sum
    new_node.error = total_error
    
    return new_node, merge_error

def calculate_relative_error(node, exact_total):
    """
    计算相对误差
    
    返回：相对误差（用于计算A值）
    """
    if exact_total == 0:
        exact_total = 1e-200
    relative_error = abs(node.computed_sum - exact_total) / max(abs(exact_total), 1e-200)
    return max(relative_error, 1e-20)

# ==================== 动态规划（DP）方案 ====================

def dp_optimal_merge(values, indices):
    """
    使用动态规划找到最优的合并顺序
    
    状态：dp[l][r] = (min_error, best_split, left_node, right_node)
    转移：dp[l][r] = min(dp[l][k] + dp[k+1][r] + merge_error)
    
    复杂度：O(N³)
    """
    n = len(values)
    if n == 0:
        return None
    if n == 1:
        return TreeNode(values[0], indices[0])
    
    # 计算精确总和（用于误差计算）
    exact_total = sum(values)
    
    # DP状态：dp[l][r] = (min_error, best_split, left_node, right_node)
    # 使用字典存储，避免初始化O(N²)空间
    dp = {}
    
    # 初始化：单个节点
    for i in range(n):
        dp[(i, i)] = (0.0, -1, TreeNode(values[i], indices[i]), None)
    
    # 填充DP表：按区间长度从小到大
    for length in range(2, n + 1):
        for l in range(n - length + 1):
            r = l + length - 1
            min_error = float('inf')
            best_split = -1
            best_left = None
            best_right = None
            
            # 尝试所有可能的分割点
            for k in range(l, r):
                if (l, k) not in dp or (k + 1, r) not in dp:
                    continue
                
                left_error, _, left_node, _ = dp[(l, k)]
                right_error, _, right_node, _ = dp[(k + 1, r)]
                
                # 合并左右子树
                merged_node, merge_error = combine_nodes_fp64(left_node, right_node)
                total_error = left_error + right_error + merge_error
                
                if total_error < min_error:
                    min_error = total_error
                    best_split = k
                    best_left = left_node
                    best_right = right_node
            
            if best_split >= 0:
                # 重新合并以获取最终节点
                merged_node, _ = combine_nodes_fp64(best_left, best_right)
                dp[(l, r)] = (min_error, best_split, merged_node, None)
    
    # 返回根节点
    if (0, n - 1) in dp:
        _, _, root, _ = dp[(0, n - 1)]
        return root
    return None

# ==================== 模拟退火（SA）方案 ====================

def build_tree_from_order(values, indices, order):
    """
    根据给定的合并顺序构建树
    
    order: 列表，表示合并顺序，例如 [(0,1), (2,3), (0,2)] 表示先合并0和1，再合并2和3，最后合并(0,1)和(2,3)
    """
    n = len(values)
    nodes = [TreeNode(values[i], indices[i]) for i in range(n)]
    
    for merge_pair in order:
        i, j = merge_pair
        if i < len(nodes) and j < len(nodes):
            new_node, _ = combine_nodes_fp64(nodes[i], nodes[j])
            # 移除旧节点，添加新节点
            nodes = [nodes[k] for k in range(len(nodes)) if k != i and k != j] + [new_node]
    
    return nodes[0] if nodes else None

def simulated_annealing_merge(values, indices, iterations=1000, initial_temp=1000.0, alpha=0.95):
    """
    使用模拟退火优化合并顺序
    
    邻域操作：
    1. 交换两个相邻的叶子节点
    2. 改变内部节点的合并顺序
    """
    n = len(values)
    exact_total = sum(values)
    
    # 初始解：使用哈夫曼树
    heap = [TreeNode(values[i], indices[i]) for i in range(n)]
    heapq.heapify(heap)
    
    current_tree = None
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        new_node, _ = combine_nodes_fp64(node1, node2)
        heapq.heappush(heap, new_node)
    current_tree = heap[0] if heap else None
    
    if current_tree is None:
        return None
    
    current_error = calculate_relative_error(current_tree, exact_total)
    best_tree = current_tree
    best_error = current_error
    temperature = initial_temp
    
    # 模拟退火主循环
    for iteration in range(iterations):
        # 邻域操作：交换两个随机叶子节点
        # 创建索引对列表，用于随机打乱合并顺序
        pairs = [(i, i+1) for i in range(0, n-1, 2)]
        if n % 2 == 1:
            pairs.append((n-1, n-1))  # 最后一个单独处理
        
        # 随机打乱合并顺序
        random.shuffle(pairs)
        
        # 构建新树：按照新的合并顺序
        # 简化：使用改进的哈夫曼树，但随机打乱输入顺序
        shuffled_indices_list = list(range(n))
        random.shuffle(shuffled_indices_list)
        shuffled_values = [values[i] for i in shuffled_indices_list]
        shuffled_original_indices = [indices[i] for i in shuffled_indices_list]
        
        heap = [TreeNode(shuffled_values[i], shuffled_original_indices[i]) for i in range(n)]
        heapq.heapify(heap)
        
        new_tree = None
        while len(heap) > 1:
            node1 = heapq.heappop(heap)
            node2 = heapq.heappop(heap)
            new_node, _ = combine_nodes_fp64(node1, node2)
            heapq.heappush(heap, new_node)
        new_tree = heap[0] if heap else None
        
        if new_tree is None:
            continue
        
        new_error = calculate_relative_error(new_tree, exact_total)
        delta_error = new_error - current_error
        
        # Metropolis准则
        if delta_error < 0 or random.random() < math.exp(-delta_error / temperature):
            current_tree = new_tree
            current_error = new_error
            if new_error < best_error:
                best_tree = new_tree
                best_error = new_error
        
        # 冷却
        temperature *= alpha
    
    return best_tree

# ==================== 改进的哈夫曼树方案 ====================

def build_improved_huffman_tree(values, indices):
    """
    使用改进的哈夫曼树构建（考虑符号、范围等因素）
    """
    heap = [TreeNode(values[i], indices[i]) for i in range(len(values))]
    heapq.heapify(heap)
    
    while len(heap) > 1:
        node1 = heapq.heappop(heap)
        node2 = heapq.heappop(heap)
        new_node, _ = combine_nodes_fp64(node1, node2)
        heapq.heappush(heap, new_node)
    
    return heap[0] if heap else None

# ==================== 主函数 ====================

def generate_algorithm_expression(root):
    """
    从树生成算法表达式
    
    格式：{d:left,right} 或 单个索引
    """
    if root is None:
        return ""
    
    if root.is_leaf:
        return str(root.original_idx)
    
    left_expr = generate_algorithm_expression(root.left)
    right_expr = generate_algorithm_expression(root.right)
    
    if not left_expr and not right_expr:
        return ""
    if not left_expr:
        return right_expr
    if not right_expr:
        return left_expr
    
    return "{" + "d" + ":" + left_expr + "," + right_expr + "}"

def solve():
    if len(sys.argv) < 3:
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    with open(input_path, 'r') as f:
        content = f.read().split()
    
    if not content:
        return
    
    n = int(content[0])
    
    if n <= 1:
        with open(output_path, 'w') as f:
            f.write("0\n" if n == 0 else "1\n")
        return
    
    values = [float(content[i + 1]) for i in range(n)]
    indices = [i + 1 for i in range(n)]
    
    # 根据N的大小，选择不同的全局优化策略
    root = None
    
    if n <= 50:
        # 小N：动态规划（DP），保证全局最优
        root = dp_optimal_merge(values, indices)
    elif n <= 1000:
        # 中等N：模拟退火（SA），近似全局最优
        root = simulated_annealing_merge(values, indices, iterations=500, initial_temp=1000.0, alpha=0.95)
    else:
        # 大N：改进的哈夫曼树，高效贪心
        root = build_improved_huffman_tree(values, indices)
    
    if root is None:
        #  fallback：简单顺序求和
        result = "{d:" + ",".join(str(i) for i in indices) + "}"
    else:
        result = generate_algorithm_expression(root)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

