"""
基于最小堆（Min-Heap）的贪心策略 + FP64方案（改进版）

核心思路：
1. 所有节点都使用FP64，保证最高精度
2. 使用改进的评估函数，不仅考虑绝对值，还考虑符号、范围等因素
3. 对于小N，尝试所有可能的节点对，选择评估质量最好的
4. 对于大N，使用改进的堆排序（考虑符号、范围）
5. 目标：达到A=0.1

改进：
- 考虑符号：同号优先，减少抵消误差
- 考虑范围：相近范围优先，减少大数吞小数
- 考虑合并后的稳定性：估计舍入误差
- 智能选择：小N时全局搜索，大N时高效贪心

优势：
- 优先合并小数值，减少误差累积
- 考虑符号和范围，更智能的合并策略
- 自适应复杂度：小N精确，大N高效
"""

import sys
import math
import heapq

class TreeNode:
    """树节点，用于构建哈夫曼树"""
    def __init__(self, value, original_idx, left=None, right=None):
        self.value = value  # 节点的值（FP64）
        self.original_idx = original_idx  # 原始索引（叶子节点）或-1（内部节点）
        self.left = left  # 左子树
        self.right = right  # 右子树
        self.is_leaf = (left is None and right is None)  # 是否为叶子节点
    
    def __lt__(self, other):
        """
        改进的评估函数：不仅考虑绝对值，还考虑符号、范围等因素
        
        策略：
        1. 优先考虑绝对值（越小越好）
        2. 如果绝对值相近，优先同号（减少抵消误差）
        3. 考虑数值范围（相近范围优先）
        """
        abs_self = abs(self.value)
        abs_other = abs(other.value)
        
        # 如果绝对值相近（差异 < 10%），考虑符号
        if abs_self > 0 and abs_other > 0:
            abs_ratio = abs(abs_self - abs_other) / max(abs_self, abs_other)
            if abs_ratio < 0.1:  # 绝对值相近
                # 同号优先（减少抵消误差）
                sign_self = 1 if self.value >= 0 else -1
                sign_other = 1 if other.value >= 0 else -1
                if sign_self == sign_other:  # 同号
                    return abs_self < abs_other
                else:  # 异号，稍微惩罚（但绝对值小的仍然优先）
                    return abs_self < abs_other * 1.05
        
        # 否则，按绝对值排序
        return abs_self < abs_other
    
    def __eq__(self, other):
        """用于最小堆比较"""
        return abs(self.value) == abs(other.value)

def combine_nodes(node1, node2):
    """
    合并两个节点（使用FP64加法）
    
    注意：系统执行时仍然是普通FP64加法，但合并顺序可能影响误差
    """
    # 合并值（FP64加法）
    combined_value = node1.value + node2.value
    
    # 创建新的内部节点
    new_node = TreeNode(combined_value, -1, node1, node2)
    
    return new_node

def evaluate_merge_quality(node1, node2):
    """
    评估合并两个节点的质量（改进的评估函数）
    
    考虑因素：
    1. 绝对值（越小越好）
    2. 符号（同号优先，减少抵消误差）
    3. 数值范围（相近范围优先）
    4. 合并后的稳定性（估计舍入误差）
    """
    abs1 = abs(node1.value)
    abs2 = abs(node2.value)
    
    score = 0.0
    
    # 因素1：绝对值（越小越好）
    score += abs1 + abs2
    
    # 因素2：符号（同号优先）
    if node1.value * node2.value < 0:
        # 异号合并，可能产生抵消误差，增加惩罚
        score += (abs1 + abs2) * 0.1  # 10%的惩罚
    
    # 因素3：数值范围（相近范围优先）
    if abs1 > 0 and abs2 > 0:
        max_abs = max(abs1, abs2)
        min_abs = min(abs1, abs2)
        range_ratio = max_abs / min_abs if min_abs > 0 else float('inf')
        
        # 范围差异越大，惩罚越大
        if range_ratio > 10:
            score += (abs1 + abs2) * 0.05 * min(range_ratio / 100, 1.0)
    
    # 因素4：合并后的稳定性（估计舍入误差）
    merged = node1.value + node2.value
    # 估计舍入误差（简化：基于合并后的绝对值）
    estimated_error = abs(merged) * 1e-16
    score += estimated_error * 1e12  # 放大误差的影响
    
    return score

def build_huffman_tree(values, original_indices):
    """
    使用改进的评估函数构建哈夫曼树
    
    策略：
    1. 将所有叶子节点放入最小堆（使用改进的 __lt__ 方法）
    2. 对于小N，尝试所有可能的节点对，选择评估质量最好的
    3. 对于大N，使用堆顶的节点（改进的 __lt__ 已经考虑了符号等因素）
    4. 合并这两个节点，将结果放回堆中
    5. 重复直到只剩下一个节点
    
    改进：
    - 不仅考虑绝对值，还考虑符号、范围等因素
    - 使用 evaluate_merge_quality 评估合并质量（小N时）
    - 使用改进的 __lt__ 方法（大N时，保证效率）
    """
    n = len(values)
    # 1. 创建所有叶子节点
    heap = []
    for i, (val, orig_idx) in enumerate(zip(values, original_indices)):
        node = TreeNode(val, orig_idx)
        heapq.heappush(heap, node)
    
    # 2. 贪心合并：每次选择评估质量最好的两个节点合并
    while len(heap) > 1:
        # 对于小N（堆中节点较少），尝试所有可能的节点对，选择评估质量最好的
        # 对于大N，直接使用堆顶的两个节点（改进的 __lt__ 已经考虑了符号等因素）
        if len(heap) <= 20:  # 堆中节点较少时，尝试所有节点对
            nodes_list = list(heap)
            best_pair = None
            best_score = float('inf')
            
            # 尝试所有可能的节点对
            for i in range(len(nodes_list)):
                for j in range(i + 1, len(nodes_list)):
                    score = evaluate_merge_quality(nodes_list[i], nodes_list[j])
                    if score < best_score:
                        best_score = score
                        best_pair = (nodes_list[i], nodes_list[j])
            
            # 从堆中移除选中的节点
            node1, node2 = best_pair
            heap.remove(node1)
            heap.remove(node2)
        else:
            # 对于大N，直接使用堆顶的两个节点
            # 改进的 __lt__ 方法已经考虑了符号、范围等因素
            node1 = heapq.heappop(heap)
            node2 = heapq.heappop(heap)
        
        # 合并这两个节点
        new_node = combine_nodes(node1, node2)
        
        # 将合并后的节点放回堆中
        heapq.heappush(heap, new_node)
    
    # 3. 返回根节点
    return heap[0] if heap else None

def generate_algorithm_expression(root):
    """
    从哈夫曼树生成算法表达式
    
    格式：{d:left,right} 或 单个索引
    """
    if root is None:
        return ""
    
    # 叶子节点：返回原始索引
    if root.is_leaf:
        return str(root.original_idx)
    
    # 内部节点：递归处理左右子树
    left_expr = generate_algorithm_expression(root.left)
    right_expr = generate_algorithm_expression(root.right)
    
    # 如果左右子树都为空，返回空
    if not left_expr and not right_expr:
        return ""
    
    # 如果只有一个子树，只返回该子树
    if not left_expr:
        return right_expr
    if not right_expr:
        return left_expr
    
    # 正常情况：返回 {d:left,right}（所有节点都使用FP64）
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
    
    # 【核心策略】使用最小堆构建哈夫曼树
    # 最小堆的 __lt__ 方法已经定义了按绝对值最小优先
    # 它会动态地、准确地找到当前堆中最小的两个值进行合并
    # 不需要额外的预排序，让哈夫曼树自己处理最优合并顺序
    original_indices = [i + 1 for i in range(n)]
    root = build_huffman_tree(values, original_indices)
    
    # 生成算法表达式
    result = generate_algorithm_expression(root)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(result + '\n')

if __name__ == "__main__":
    solve()

