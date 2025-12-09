# 基于线段树和模拟退火的精度优化算法详解

## 一、算法概述

### 1.1 核心思想

本算法使用**线段树（Segment Tree）**结构组织浮点数求和计算，并通过**模拟退火（Simulated Annealing）**算法优化每个节点的精度选择，以在保证数值精度的前提下最小化计算成本，最大化最终得分。

### 1.2 算法特点

- **数据结构**：完全二叉树（线段树），叶子节点存储原始数据，内部节点存储部分和
- **精度选择**：每个内部节点可以独立选择 FP16（半精度）、FP32（单精度）或 FP64（双精度）
- **优化方法**：模拟退火算法，全局搜索最优精度分配方案
- **目标函数**：最大化 `Score = D / A`，其中 `D = 10.0 / sqrt(C + 0.5)`，`A` 是精度得分

### 1.3 算法优势

1. **细粒度精度控制**：每个节点独立选择精度，可以实现混合精度策略
2. **全局优化**：模拟退火算法能够跳出局部最优，找到更好的解
3. **灵活性高**：适应不同数据特征，自动选择最优精度组合

---

## 二、数据结构设计

### 2.1 节点结构（Node）

```cpp
struct node {
    double realSum = 0.0;      // 精确和（使用FP64计算）
    double proposedSum = 0.0;  // 使用指定精度计算的和
    int type = 0;              // 精度类型：0=FP16, 1=FP32, 2=FP64
    int cnt16 = 0;             // FP16操作计数
    int cnt32 = 0;             // FP32操作计数
    int cnt64 = 0;             // FP64操作计数
    bool bad = true;           // 节点是否有效
    int idx = -1;              // 节点索引
};
```

**关键字段说明**：
- `realSum`：使用 FP64 计算的精确和，用于计算相对误差
- `proposedSum`：使用节点选择的精度（FP16/FP32/FP64）计算的和
- `type`：节点选择的精度类型，这是优化的决策变量
- `cnt16/cnt32/cnt64`：统计各精度操作次数，用于计算总权重 W

### 2.2 线段树结构

线段树使用**完全二叉树**结构，采用数组存储：

```
索引布局：
- 根节点：索引 1
- 内部节点：索引 1 到 nn-1（nn 是大于等于 n 的最小 2 的幂）
- 叶子节点：索引 nn 到 nn+n-1

示例（n=10, nn=16）：
        1 (根节点)
      /   \
     2     3
    / \   / \
   4   5 6   7
  ... ... ... ...
  16 17 18 19 ... 25 (叶子节点，存储原始数据)
```

**初始化**：
```cpp
int nn = powerTwo(n);  // 计算大于等于n的最小2的幂
vector<node> st(nn << 1);  // 线段树数组，大小为 2*nn

// 初始化叶子节点
for (int i = 0; i < n; i++) {
    st[i + nn] = node(nums[i], i + 1);  // 存储原始数据和索引
    st[i + nn].bad = false;
}

// 初始化内部节点为FP64（默认高精度）
for (int i = 1; i < nn; i++) {
    st[i].type = 2;  // FP64
}
```

---

## 三、核心函数详解

### 3.1 节点合并函数（combine）

```cpp
inline node combine(const node &a, const node &b, const int &type)
```

**功能**：合并两个子节点，根据指定的精度类型计算和。

**算法流程**：

1. **处理无效节点**：
   - 如果两个子节点都无效，返回无效节点
   - 如果只有一个有效，返回有效节点

2. **合并精确和**：
   ```cpp
   result.realSum = a.realSum + b.realSum;  // FP64精确和
   ```

3. **合并操作计数**：
   ```cpp
   result.cnt16 = a.cnt16 + b.cnt16;
   result.cnt32 = a.cnt32 + b.cnt32;
   result.cnt64 = a.cnt64 + b.cnt64;
   ```

4. **根据精度类型计算 proposedSum**：
   - **type = 0 (FP16)**：
     ```cpp
     Float16 f1(num1), f2(num2);
     result.proposedSum = (f1 + f2).convert2Double();
     result.cnt16++;
     ```
   - **type = 1 (FP32)**：
     ```cpp
     result.proposedSum = static_cast<float>(num1) + static_cast<float>(num2);
     result.cnt32++;
     ```
   - **type = 2 (FP64)**：
     ```cpp
     result.proposedSum = num1 + num2;  // 直接相加
     result.cnt64++;
     ```

**关键点**：
- `realSum` 始终使用 FP64 计算，用于评估精度
- `proposedSum` 使用节点选择的精度计算，用于实际执行
- 操作计数用于计算总权重 W

### 3.2 完全更新函数（completeUpdate）

```cpp
inline void completeUpdate(vector<node> &solution)
```

**功能**：从叶子节点向上更新所有内部节点。

**算法流程**：
```cpp
int n = solution.size() >> 1;  // 线段树大小的一半

// 从下往上更新（从 n-1 到 1）
for (int i = n - 1; i > 0; i--) {
    int left = i << 1;      // 左子节点索引
    int right = (i << 1) | 1;  // 右子节点索引
    solution[i] = combine(solution[left], solution[right], solution[i].type);
}
```

**时间复杂度**：O(n)

**使用场景**：
- 初始化线段树后
- 修改多个节点后需要全局更新

### 3.3 单点更新函数（singleUpdate）

```cpp
inline void singleUpdate(vector<node> &solution, int idx, const int &type)
```

**功能**：更新指定节点及其所有祖先节点。

**算法流程**：
```cpp
// 1. 更新当前节点
int left = idx << 1;
int right = (idx << 1) | 1;
solution[idx] = combine(solution[left], solution[right], type);

// 2. 向上更新祖先节点
idx = idx >> 1;  // 父节点索引
while (idx > 0) {
    left = idx << 1;
    right = (idx << 1) | 1;
    solution[idx] = combine(solution[left], solution[right], solution[idx].type);
    idx = idx >> 1;
}
```

**时间复杂度**：O(log n)

**使用场景**：
- 模拟退火过程中修改单个节点的精度类型
- 需要快速局部更新时

---

## 四、适应度函数（Fitness Function）

### 4.1 精度得分计算（getA）

```cpp
inline double getA(const vector<node> &solution)
```

**功能**：计算精度得分 A，严格按照赛题公式。

**公式**：
```
A = (max(|Sc-Se|/max(|Se|, 10^-200), 10^-20))^0.05
```

**实现**：
```cpp
double Se = solution[1].realSum;      // 精确和（FP64）
double Sc = solution[1].proposedSum;   // 计算和（使用选择的精度）

double absDiff = abs(Sc - Se);
double denom = max(abs(Se), 1E-200);  // 分母：max(|Se|, 10^-200)
double ratio = absDiff / denom;       // 归一化误差

double maxVal = max(ratio, 1E-20);    // max(..., 10^-20)
double A = pow(maxVal, 0.05);          // A = (maxVal)^0.05

return A;  // 注意：A 的最小值是 0.1（当完全精确时）
```

**关键点**：
- `Se` 是根节点的 `realSum`（FP64精确和）
- `Sc` 是根节点的 `proposedSum`（使用选择的精度计算的和）
- A 值越小，精度越高；A = 0.1 表示完美精度

### 4.2 权重计算（getW）

```cpp
inline double getW(const vector<node> &solution)
```

**功能**：计算总权重 W，用于计算单位成本 C。

**实现**：
```cpp
node root = solution[1];

int cnt16 = root.cnt16;      // FP16操作数（权重1）
int cnt32 = root.cnt32 * 2;  // FP32操作数（权重2）
int cnt64 = root.cnt64 * 4;  // FP64操作数（权重4）

double W = cnt16 + cnt32 + cnt64;
return W;
```

**权重说明**：
- FP16：权重 1.0（成本最低）
- FP32：权重 2.0
- FP64：权重 4.0（成本最高）

### 4.3 适应度计算（fitness）

```cpp
inline double fitness(const vector<node> &solution)
```

**功能**：计算适应度（得分），目标函数。

**公式**：
```
C = W / (N - 1)           // 单位成本
D = 10.0 / sqrt(C + 0.5)  // 数据得分
Score = D / A             // 最终得分
```

**实现**：
```cpp
double A = getA(solution);   // 精度得分
double W = getW(solution);   // 总权重

int n = solution.size() >> 1;
double C = W / (n - 1);      // 单位成本
double D = 10.0 / sqrt(C + 0.5);  // 数据得分

double score = D / A;        // 最终得分
return score;
```

**优化目标**：
- **最大化 Score**：在保证精度（A 较小）的前提下，最小化成本（C 较小）
- **权衡**：低精度（FP16）成本低但可能精度差，高精度（FP64）精度好但成本高

---

## 五、模拟退火优化算法

### 5.1 轮盘赌选择（roulette）

```cpp
inline int roulette(int id)
```

**功能**：根据节点深度（在树中的位置）选择精度类型的概率分布。

**概率计算**：
```cpp
double h = log2(id);  // 节点深度

double pH = 1.0 / (h + 1);  // FP16概率（深层节点概率高）
double pD = h / (h + 1);    // FP64概率（浅层节点概率高）
double pS = (pH + pD) / 2;  // FP32概率（中间值）

// 归一化
double s = pH + pD + pS;
vector<double> p = {pD / s, pS / s, pH / s};  // [FP64, FP32, FP16]

// 累积概率
for (int i = 1; i < 3; i++) {
    p[i] += p[i - 1];
}

// 随机选择
double r = random(0.0, 1.0);
if (r <= p[0]) return 2;      // FP64
else if (r <= p[1]) return 1; // FP32
else return 0;                // FP16
```

**设计思想**：
- **浅层节点**（接近根）：更倾向于 FP64（高精度），因为误差会传播到最终结果
- **深层节点**（接近叶子）：更倾向于 FP16（低成本），因为误差影响较小
- **中层节点**：使用 FP32 作为折中

### 5.2 生成新解（genSol）

```cpp
vector<pair<int, int>> genSol(vector<node> &solution)
```

**功能**：生成新解，随机修改一些节点的精度类型。

**算法流程**：

1. **随机选择起始节点**：
   ```cpp
   int idx = RAND(1, n - 1);  // 随机选择内部节点
   while (solution[idx].bad && solution[idx].idx != -1) {
       idx = RAND(1, n - 1);  // 跳过无效节点
   }
   ```

2. **从选中节点向下遍历**：
   ```cpp
   while (idx < n && solution[idx].idx != -1) {
       // 根据深度决定是否改变
       double dontChange = 1.0 / sqrt(log2(idx + 1));
       
       if (random() <= dontChange) {
           // 保存旧类型
           changes.push_back({idx, solution[idx].type});
           // 使用轮盘赌选择新类型
           int newType = roulette(idx);
           singleUpdate(solution, idx, newType);
       }
       
       // 随机选择左子树或右子树
       int side = (random() <= 0.5) ? 0 : 1;
       idx = (idx << 1) | side;
   }
   ```

3. **返回更改记录**：
   ```cpp
   return changes;  // 用于回退
   ```

**设计思想**：
- **树形遍历**：从根节点向下随机选择路径，修改路径上的节点
- **深度相关**：浅层节点改变概率低（影响大），深层节点改变概率高（影响小）
- **记录更改**：保存所有更改，便于回退

### 5.3 模拟退火主函数（annealing）

```cpp
vector<node> annealing(vector<node> &solution)
```

**功能**：使用模拟退火算法优化精度选择。

**算法流程**：

```cpp
// 1. 初始化
double temperature = 10000.0;  // 初始温度
double alpha = 0.5;            // 温度衰减系数
int iterations = 100;           // 迭代次数

vector<node> bestSolution = solution;
double bestFitness = fitness(solution);
double currentFitness = bestFitness;

// 2. 迭代优化
for (int i = 0; i < iterations; i++) {
    // 生成新解
    auto changes = genSol(solution);
    reverse(changes.begin(), changes.end());  // 反转以便回退
    double newFitness = fitness(solution);
    
    double delta = newFitness - currentFitness;
    
    // 更新最优解
    if (newFitness > bestFitness) {
        bestFitness = newFitness;
        bestSolution = solution;  // 深拷贝
    }
    
    // 接受或拒绝新解
    if (delta > 0 || exp(delta / temperature) > random()) {
        // 接受新解
        currentFitness = newFitness;
    } else {
        // 拒绝新解，回退更改
        for (auto [idx, oldType] : changes) {
            singleUpdate(solution, idx, oldType);
        }
    }
    
    // 降低温度
    temperature *= alpha;
}

return bestSolution;
```

**关键参数**：
- **初始温度**：10000.0，允许接受较差的解
- **温度衰减**：alpha = 0.5，每轮温度减半
- **迭代次数**：100，平衡优化效果和计算时间

**接受准则**：
- 如果新解更好（delta > 0），直接接受
- 如果新解更差，以概率 `exp(delta / temperature)` 接受（温度越高，接受概率越大）

---

## 六、算法表达式生成

### 6.1 递归生成（getAlgorithm）

```cpp
string getAlgorithm(const vector<node> &solution, const int &n, int idx, const int &nn)
```

**功能**：递归生成算法表达式字符串。

**算法流程**：
```cpp
// 叶子节点：返回索引
if (idx >= nn) {
    return to_string(idx - nn + 1);
}

// 内部节点：递归处理左右子树
if (!solution[idx].bad) {
    string left = getAlgorithm(solution, n, idx << 1, nn);
    string right = getAlgorithm(solution, n, (idx << 1) | 1, nn);
    string type = helperType(solution[idx].type);  // "h", "s", 或 "d"
    return "{" + type + ":" + left + "," + right + "}";
}

return "";
```

**输出格式**：
- 单个元素：`"1"` 或 `"10"`
- 内部节点：`"{h:1,2}"` 或 `"{d:{h:1,2},{s:3,4}}"`

**示例**：
```
输入：n=10
输出：{s:{h:{h:{s:1,2},{h:3,4}},{h:{s:5,6},{h:7,8}}},{s:9,10}}
```

---

## 七、完整算法流程

### 7.1 主函数流程

```cpp
int main() {
    // 1. 读取输入
    int n;
    cin >> n;
    vector<double> nums(n);
    for (auto &x: nums) cin >> x;
    
    // 2. 构建线段树
    int nn = powerTwo(n);  // 计算2的幂
    vector<node> st(nn << 1);
    
    // 初始化叶子节点
    for (int i = 0; i < n; i++) {
        st[i + nn] = node(nums[i], i + 1);
        st[i + nn].bad = false;
    }
    
    // 初始化内部节点为FP64
    for (int i = 1; i < nn; i++) {
        st[i].type = 2;  // FP64
    }
    
    // 3. 完全更新线段树
    completeUpdate(st);
    
    // 4. 模拟退火优化
    auto sol = annealing(st);
    
    // 5. 生成并输出算法表达式
    cout << getAlgorithm(sol, n, 1, nn) << "\n";
    
    return 0;
}
```

### 7.2 时间复杂度

- **线段树构建**：O(n)
- **完全更新**：O(n)
- **模拟退火**：O(iterations × log n)，其中 iterations = 100
- **总复杂度**：O(n + iterations × log n) ≈ O(n)

### 7.3 空间复杂度

- **线段树数组**：O(2 × nn) = O(n)
- **总空间**：O(n)

---

## 八、算法优势与局限

### 8.1 优势

1. **细粒度优化**：每个节点独立选择精度，可以实现最优的混合精度策略
2. **全局搜索**：模拟退火算法能够跳出局部最优，找到更好的解
3. **适应性强**：根据数据特征自动调整精度分配
4. **精度可控**：通过 `realSum` 和 `proposedSum` 精确评估精度损失

### 8.2 局限

1. **计算开销**：模拟退火需要多次迭代，计算时间较长
2. **随机性**：结果可能因随机种子不同而略有差异
3. **参数敏感**：温度、衰减系数等参数需要调优
4. **内存占用**：线段树需要 O(n) 额外空间

### 8.3 适用场景

- **数据规模**：中小规模（n < 10000）
- **精度要求**：需要精确控制精度和成本的场景
- **计算资源**：允许一定计算开销进行优化

---

## 九、总结

本算法通过线段树结构组织计算，使用模拟退火算法优化每个节点的精度选择，实现了细粒度的混合精度策略。算法在保证数值精度的前提下，最小化计算成本，最大化最终得分。

**核心创新点**：
1. 使用线段树实现细粒度精度控制
2. 结合节点深度的轮盘赌选择策略
3. 模拟退火全局优化精度分配

**实际应用**：
- 适用于需要精确控制精度和成本的数值计算场景
- 可以作为其他算法的优化组件
- 可以扩展到更复杂的数值计算问题

