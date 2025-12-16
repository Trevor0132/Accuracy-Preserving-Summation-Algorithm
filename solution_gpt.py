#!/usr/bin/env python3
import sys
from decimal import Decimal, getcontext
import math
import random
import time
import numpy as np

# ================= 配置 =================
BLOCK_SIZE = 16
FP16_RANGE_THRESHOLD = 256.0
SA_ITER = 3000
SA_T0 = 0.4
SA_COOL = 0.999
RANDOM_SEED = 42

# ================= 数值工具 =================
def compensated_sum(values, dtype):
    # 使用 errstate 抑制溢出告警，超出范围由后续 isfinite 检查处理
    with np.errstate(over='ignore', invalid='ignore'):
        s = dtype(0.0)
        c = dtype(0.0)
        for x in values:
            y = dtype(x) - c
            t = dtype(s + y)
            c = dtype((t - s) - y)
            s = t
    return s

def pairwise_reduce_float64(values):
    arr = [np.float64(v) for v in values]
    while len(arr) > 1:
        nxt = []
        for i in range(0, len(arr)-1, 2):
            nxt.append(arr[i] + arr[i+1])
        if len(arr) % 2 == 1:
            nxt.append(arr[-1])
        arr = nxt
    return float(arr[0])

# ================= 代价模型 =================
def compute_W(block_sizes, block_precisions):
    cost = {'h':1,'s':2,'d':4}
    W = 0
    for s,p in zip(block_sizes, block_precisions):
        W += cost[p]*(s-1)
    W += cost['d']*(len(block_sizes)-1)
    return W

def compute_P(order):
    m = 0
    for i in range(0,len(order),BLOCK_SIZE):
        blk = order[i:i+BLOCK_SIZE]
        i0 = blk[0]
        for j in blk[1:]:
            if abs(j-i0) > 15:
                m += 1
    return m*(m+1)/(40000), m

# ================= 评估 =================
def evaluate(str_vals, blocks, indices, orders, precs):
    block_sums=[]
    final_order=[]
    sizes=[]
    for vals,idxs,ordr,p in zip(blocks,indices,orders,precs):
        sizes.append(len(vals))
        vs=[vals[i] for i in ordr]
        final_order.extend([idxs[i] for i in ordr])
        if p=='h':
            dtype=np.float16
        elif p=='s':
            dtype=np.float32
        else:
            dtype=np.float64
        try:
            s=compensated_sum(vs,dtype)
            if not np.isfinite(s):
                raise ValueError
        except:
            s=np.sum(vs,dtype=np.float64)
        block_sums.append(float(s))

    Sc = pairwise_reduce_float64(block_sums)
    getcontext().prec=80
    Se=sum(Decimal(x) for x in str_vals)

    diff=abs(Decimal(str(Sc))-Se)
    denom=max(abs(Se),Decimal('1e-200'))
    frac=max(diff/denom,Decimal('1e-20'))
    A=float(frac)**0.05

    W=compute_W(sizes,precs)
    P,m=compute_P(final_order)
    if len(str_vals) <= 1:
        # 防止除零，小规模直接用总成本
        C = W + P
    else:
        C=(W+P)/(len(str_vals)-1)
    D=10/math.sqrt(C+0.5)

    return D/A, A, D, W, P, m, final_order

# ================= 模拟退火 =================
def simulated_annealing(str_vals, blocks, indices, orders, precs):
    best_orders=[o[:] for o in orders]
    best_precs=precs[:]
    best_score,*_=evaluate(str_vals,blocks,indices,best_orders,best_precs)

    cur_orders=[o[:] for o in orders]
    cur_precs=precs[:]
    cur_score=best_score

    T=SA_T0
    for _ in range(SA_ITER):
        # 备份
        o_bak=[o[:] for o in cur_orders]
        p_bak=cur_precs[:]

        # 根据可行操作动态选择，避免空范围
        moves=[]
        # 块内交换
        if any(len(o)>=2 for o in cur_orders):
            moves.append("swap_in_block")
        # 精度切换
        if len(cur_precs)>=1:
            moves.append("toggle_prec")
        # 跨块交换
        if len(cur_orders)>=2 and any(cur_orders[b] and cur_orders[b+1] for b in range(len(cur_orders)-1)):
            moves.append("swap_cross_block")

        if not moves:
            break

        mv=random.choice(moves)
        if mv=="swap_in_block":
            valid=[i for i,o in enumerate(cur_orders) if len(o)>=2]
            b=random.choice(valid)
            i,j=random.sample(range(len(cur_orders[b])),2)
            cur_orders[b][i],cur_orders[b][j]=cur_orders[b][j],cur_orders[b][i]
        elif mv=="toggle_prec":
            b=random.randrange(len(cur_precs))
            cur_precs[b]='h' if cur_precs[b]=='s' else 's'
        else:  # swap_cross_block
            valid=[]
            for b in range(len(cur_orders)-1):
                if cur_orders[b] and cur_orders[b+1]:
                    valid.append(b)
            b=random.choice(valid)
            i=random.randrange(len(cur_orders[b]))
            j=random.randrange(len(cur_orders[b+1]))
            cur_orders[b][i],cur_orders[b+1][j]=cur_orders[b+1][j],cur_orders[b][i]

        new_score,*_=evaluate(str_vals,blocks,indices,cur_orders,cur_precs)
        if new_score>cur_score or random.random()<math.exp((new_score-cur_score)/T):
            cur_score=new_score
            if new_score>best_score:
                best_score=new_score
                best_orders=[o[:] for o in cur_orders]
                best_precs=cur_precs[:]
        else:
            cur_orders=o_bak
            cur_precs=p_bak
        T*=SA_COOL
    return best_orders,best_precs

# ================= 主程序 =================
def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    inp, outp=sys.argv[1], sys.argv[2]
    with open(inp) as f:
        data=f.read().split()
    n=int(data[0])
    str_vals=data[1:]
    vals=[float(x) for x in str_vals]

    # 小规模特判，避免后续除零或空数组
    if n==0:
        with open(outp,'w') as f:
            f.write("0\n")
        return
    if n==1:
        with open(outp,'w') as f:
            f.write("1\n")
        return

    blocks=[vals[i:i+BLOCK_SIZE] for i in range(0,n,BLOCK_SIZE)]
    indices=[list(range(i+1,min(i+BLOCK_SIZE,n)+1)) for i in range(0,n,BLOCK_SIZE)]

    orders=[]
    precs=[]
    for b in blocks:
        order=sorted(range(len(b)),key=lambda i:abs(b[i]))
        absb=[abs(x) for x in b if x!=0]
        R=max(absb)/min(absb) if absb else 1
        prec='h' if R<FP16_RANGE_THRESHOLD else 's'
        orders.append(order)
        precs.append(prec)

    orders,precs=simulated_annealing(str_vals,blocks,indices,orders,precs)

    # 输出表达式
    def lin(idx,p):
        s=str(idx[0])
        for i in idx[1:]:
            s=f"{{{p}:{s},{i}}}"
        return s

    exprs=[lin([indices[b][i] for i in orders[b]],precs[b]) for b in range(len(blocks))]
    while len(exprs)>1:
        a,b=exprs.pop(),exprs.pop()
        exprs.append(f"{{d:{b},{a}}}")

    with open(outp,'w') as f:
        f.write(exprs[0]+"\n")

if __name__=="__main__":
    main()
