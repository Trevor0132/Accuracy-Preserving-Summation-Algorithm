#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量评估脚本 - 测试所有测试用例
"""
import os
import sys
import time
from compare_all import evaluate_solution, run_solution

def main():
    cases_dir = "cases"
    solution_file = "solution_optimized.py"
    output_dir = "batch_output"
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有测试用例文件
    case_files = sorted([f for f in os.listdir(cases_dir) 
                        if f.endswith('.txt') and not f.endswith('_check.txt')])
    
    print(f"开始批量评估，共 {len(case_files)} 个测试用例")
    print("=" * 80)
    
    # 记录结果
    results = []
    success_count = 0
    precision_meet_count = 0
    
    start_time = time.time()
    
    for i, case_file in enumerate(case_files, 1):
        print(f"测试用例 {i}/{len(case_files)}: {case_file}")
        
        input_path = os.path.join(cases_dir, case_file)
        output_path = os.path.join(output_dir, f"output_{case_file}")
        
        # 运行解决方案
        if run_solution(solution_file, input_path, output_path):
            try:
                # 评估结果
                result = evaluate_solution(input_path, output_path)
                results.append((case_file, result))
                
                # 检查精度要求
                if result['A'] <= 0.1:
                    precision_meet_count += 1
                success_count += 1
                
                print(f"  ✓ 成功 - A={result['A']:.6f}, 相对误差={result['relative_error']:.2e}")
                
            except Exception as e:
                print(f"  ⚠️  评估失败: {e}")
        else:
            print(f"  ❌ 运行失败")
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    print("=" * 80)
    print("批量评估完成")
    print("=" * 80)
    print(f"总测试用例数: {len(case_files)}")
    print(f"成功运行: {success_count}/{len(case_files)}")
    print(f"满足精度要求(A≤0.1): {precision_meet_count}/{len(case_files)}")
    print(f"总耗时: {elapsed:.2f} 秒")
    print()
    
    # 输出详细结果
    print("详细结果:")
    print(f"{'测试用例':<10} {'N':>4} {'A':>8} {'相对误差':>15} {'状态':<10}")
    print("-" * 50)
    
    for case_file, result in results:
        status = "通过" if result['A'] <= 0.1 else "未通过"
        err_str = f"{result['relative_error']:.2e}" if result['relative_error'] > 0 else "0"
        print(f"{case_file:<10} {result['n']:>4} {result['A']:>8.6f} {err_str:>15} {status:<10}")
    
    print()
    print("=" * 80)

if __name__ == "__main__":
    main()