"""
测试脚本 - 运行解决方案并验证输出格式
"""
import subprocess
import sys
import os
import re


def validate_output(output, n):
    """验证输出格式是否正确"""
    output = output.strip()
    
    # 检查基本格式
    if not output.startswith('{') or not output.endswith('}'):
        return False, "输出必须以 { 开始，以 } 结束"
    
    # 提取所有数字索引
    indices = set(map(int, re.findall(r'\b(\d+)\b', output)))
    expected = set(range(1, n + 1))
    
    if indices != expected:
        missing = expected - indices
        extra = indices - expected
        msg = []
        if missing:
            msg.append(f"缺少索引: {missing}")
        if extra:
            msg.append(f"多余索引: {extra}")
        return False, "; ".join(msg)
    
    return True, "格式正确"


def run_solution(solution_file, input_file, output_file):
    """运行解决方案"""
    cmd = [sys.executable, solution_file, input_file, output_file]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode == 0, result.stderr


def main():
    cases_dir = "cases"
    solutions = [
        "solution_v1_double.py",
        "solution_v2_hierarchical.py", 
        "solution_v3_smart.py",
    ]
    
    # 获取所有测试用例
    case_files = sorted([f for f in os.listdir(cases_dir) if f.endswith('.txt')])
    
    for solution in solutions:
        if not os.path.exists(solution):
            print(f"\n跳过 {solution} (文件不存在)")
            continue
            
        print(f"\n{'='*60}")
        print(f"测试解决方案: {solution}")
        print('='*60)
        
        for case_file in case_files:
            input_path = os.path.join(cases_dir, case_file)
            output_path = f"output_{case_file}"
            
            # 读取输入获取n
            with open(input_path, 'r') as f:
                data = f.read().split()
            n = int(data[0])
            
            # 运行解决方案
            success, stderr = run_solution(solution, input_path, output_path)
            
            if not success:
                print(f"  {case_file}: 运行失败")
                continue
            
            # 读取输出
            with open(output_path, 'r') as f:
                output = f.read()
            
            # 验证格式
            valid, msg = validate_output(output, n)
            status = "✓" if valid else "✗"
            
            # 计算输出长度
            output_len = len(output.strip())
            
            print(f"  {case_file}: N={n:6d}, 输出长度={output_len:8d}, {status} {msg}")
            
            # 清理输出文件
            if os.path.exists(output_path):
                os.remove(output_path)


if __name__ == "__main__":
    main()

