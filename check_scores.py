"""
统计solution.py在所有case上的得分
"""
import subprocess
import os
import glob

def evaluate_case(case_file):
    """评估单个case"""
    output_file = case_file.replace('cases/', 'output_').replace('.txt', '_check.txt')
    try:
        # 运行solution
        subprocess.run(['python', 'solution.py', case_file, output_file], 
                      capture_output=True, check=True)
        
        # 运行evaluate_single
        result = subprocess.run(['python', 'evaluate_single.py', case_file, output_file],
                              capture_output=True, text=True, encoding='utf-8', errors='ignore')
        
        # 提取得分
        for line in result.stdout.split('\n'):
            if '总分 Score:' in line:
                score_str = line.split('Score:')[1].strip()
                try:
                    return float(score_str)
                except:
                    pass
    except:
        pass
    return None

def main():
    case_files = sorted(glob.glob('cases/*.txt'))
    scores = []
    
    print("正在评估所有case...")
    for case_file in case_files:
        score = evaluate_case(case_file)
        if score is not None:
            case_name = os.path.basename(case_file)
            scores.append((case_name, score))
            print(f"{case_name}: {score:.2f}")
    
    print(f"\n总计: {len(scores)} cases")
    if scores:
        min_score = min(s for _, s in scores)
        max_score = max(s for _, s in scores)
        avg_score = sum(s for _, s in scores) / len(scores)
        print(f"最低分: {min_score:.2f}")
        print(f"最高分: {max_score:.2f}")
        print(f"平均分: {avg_score:.2f}")
        
        # 统计低于47.14的case
        below_threshold = [(c, s) for c, s in scores if s < 47.14]
        if below_threshold:
            print(f"\n低于47.14的case ({len(below_threshold)}个):")
            for c, s in below_threshold:
                print(f"  {c}: {s:.2f}")
        else:
            print("\n✓ 所有case得分 >= 47.14")
        
        # 统计达到81.64的case
        high_score = [(c, s) for c, s in scores if s >= 81.64]
        if high_score:
            print(f"\n达到81.64的case ({len(high_score)}个):")
            for c, s in high_score:
                print(f"  {c}: {s:.2f}")

if __name__ == "__main__":
    main()

