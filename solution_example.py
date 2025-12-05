import sys

def main():
    if len(sys.argv) != 3:
        print("Usage: python solution_example.py <input_file> <output_file>", file=sys.stderr)
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    with open(input_path, 'r') as f:
        data = f.read().split()

    n = int(data[0])
    indices = ','.join(str(i) for i in range(1, n + 1))
    output = f"{{d:{indices}}}"

    # === 写入输出文件（UTF-8 无 BOM）===
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        f.write(output + '\n')

    print(f"Solution written to {output_path}", file=sys.stderr)

if __name__ == "__main__":
    main()