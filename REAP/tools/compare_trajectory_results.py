"""
对比两个轨迹结果目录，找出前缀相同但后缀（状态）不同的文件。

用法:
    python tools/compare_trajectory_results.py --dir_a /path/to/trajectories_a --dir_b /path/to/trajectories_b

文件命名格式: episode_0000_ARRIVED.json, episode_0000_COLLIDED.json, episode_0000_OUTTIME.json 等
"""

import argparse
import os


def extract_prefix_and_suffix(filename):
    """
    从文件名提取前缀和后缀（按最后一个下划线分割）。
    例如 episode_0000_ARRIVED.json -> (episode_0000, ARRIVED)
    """
    base = os.path.splitext(filename)[0]  # 去掉 .json
    parts = base.rsplit("_", 1)  # 从右侧只分割一次
    if len(parts) == 2:
        return parts[0], parts[1]
    return None, None


def main():
    parser = argparse.ArgumentParser(description="对比两个轨迹目录，找出前缀相同但后缀不同的文件")
    parser.add_argument("--dir_a", type=str, required=True, help="目录 A 路径")
    parser.add_argument("--dir_b", type=str, required=True, help="目录 B 路径")
    parser.add_argument("--suffix", type=str, default=".json", help="文件后缀，默认 .json")
    args = parser.parse_args()

    if not os.path.isdir(args.dir_a):
        print(f"错误: 目录 A 不存在: {args.dir_a}")
        return
    if not os.path.isdir(args.dir_b):
        print(f"错误: 目录 B 不存在: {args.dir_b}")
        return

    # 收集两个目录下的文件，按前缀分组
    def collect_by_prefix(dir_path):
        result = {}
        for f in os.listdir(dir_path):
            if f.endswith(args.suffix):
                prefix, suffix = extract_prefix_and_suffix(f)
                if prefix is not None:
                    result[prefix] = suffix
        return result

    dict_a = collect_by_prefix(args.dir_a)
    dict_b = collect_by_prefix(args.dir_b)

    # 找出两个目录都有的前缀
    common_prefixes = set(dict_a.keys()) & set(dict_b.keys())
    missing_in_a = set(dict_b.keys()) - set(dict_a.keys())
    missing_in_b = set(dict_a.keys()) - set(dict_b.keys())

    if missing_in_a:
        print(f"\n仅在目录 B 中存在的前缀: {sorted(missing_in_a)}")
    if missing_in_b:
        print(f"\n仅在目录 A 中存在的前缀: {sorted(missing_in_b)}")

    # 找出前缀相同但后缀不同的
    diffs = []
    for prefix in sorted(common_prefixes):
        suffix_a = dict_a[prefix]
        suffix_b = dict_b[prefix]
        if suffix_a != suffix_b:
            diffs.append((prefix, suffix_a, suffix_b))

    print(f"\n目录 A: {args.dir_a}")
    print(f"目录 B: {args.dir_b}")
    print(f"共 {len(common_prefixes)} 个相同前缀, 其中 {len(diffs)} 个后缀不同\n")

    if not diffs:
        print("无前缀相同但后缀不同的文件。")
        return

    print("前缀相同但后缀不同的文件:")
    print("-" * 70)
    for prefix, suffix_a, suffix_b in diffs:
        print(f"  {prefix}  |  目录A: {suffix_a}  |  目录B: {suffix_b}")
    print("-" * 70)
    print(f"共 {len(diffs)} 组")


if __name__ == "__main__":
    main()
