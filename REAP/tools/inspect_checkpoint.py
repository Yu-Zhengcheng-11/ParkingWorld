#!/usr/bin/env python3
"""
检查 .pt / .ckpt 权重文件包含哪些模块（本仓库常见格式）。

支持:
  1) SACAgent.save() 导出的整包: 顶层键如 sac_actor, sac_critic1, log_alpha, *_optimizer 等
  2) 预训练 / Lightning 风格: 含 state_dict 键，内部为 perception_model.* / planning_model.* 等
  3) 其它: 若为纯 state_dict 或单层张量 dict，按 key 前缀分组统计

用法:
  python tools/inspect_checkpoint.py /path/to/SAC_2999.pt
  python tools/inspect_checkpoint.py a.pt b.ckpt --prefix-depth 3
  python tools/inspect_checkpoint.py model.pt --no-shapes   # 仅前缀与参数量

需在 REAP 项目根目录运行，或已安装 torch 且能 import（本脚本仅依赖 torch）。
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

# 允许从项目根运行: python tools/inspect_checkpoint.py
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

SAC_TOP_LEVEL = {
    "log_alpha": "熵系数 log_α（标量参数，非 state_dict）",
    "sac_actor": "Actor（SACActorAdapter，内含 actor_net=E2EModel actor）",
    "sac_critic1": "Critic Q1（SACCriticAdapter）",
    "sac_critic_target1": "Critic Q1 目标网络",
    "sac_critic2": "Critic Q2",
    "sac_critic_target2": "Critic Q2 目标网络",
    "actor_optimizer": "Actor 优化器状态",
    "critic_optimizer1": "Critic1 优化器状态",
    "critic_optimizer2": "Critic2 优化器状态",
    "log_alpha_optimizer": "α 优化器状态",
}


def _is_tensor_dict(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    for v in obj.values():
        if hasattr(v, "shape") and hasattr(v, "dtype"):
            continue
        return False
    return True


def _count_params(sd: Dict[str, Any]) -> int:
    n = 0
    for v in sd.values():
        if hasattr(v, "numel"):
            n += v.numel()
    return n


def _prefix_groups(
    keys: List[str], depth: int
) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = defaultdict(list)
    for k in sorted(keys):
        parts = k.split(".")
        prefix = ".".join(parts[: min(depth, len(parts))])
        groups[prefix].append(k)
    return dict(groups)


def _print_state_dict_tree(
    name: str,
    sd: Dict[str, Any],
    prefix_depth: int,
    show_shapes: bool,
    max_keys_sample: int,
) -> None:
    n_params = _count_params(sd)
    print(f"  [{name}] 参数张量数: {len(sd)}, 总元素数: {n_params:,} (~{n_params / 1e6:.3f} M)")
    groups = _prefix_groups(list(sd.keys()), prefix_depth)
    print(f"  按前 {prefix_depth} 级前缀分组:")
    for prefix in sorted(groups.keys()):
        sub_keys = groups[prefix]
        sub_n = 0
        for sk in sub_keys:
            v = sd[sk]
            if hasattr(v, "numel"):
                sub_n += v.numel()
        print(f"    · {prefix}  ({len(sub_keys)} keys, ~{sub_n / 1e6:.3f} M params)")
        if show_shapes and len(sub_keys) <= max_keys_sample:
            for sk in sub_keys[:max_keys_sample]:
                v = sd[sk]
                sh = tuple(v.shape) if hasattr(v, "shape") else "?"
                print(f"        {sk}: {sh}")
        elif show_shapes and len(sub_keys) > max_keys_sample:
            for sk in sub_keys[:3]:
                v = sd[sk]
                sh = tuple(v.shape) if hasattr(v, "shape") else "?"
                print(f"        {sk}: {sh}")
            print(f"        ... 另有 {len(sub_keys) - 3} 个 key")


def inspect_one(path: str, prefix_depth: int, show_shapes: bool, max_keys_sample: int) -> None:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        print(f"[错误] 文件不存在: {path}", file=sys.stderr)
        return

    try:
        import torch
    except ImportError:
        print("需要安装 PyTorch: pip install torch", file=sys.stderr)
        sys.exit(1)

    print("=" * 72)
    print(f"文件: {path}")
    print(f"大小: {os.path.getsize(path) / 1024 / 1024:.2f} MB")
    try:
        ckpt = torch.load(path, map_location="cpu")
    except Exception as e:
        print(f"[错误] torch.load 失败: {e}", file=sys.stderr)
        return

    if not isinstance(ckpt, dict):
        print(f"顶层类型: {type(ckpt).__name__}（非 dict，无法按模块解析）")
        return

    top_keys = list(ckpt.keys())
    print(f"顶层键 ({len(top_keys)}): {top_keys}")
    print()

    # --- 预训练 / Lightning: state_dict ---
    if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        print("[格式] 检测到键 'state_dict'（常见于预训练 .ckpt / Lightning）")
        extra = [k for k in top_keys if k != "state_dict"]
        if extra:
            print(f"  其它顶层键: {extra}")
        sd = ckpt["state_dict"]
        if _is_tensor_dict(sd):
            _print_state_dict_tree("state_dict", sd, prefix_depth, show_shapes, max_keys_sample)
        else:
            print("  state_dict 内不是纯张量映射，跳过树状统计")
        print()
        # 常见子模块说明
        first_level = set(k.split(".")[0] for k in sd.keys() if isinstance(k, str))
        print("  常见前缀含义（Actor 预训练）:")
        print("    perception_model.*  —  LSS+BEV+OCC/PSD/BEV 等 PerceptionModel")
        print("    planning_model.*      —  PlanningModel（策略头）")
        print("    target_selector_model.* — 车位/目标选择（若预训练包含）")
        print()

    # --- SAC 整包 ---
    sac_like = [k for k in SAC_TOP_LEVEL if k in ckpt]
    if sac_like:
        print("[格式] 检测到 SACAgent.save() 风格顶层键")
        for k in sorted(sac_like):
            desc = SAC_TOP_LEVEL.get(k, "")
            v = ckpt[k]
            print(f"  · {k}: {desc}")
            if _is_tensor_dict(v):
                _print_state_dict_tree(k, v, prefix_depth, show_shapes, max_keys_sample)
            else:
                tname = type(v).__name__
                if hasattr(v, "shape"):
                    print(f"      张量 shape: {tuple(v.shape)}, dtype: {getattr(v, 'dtype', '')}")
                else:
                    print(f"      类型: {tname}（非 state_dict）")
            print()

        other = [k for k in top_keys if k not in SAC_TOP_LEVEL]
        if other:
            print(f"[其它顶层键] {other}")
            for k in other:
                v = ckpt[k]
                if _is_tensor_dict(v):
                    _print_state_dict_tree(k, v, prefix_depth, show_shapes, max_keys_sample)
                else:
                    print(f"  {k}: {type(v).__name__}")
            print()

    # --- 若只有单一 state_dict 风格（无 sac_* 也无 state_dict 键名）---
    if not sac_like and "state_dict" not in ckpt:
        tensor_keys = [k for k, v in ckpt.items() if hasattr(v, "shape")]
        if len(tensor_keys) == len(ckpt) and tensor_keys:
            print("[格式] 顶层即为纯 state_dict（扁平权重）")
            _print_state_dict_tree("root", ckpt, prefix_depth, show_shapes, max_keys_sample)


def main():
    parser = argparse.ArgumentParser(description="检查 .pt/.ckpt 权重包含哪些网络组成部分")
    parser.add_argument(
        "paths",
        nargs="+",
        help="权重文件路径（一个或多个 .pt / .ckpt）",
    )
    parser.add_argument(
        "--prefix-depth",
        type=int,
        default=3,
        help="按 key 的前几级前缀分组（默认 3，如 actor_net.perception_model.lss_bev_model）",
    )
    parser.add_argument(
        "--no-shapes",
        action="store_true",
        help="不打印部分张量 shape（仅分组与参数量）",
    )
    parser.add_argument(
        "--max-shape-keys",
        type=int,
        default=12,
        help="每组最多打印多少条完整 shape（默认 12）",
    )
    args = parser.parse_args()
    show_shapes = not args.no_shapes
    for p in args.paths:
        inspect_one(p, args.prefix_depth, show_shapes, args.max_shape_keys)


if __name__ == "__main__":
    main()
