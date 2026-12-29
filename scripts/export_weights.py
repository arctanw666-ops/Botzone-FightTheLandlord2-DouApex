"""模型权重导出工具：将 PyTorch 模型执行 Conv-BN 无损融合并打包为紧凑二进制文件供 C++17 引擎加载。

二进制格式 (DOUAPEX1):
- Header: magic "DOUAPEX1" (8B), version uint32 (4B), flags uint32 (4B)
- 3 x ResnetCardNet (landlord, landlord_down, landlord_up):
    每个网络包含 16 个 Conv1d (全部已与 BatchNorm1d 无损融合为 weight+bias) 和 5 个 Linear (linear1..4 + wp_head) + wp_blend_alpha
    权重存储为 IEEE 754 float16 (2B/param)，bias 存储为 float32，单文件总大小仅 ~23 MB！
- 1 x BotzoneBidNet (7 个 Linear 层, float32)
- 1 x BeliefNet (4 个 Linear 层, float32)
"""

import argparse
import json
import os
import struct
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.models import ResnetCardNet, BotzoneBidNet, BeliefNet
from ml.agents import load_resnet_models


def fuse_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d):
    """无损融合 Conv1d(bias=False) + BatchNorm1d -> (w_fused, b_fused)。"""
    w = conv.weight.detach().cpu().float()  # (out_c, in_c, k)
    gamma = bn.weight.detach().cpu().float()
    beta = bn.bias.detach().cpu().float()
    mean = bn.running_mean.detach().cpu().float()
    var = bn.running_var.detach().cpu().float()
    eps = bn.eps

    scale = gamma / torch.sqrt(var + eps)
    w_fused = w * scale.view(-1, 1, 1)
    b_fused = beta - mean * scale
    return w_fused.numpy().astype(np.float32), b_fused.numpy().astype(np.float32)


def write_tensor_fp16(f, arr: np.ndarray):
    arr16 = arr.astype(np.float16)
    f.write(arr16.tobytes())


def write_tensor_fp32(f, arr: np.ndarray):
    arr32 = arr.astype(np.float32)
    f.write(arr32.tobytes())


def write_conv_bn(f, conv: nn.Conv1d, bn: nn.BatchNorm1d, use_fp16: bool = True):
    w, b = fuse_conv_bn(conv, bn)
    # 写入维度校验元数据 (out_c, in_c, k, stride, pad)
    f.write(struct.pack("<5i", w.shape[0], w.shape[1], w.shape[2], conv.stride[0], conv.padding[0]))
    if use_fp16:
        write_tensor_fp16(f, w)
    else:
        write_tensor_fp32(f, w)
    write_tensor_fp32(f, b)


def write_linear(f, lin: nn.Linear, use_fp16: bool = True):
    w = lin.weight.detach().cpu().float().numpy()  # (out_f, in_f)
    b = lin.bias.detach().cpu().float().numpy()    # (out_f,)
    f.write(struct.pack("<2i", w.shape[0], w.shape[1]))
    if use_fp16:
        write_tensor_fp16(f, w)
    else:
        write_tensor_fp32(f, w)
    write_tensor_fp32(f, b)


def export_resnet(f, m: ResnetCardNet, use_fp16: bool = True):
    m.eval()
    # conv1 + bn1
    write_conv_bn(f, m.conv1, m.bn1, use_fp16)
    # layer1, layer2, layer3: 每层 2 个 BasicBlock1D，其中 block 0 有 shortcut(conv+bn)，block 1 无 shortcut
    for layer in (m.layer1, m.layer2, m.layer3):
        for bi, blk in enumerate(layer):
            write_conv_bn(f, blk.conv1, blk.bn1, use_fp16)
            write_conv_bn(f, blk.conv2, blk.bn2, use_fp16)
            has_sc = 1 if len(blk.shortcut) > 0 else 0
            f.write(struct.pack("<i", has_sc))
            if has_sc:
                write_conv_bn(f, blk.shortcut[0], blk.shortcut[1], use_fp16)

    # linear1..4
    write_linear(f, m.linear1, use_fp16)
    write_linear(f, m.linear2, use_fp16)
    write_linear(f, m.linear3, use_fp16)
    write_linear(f, m.linear4, False)  # 输出层保留 fp32 精度

    has_wp = 1 if m.with_wp_head else 0
    alpha = float(m.wp_blend_alpha.item()) if m.with_wp_head else 0.0
    f.write(struct.pack("<if", has_wp, alpha))
    if has_wp:
        write_linear(f, m.wp_head, False)


def export_bid_net(f, ckpt_path: str):
    if not ckpt_path or not os.path.exists(ckpt_path):
        f.write(struct.pack("<i", 0))
        return
    f.write(struct.pack("<i", 1))
    net = BotzoneBidNet()
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=True)
    net.eval()
    for lin in (net.in_proj, net.res1_a, net.res1_b, net.res2_a, net.res2_b, net.head_elo, net.head_wp):
        write_linear(f, lin, False)


def export_belief_net(f, ckpt_path: str):
    if not ckpt_path or not os.path.exists(ckpt_path):
        f.write(struct.pack("<i", 0))
        return
    f.write(struct.pack("<i", 1))
    net = BeliefNet()
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=True)
    net.eval()
    for lin in (net.fc1, net.fc2, net.fc3, net.fc4):
        write_linear(f, lin, False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--card_dir", type=str, default="checkpoints/card_wp")
    parser.add_argument("--card_a_w", type=float, default=0.50, help="多模型集成中主模型 A 的权重")
    parser.add_argument("--card_a_alpha", type=float, default=-1.0, help="可选覆盖模型 A 的 wp_blend_alpha")
    parser.add_argument("--extra_cards", type=str, nargs="*", default=[], help="额外异构模型列表，格式: dir:weight:alpha (如 checkpoints/card_vrpo_v2:0.50:0.25)")
    parser.add_argument("--bid_ckpt", type=str, default="checkpoints/bid_net.ckpt")
    parser.add_argument("--belief_ckpt", type=str, default="checkpoints/belief_net.ckpt")
    parser.add_argument("--mc_cal_json", type=str, default="", help="可选去偏置 MC 底牌叫分标定 JSON")
    parser.add_argument("--out", type=str, default="checkpoints/dou_apex_v2.bin")
    parser.add_argument("--fp32", action="store_true", help="导出全 fp32 权重（默认主干 fp16 压缩）")
    args = parser.parse_args()

    use_fp16 = not args.fp32
    device = torch.device("cpu")
    models_a = load_resnet_models(args.card_dir, device)
    if args.card_a_alpha >= 0.0:
        for m in models_a.values():
            if m.with_wp_head:
                m.wp_blend_alpha.fill_(args.card_a_alpha)

    extras = []
    for spec in args.extra_cards:
        parts = spec.split(":")
        edir = parts[0]
        ew = float(parts[1]) if len(parts) >= 2 else 0.50
        ealpha = float(parts[2]) if len(parts) >= 3 else -1.0
        em = load_resnet_models(edir, device)
        if ealpha >= 0.0:
            for m in em.values():
                if m.with_wp_head:
                    m.wp_blend_alpha.fill_(ealpha)
        extras.append((edir, ew, ealpha, em))

    has_mc_cal = bool(args.mc_cal_json and os.path.exists(args.mc_cal_json))
    mc_cfg = None
    if has_mc_cal:
        with open(args.mc_cal_json, "r", encoding="utf-8") as jf:
            mc_cfg = json.load(jf)

    ver = 3 if (extras or has_mc_cal) else 1
    w_a = float(args.card_a_w) if extras else 1.0

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"DOUAPEX1")
        flags = 1 if use_fp16 else 0
        f.write(struct.pack("<2I", ver, flags))
        for role in ("landlord", "landlord_down", "landlord_up"):
            export_resnet(f, models_a[role], use_fp16=use_fp16)
        export_bid_net(f, args.bid_ckpt)
        export_belief_net(f, args.belief_ckpt)

        if ver >= 3:
            f.write(struct.pack("<if", len(extras), w_a))
            for edir, ew, ealpha, em in extras:
                f.write(struct.pack("<f", ew))
                for role in ("landlord", "landlord_down", "landlord_up"):
                    export_resnet(f, em[role], use_fp16=use_fp16)
            f.write(struct.pack("<i", 1 if has_mc_cal else 0))
            if has_mc_cal:
                f.write(
                    struct.pack(
                        "<6fi",
                        float(mc_cfg["c0"]),
                        float(mc_cfg["c_bid"]),
                        float(mc_cfg["c_mcwp"]),
                        float(mc_cfg["c_mcsc"]),
                        float(mc_cfg["gamma"]),
                        float(mc_cfg["delta0"]),
                        int(mc_cfg.get("num_mc", 12)),
                    )
                )

    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(
        f"已导出二进制融合权重 (ver={ver}): {args.out} ({sz_mb:.2f} MB, fp16={use_fp16}, "
        f"models={1+len(extras)} [w_a={w_a:.2f}, extra={[round(x[1],2) for x in extras]}], mc_cal={has_mc_cal})"
    )


if __name__ == "__main__":
    main()
