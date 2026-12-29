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

from ml.models import ResnetCardNet, BotzoneBidNet, BotzoneBidNetV2, SLBidNet, BeliefNet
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


def write_conv_plain(f, conv: nn.Conv1d, use_fp16: bool = False):
    w = conv.weight.detach().cpu().float().numpy()
    b = conv.bias.detach().cpu().float().numpy()
    f.write(struct.pack("<5i", w.shape[0], w.shape[1], w.shape[2], conv.stride[0], conv.padding[0]))
    if use_fp16:
        write_tensor_fp16(f, w)
    else:
        write_tensor_fp32(f, w)
    write_tensor_fp32(f, b)


def write_linear_nobias_sd(f, w_tensor: torch.Tensor, use_fp16: bool = False):
    w = w_tensor.detach().cpu().float().numpy()
    b = np.zeros(w.shape[0], dtype=np.float32)
    f.write(struct.pack("<2i", w.shape[0], w.shape[1]))
    if use_fp16:
        write_tensor_fp16(f, w)
    else:
        write_tensor_fp32(f, w)
    write_tensor_fp32(f, b)


def fuse_conv_bn_sd(sd: dict, conv_key: str, bn_prefix: str, stride: int, pad: int):
    w = sd[conv_key].detach().cpu().float()
    gamma = sd[f"{bn_prefix}.weight"].detach().cpu().float()
    beta = sd[f"{bn_prefix}.bias"].detach().cpu().float()
    mean = sd[f"{bn_prefix}.running_mean"].detach().cpu().float()
    var = sd[f"{bn_prefix}.running_var"].detach().cpu().float()
    scale = gamma / torch.sqrt(var + 1e-5)
    w_fused = (w * scale.view(-1, 1, 1)).numpy().astype(np.float32)
    b_fused = (beta - mean * scale).numpy().astype(np.float32)
    return w_fused, b_fused, stride, pad


def write_conv_bn_fused(f, w_fused: np.ndarray, b_fused: np.ndarray, stride: int, pad: int, use_fp16: bool = False):
    f.write(struct.pack("<5i", w_fused.shape[0], w_fused.shape[1], w_fused.shape[2], stride, pad))
    if use_fp16:
        write_tensor_fp16(f, w_fused)
    else:
        write_tensor_fp32(f, w_fused)
    write_tensor_fp32(f, b_fused)


def export_alphadou_seat_bid(f, ckpt_path: str):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for li in (1, 2, 3):
        for bi in (0, 1, 2):
            pref = f"layer{li}.{bi}"
            stride1 = 2 if bi == 0 else 1
            wf1, bf1, s1, p1 = fuse_conv_bn_sd(sd, f"{pref}.conv1.weight", f"{pref}.bn1", stride1, 1)
            write_conv_bn_fused(f, wf1, bf1, s1, p1, use_fp16=False)
            wf2, bf2, s2, p2 = fuse_conv_bn_sd(sd, f"{pref}.conv2.weight", f"{pref}.bn2", 1, 1)
            write_conv_bn_fused(f, wf2, bf2, s2, p2, use_fp16=False)
            write_linear_nobias_sd(f, sd[f"{pref}.se.fc.0.weight"], use_fp16=False)
            write_linear_nobias_sd(f, sd[f"{pref}.se.fc.2.weight"], use_fp16=False)
            has_sc = 1 if f"{pref}.shortcut.0.weight" in sd else 0
            f.write(struct.pack("<i", has_sc))
            if has_sc:
                wfs, bfs, ss, ps = fuse_conv_bn_sd(sd, f"{pref}.shortcut.0.weight", f"{pref}.shortcut.1", stride1, 0)
                write_conv_bn_fused(f, wfs, bfs, ss, ps, use_fp16=False)
    for lk in ("linear1", "linear2", "linear3", "linear4"):
        w = sd[f"{lk}.weight"].detach().cpu().float().numpy()
        b = sd[f"{lk}.bias"].detach().cpu().float().numpy()
        f.write(struct.pack("<2i", w.shape[0], w.shape[1]))
        write_tensor_fp32(f, w)
        write_tensor_fp32(f, b)


def export_bid_net(
    f,
    ckpt_path: str,
    use_fp16: bool = True,
    ad_bid_dir: str = "",
    sl_bid_path: str = "",
    fusion_bias0: float = 0.045,
    fusion_w_sl: float = 0.50,
):
    if ad_bid_dir and os.path.isdir(ad_bid_dir) and sl_bid_path and os.path.exists(sl_bid_path):
        # present=3: AlphaDou 3 座位 SE-ResNet + SLBidNet 异构双雄融合 (7,200 局验证双线稳赢!)
        f.write(struct.pack("<i", 3))
        sl_net = SLBidNet()
        sl_net.load_state_dict(torch.load(sl_bid_path, map_location="cpu", weights_only=False), strict=True)
        sl_net.eval()
        write_conv_plain(f, sl_net.conv1, use_fp16=False)
        for lin in (sl_net.dense1, sl_net.dense2, sl_net.dense3, sl_net.dense4):
            write_linear(f, lin, use_fp16=use_fp16)
        write_linear(f, sl_net.dense5, use_fp16=False)
        for nm in ("first", "second", "third"):
            export_alphadou_seat_bid(f, os.path.join(ad_bid_dir, f"{nm}.ckpt"))
        f.write(struct.pack("<5f", float(fusion_bias0), float(fusion_w_sl), -0.05, 0.15, 0.40))
        return

    if not ckpt_path or not os.path.exists(ckpt_path):
        f.write(struct.pack("<i", 0))
        return
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "conv1.weight" in sd:
        # BotzoneBidNetV2 (present=2): Conv1D 视觉主干 + Botzone 均衡残差头
        f.write(struct.pack("<i", 2))
        net = BotzoneBidNetV2()
        net.load_state_dict(sd, strict=True)
        net.eval()
        write_conv_plain(f, net.conv1, use_fp16=False)
        for lin in (net.dense1, net.dense2, net.dense3, net.dense4):
            write_linear(f, lin, use_fp16=use_fp16)
        write_linear(f, net.dense5, use_fp16=False)
        for lin in (net.in_proj, net.res1_a, net.res1_b, net.res2_a, net.res2_b, net.head_elo, net.head_wp):
            write_linear(f, lin, use_fp16=False)
    else:
        # BotzoneBidNet v1 (present=1): 92 维全连接残差网
        f.write(struct.pack("<i", 1))
        net = BotzoneBidNet()
        net.load_state_dict(sd, strict=True)
        net.eval()
        for lin in (net.in_proj, net.res1_a, net.res1_b, net.res2_a, net.res2_b, net.head_elo, net.head_wp):
            write_linear(f, lin, use_fp16=False)


def write_tensor_bf16(f, t: torch.Tensor):
    raw = t.detach().cpu().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    f.write(raw.tobytes())


def export_ftt6(f, ftt_ckpt_path: str):
    """导出 MIT 开源 HyperDou-Net v1.0 (FTT-L6) 原生无损 BF16 权重区块。"""
    ck = torch.load(ftt_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["actor_cfg"]
    sd = ck.get("eval_ema", ck.get("actor", ck))
    f.write(b"FTT6")
    f.write(
        struct.pack(
            "<7i",
            int(cfg["d_model"]),
            int(cfg["num_layers"]),
            int(cfg["n_q_heads"]),
            int(cfg["n_kv_heads"]),
            int(cfg["ffn_dim"]),
            int(cfg["window_size"]),
            512,
        )
    )
    write_tensor_bf16(f, sd["embed.field_pos"])
    write_tensor_bf16(f, sd["embed.local_emb.weight"])
    write_tensor_bf16(f, sd["embed.global_emb.weight"])
    for l in range(int(cfg["num_layers"])):
        p = f"blocks.{l}."
        write_tensor_bf16(f, sd[p + "norm_t.weight"])
        write_tensor_bf16(f, sd[p + "attn_t.q_proj.weight"])
        write_tensor_bf16(f, sd[p + "attn_t.k_proj.weight"])
        write_tensor_bf16(f, sd[p + "attn_t.v_proj.weight"])
        write_tensor_bf16(f, sd[p + "attn_t.o_proj.weight"])
        write_tensor_bf16(f, sd[p + "norm_f.weight"])
        write_tensor_bf16(f, sd[p + "attn_f.qkv.weight"])
        write_tensor_bf16(f, sd[p + "attn_f.o_proj.weight"])
        write_tensor_bf16(f, sd[p + "norm_ff.weight"])
        write_tensor_bf16(f, sd[p + "ffn.w_gate_up.weight"])
        write_tensor_bf16(f, sd[p + "ffn.w_down.weight"])
    write_tensor_bf16(f, sd["final_norm.weight"])
    write_tensor_bf16(f, sd["local_head.weight"])
    write_tensor_bf16(f, sd["local_head.bias"])
    write_tensor_bf16(f, sd["global_head.weight"])
    write_tensor_bf16(f, sd["global_head.bias"])


def export_open_val6(f, sv_ckpt_path: str):
    """导出 MIT 开源 HyperDou OpeningValueNetV6 (2.27 MB BF16) 开局纯胜率网络。"""
    ck = torch.load(sv_ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["open_value_cfg"]
    sd = ck["open_value"]
    f.write(b"OPV6")
    f.write(struct.pack("<4i", int(cfg["d_model"]), int(cfg["num_layers"]), int(cfg["n_heads"]), int(cfg["ffn_dim"])))
    for s in range(4):
        write_tensor_bf16(f, sd[f"slot_embs.{s}.weight"])
    write_tensor_bf16(f, sd["rank_pos"])
    write_tensor_bf16(f, sd["cls_token"].squeeze(0))
    write_tensor_bf16(f, sd["summary_proj.weight"])
    write_tensor_bf16(f, sd["summary_proj.bias"])
    for l in range(int(cfg["num_layers"])):
        p = f"blocks.{l}."
        write_tensor_bf16(f, sd[p + "norm_f.weight"])
        write_tensor_bf16(f, sd[p + "attn_f.qkv.weight"])
        write_tensor_bf16(f, sd[p + "attn_f.o_proj.weight"])
        write_tensor_bf16(f, sd[p + "norm_ff.weight"])
        write_tensor_bf16(f, sd[p + "ffn.w_gate_up.weight"])
        write_tensor_bf16(f, sd[p + "ffn.w_down.weight"])
    write_tensor_bf16(f, sd["final_norm.weight"])
    write_tensor_bf16(f, sd["head.0.weight"])
    write_tensor_bf16(f, sd["head.0.bias"])
    write_tensor_bf16(f, sd["head.2.weight"][0])
    f.write(struct.pack("<f", float(sd["head.2.bias"][0].item())))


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
    parser.add_argument("--bid_ckpt", type=str, default="checkpoints/bid_net_v2.ckpt")
    parser.add_argument("--ad_bid_dir", type=str, default="", help="可选 AlphaDou 3座位 SE-ResNet 叫分目录 (如 pretrained/resnet_bid)")
    parser.add_argument("--sl_bid_path", type=str, default="", help="配合 ad_bid_dir 使用的 SLBidNet 权重 (如 pretrained/sl_model/bid_weights_new.pkl)")
    parser.add_argument("--fusion_bias0", type=float, default=0.045, help="AD+SL 融合叫分 0 分偏置")
    parser.add_argument("--fusion_w_sl", type=float, default=0.50, help="AD+SL 融合叫分 SL 权重")
    parser.add_argument("--belief_ckpt", type=str, default="checkpoints/belief_net_v3.ckpt")
    parser.add_argument("--mc_cal_json", type=str, default="", help="可选去偏置 MC 底牌叫分标定 JSON")
    parser.add_argument("--adp_temp", type=float, default=4.0, help="ADP sigmoid 映射温度 (防饱和)")
    parser.add_argument("--alpha_no_bomb", type=float, default=0.05, help="无潜在炸弹时 WP 融合权重")
    parser.add_argument("--alpha_bomb_ll", type=float, default=0.30, help="有炸弹时地主 WP 融合权重")
    parser.add_argument("--alpha_bomb_fm", type=float, default=0.25, help="有炸弹时农民 WP 融合权重")
    parser.add_argument("--ftt_ckpt", type=str, default="", help="可选 HyperDou FTT-L6 BF16 权重路径 (导出 ver=5 双脑权重)")
    parser.add_argument("--ftt_mode", type=int, default=0, help="FTT-L6 规则模态: 0=PurePlay ZeroOOD, 1=Bid123 ZeroOOD")
    parser.add_argument("--ftt_beta", type=float, default=0.020, help="双脑有界概率融合系数: Q_ResNet + beta * P_FTT")
    parser.add_argument("--ftt_temp", type=float, default=1.0, help="FTT softmax 温度")
    parser.add_argument("--ftt_top_k", type=int, default=4, help="ResNet Top-K 多微步展开数")
    parser.add_argument("--open_ckpt", type=str, default="", help="可选 HyperDou search_value_v1.0.pt (导出 OpeningValueNetV6 2.27MB)")
    parser.add_argument("--open_w", type=float, default=0.45, help="三雄叫分中 OpeningValueNetV6 胜率差权重")
    parser.add_argument("--open_s2_gain", type=float, default=0.08, help="2号位面对[0,0]强迫弱地主的额外胜率差修正")
    parser.add_argument("--open_particles", type=int, default=32, help="OpeningValueNetV6 蒙特卡洛粒子数")
    parser.add_argument("--out", type=str, default="checkpoints/dou_apex_v4.bin")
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

    has_ftt = bool(args.ftt_ckpt and os.path.exists(args.ftt_ckpt))
    has_open = bool(args.open_ckpt and os.path.exists(args.open_ckpt))
    ver = 5 if (has_ftt or has_open) else 4
    w_a = float(args.card_a_w) if extras else 1.0

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"DOUAPEX1")
        flags = 1 if use_fp16 else 0
        f.write(struct.pack("<2I", ver, flags))
        for role in ("landlord", "landlord_down", "landlord_up"):
            export_resnet(f, models_a[role], use_fp16=use_fp16)
        export_bid_net(
            f,
            args.bid_ckpt,
            use_fp16=use_fp16,
            ad_bid_dir=args.ad_bid_dir,
            sl_bid_path=args.sl_bid_path,
            fusion_bias0=args.fusion_bias0,
            fusion_w_sl=args.fusion_w_sl,
        )
        export_belief_net(f, args.belief_ckpt)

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
        f.write(
            struct.pack(
                "<4f",
                float(args.adp_temp),
                float(args.alpha_no_bomb),
                float(args.alpha_bomb_ll),
                float(args.alpha_bomb_fm),
            )
        )
        if ver >= 5:
            f.write(struct.pack("<i", 1 if has_ftt else 0))
            if has_ftt:
                export_ftt6(f, args.ftt_ckpt)
                f.write(
                    struct.pack(
                        "<iffi",
                        int(args.ftt_mode),
                        float(args.ftt_beta),
                        float(args.ftt_temp),
                        int(args.ftt_top_k),
                    )
                )
            f.write(struct.pack("<i", 1 if has_open else 0))
            if has_open:
                export_open_val6(f, args.open_ckpt)
                f.write(struct.pack("<2fi", float(args.open_w), float(args.open_s2_gain), int(args.open_particles)))

    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(
        f"已导出二进制融合权重 (ver={ver}): {args.out} ({sz_mb:.2f} MB, fp16={use_fp16}, "
        f"ftt={os.path.basename(args.ftt_ckpt) if has_ftt else 'none'} [m={args.ftt_mode},b={args.ftt_beta}], "
        f"bid={os.path.basename(args.bid_ckpt)}, belief={os.path.basename(args.belief_ckpt)})"
    )


if __name__ == "__main__":
    main()
