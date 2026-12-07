#!/usr/bin/env python3
"""
trace_acts.py -- dump named intermediate activations of BiRefNet-portrait for
debugging a Rust/MLX port.

Hooks only (the model source is not modified).  Every captured tensor is cloned
and saved as a plain .npy (float32 little-endian, standard header, no pickle)
named  name.replace('.', '_') + '.npy'.

Usage:
  .venv-ref/bin/python trace_acts.py --size 512 --name rand512  --out golden/trace
  .venv-ref/bin/python trace_acts.py --size 128 --name rand128  --out golden/trace128
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

WS = Path(__file__).resolve().parent
sys.path.insert(0, str(WS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ref_infer  # noqa: E402


def sq_reshape(t):
    """(B,L,C) -> (B,H,W,C) with H=W=sqrt(L)."""
    B, L, C = t.shape
    h = math.isqrt(L)
    assert h * h == L, f"non-square token grid L={L}"
    return t.reshape(B, h, h, C)


def nhwc_to_nchw(t):
    B, H, W, C = t.shape
    return t.permute(0, 3, 1, 2)


def trace(model, x, outdir, tag):
    outdir.mkdir(parents=True, exist_ok=True)
    caps = {}          # name -> tensor (already prepared for saving)
    lists = {}         # name -> list[tensor] (container args, used only internally)
    notes = {}         # name -> str
    raw_shapes = {}    # name -> "module output shape"

    def hook_out(name, reshape=None, note="", first_only=False):
        def fn(module, args, kwargs, out):
            if first_only and name in caps:
                return
            t = out.detach().clone()
            raw_shapes[name] = tuple(t.shape)
            if reshape is not None:
                t = reshape(t)
            caps[name] = t
            notes[name] = note
        return fn

    def hook_in(name, note="", first_only=False):
        def fn(module, args, kwargs, out):
            if first_only and name in caps:
                return
            a = args[0]
            if isinstance(a, (list, tuple)):
                # container argument (e.g. Decoder's `features`): keep in memory only
                lists[name] = [t.detach().clone() for t in a]
                raw_shapes[name] = ("list[%d] of %s" % (len(a), [tuple(t.shape) for t in a]))
                notes[name] = note
                return
            t = a.detach().clone()
            raw_shapes[name] = tuple(t.shape)
            caps[name] = t
            notes[name] = note
        return fn

    handles = []

    def reg(mod, name, kind="out", reshape=None, note="", first_only=False):
        if kind == "in":
            handles.append(mod.register_forward_hook(hook_in(name, note, first_only), with_kwargs=True))
        else:
            handles.append(mod.register_forward_hook(hook_out(name, reshape, note, first_only), with_kwargs=True))

    bb = model.bb
    # NOTE first_only=True: forward_enc runs the backbone TWICE (full res, then
    # half res for mul_scl_ipt='cat'); we only keep the first (full resolution) call.
    reg(bb.patch_embed.proj, "bb.patch_embed.out", first_only=True,
        note="patch_embed.proj (Conv2d 3->192, k=4, s=4) output, before patch_embed.norm")
    for i in range(4):
        reg(getattr(bb, f"norm{i}"), f"bb.stage{i}", first_only=True,
            reshape=lambda t: nhwc_to_nchw(sq_reshape(t)),
            note="outs[i] of SwinTransformer.forward: after norm_i, permuted to NCHW")
    for b in range(2):
        reg(bb.layers[0].blocks[b], f"bb.layers.0.blocks.{b}", first_only=True, reshape=sq_reshape,
            note="SwinTransformerBlock output reshaped (B,L,C)->(B,H,W,C)")
    reg(bb.layers[0].blocks[1].attn, "bb.layers.0.blocks.1.attn", first_only=True,
        note="WindowAttention output (B_, N, C), saved as-is (padded windows included)")

    reg(model.squeeze_module, "enc.x4_squeeze_in", kind="in",
        note="tensor fed to squeeze_module = encoder x4 after mul_scl_ipt='cat' + cxt concat")
    reg(model.squeeze_module, "enc.squeeze",
        note="squeeze_module output = decoder x4")

    dec = model.decoder
    reg(dec, "dec.features", kind="in", note="decoder input list [x, x1, x2, x3, x4]")
    for i in (4, 3, 2, 1):
        blk = getattr(dec, f"decoder_block{i}")
        reg(blk, f"dec.block{i}.in", kind="in",
            note="decoder_block%d input (after ipt_blk concat)" % i)
        reg(blk, f"dec.block{i}.out", note="decoder_block%d output" % i)
    reg(dec.decoder_block1.dec_att, "dec.block1.dec_att.in", kind="in",
        note="ASPPDeformable input (inter_channels=64)")
    reg(dec.decoder_block1.dec_att, "dec.block1.dec_att.out",
        note="ASPPDeformable output after dropout (eval: identity)")
    for i in (4, 3, 2):
        reg(getattr(dec, f"gdt_convs_attn_{i}"), f"dec.gdt_attn{i}.logit",
            note="gdt attention logits; p%d_after = block%d.out * sigmoid(this)" % (i, i))
    reg(dec.conv_out1, "dec.p1_out.logits", note="conv_out1 output = p1_out = preds[-1]")

    with torch.no_grad():
        preds = model(x)

    for h in handles:
        h.remove()

    # ---- derive p4/p3/p2 (post gdt-attention) and validate the derivation ----
    x_in, x1, x2, x3, x4d = lists["dec.features"]
    derived = {}
    checks = []
    for i in (4, 3, 2):
        p = caps[f"dec.block{i}.out"] * torch.sigmoid(caps[f"dec.gdt_attn{i}.logit"])
        derived[f"dec.p{i}"] = p
        notes[f"dec.p{i}"] = ("decoder p%d after gdt attention = block%d.out * sigmoid(gdt_attn%d)"
                              % (i, i, i))
    # p4 -> _p3 = interp(p4) + lateral_block4(x3); decoder_block3 input starts with it
    with torch.no_grad():
        ch3 = dec.lateral_block4(x3)
        _p3 = F.interpolate(derived["dec.p4"], size=x3.shape[2:], mode="bilinear", align_corners=True) + ch3
        checks.append(("p4->block3.in", float((_p3 - caps["dec.block3.in"][:, : _p3.shape[1]]).abs().max())))
        ch2 = dec.lateral_block3(x2)
        _p2 = F.interpolate(derived["dec.p3"], size=x2.shape[2:], mode="bilinear", align_corners=True) + ch2
        checks.append(("p3->block2.in", float((_p2 - caps["dec.block2.in"][:, : _p2.shape[1]]).abs().max())))
        ch1 = dec.lateral_block2(x1)
        _p1 = F.interpolate(derived["dec.p2"], size=x1.shape[2:], mode="bilinear", align_corners=True) + ch1
        checks.append(("p2->block1.in", float((_p1 - caps["dec.block1.in"][:, : _p1.shape[1]]).abs().max())))
        checks.append(("p1_out vs preds[-1]",
                       float((caps["dec.p1_out.logits"] - preds[-1].detach()).abs().max())))
    caps.update(derived)

    # ---- save ----
    files = {}
    for name, t in caps.items():
        arr = np.ascontiguousarray(t.numpy().astype("<f4", copy=False))
        p = outdir / (name.replace(".", "_") + ".npy")
        np.save(p, arr)
        files[name] = {"file": p.name, "saved_shape": list(arr.shape),
                       "raw_shape": list(raw_shapes.get(name, t.shape)),
                       "note": notes.get(name, ""), "bytes": p.stat().st_size}

    order = [n for n in caps]
    lines = [f"# {tag} intermediate activations (float32 little-endian .npy, no pickle)",
             f"# input {tuple(x.shape)}; hooks on the PyTorch reference model; "
             f"{len(caps)} tensors", "",
             "%-28s %-24s %-24s %s" % ("name", "saved shape", "raw module shape", "note")]
    for n in order:
        f = files[n]
        lines.append("%-28s %-24s %-24s %s" % (n, tuple(f["saved_shape"]),
                                               tuple(f["raw_shape"]), f["note"]))
    lines += ["", "# derivation checks (max abs diff, must be 0.0):"]
    for k, v in checks:
        lines.append(f"#   {k}: {v:.3e}")
    (outdir / "shapes.txt").write_text("\n".join(lines) + "\n")

    (outdir / "trace_manifest.json").write_text(json.dumps({
        "tag": tag,
        "input_shape": list(x.shape),
        "dtype": "float32",
        "layout_note": ("All tensors are NCHW except "
                        "bb.layers.0.blocks.{0,1} (B,H,W,C) and "
                        "bb.layers.0.blocks.1.attn (B_, N, C)"),
        "tensors": files,
        "checks": dict(checks),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
    }, indent=2) + "\n")

    print(f"[{tag}] saved {len(caps)} tensors to {outdir}")
    for k, v in checks:
        print(f"  check {k}: max|diff| = {v:.3e}")
    return files, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--name", type=str, default="rand512")
    ap.add_argument("--out", type=str, default=str(WS / "golden" / "trace"))
    args = ap.parse_args()

    model, threads = ref_infer.build_model()
    x = ref_infer.make_random(args.seed, args.size)
    print(f"[{args.name}] input {tuple(x.shape)} dtype={x.dtype} threads={threads}")
    trace(model, x, Path(args.out), args.name)


if __name__ == "__main__":
    main()
