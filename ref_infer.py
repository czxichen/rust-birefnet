#!/usr/bin/env python3
"""
ref_infer.py -- PyTorch reference inference for BiRefNet-portrait (CPU, fp32).

Produces the golden arrays a Rust/MLX port can be validated against.

Model snapshot (READ-ONLY):  /Users/jerin/data/model/BiRefNet-portrait
  birefnet.py, BiRefNet_config.py, config.json, model.safetensors (754 tensors, fp32)

How the model is imported:
  birefnet.py does `from .BiRefNet_config import BiRefNetConfig` (relative import),
  so it must be imported as part of a package.  We keep a byte-identical copy of
  both files in  ./refpkg/  (sha256 recorded in golden/README.md) and import
      from refpkg.birefnet import BiRefNet, Config
  with the workspace root on sys.path.  Weights are loaded directly from the
  safetensors file with strict=True (754/754 keys), i.e. no
  transformers/AutoModelForImageSegmentation remote-code path and no network.

Usage:
  .venv-ref/bin/python ref_infer.py --all
  .venv-ref/bin/python ref_infer.py --random 1234 --size 1024 --name rand
  .venv-ref/bin/python ref_infer.py --random 1234 --size 512  --name rand512
  .venv-ref/bin/python ref_infer.py --image golden/photo_src.jpg --name photo
  .venv-ref/bin/python ref_infer.py --meta
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import struct
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parent
MODEL_DIR = Path("/Users/jerin/data/model/BiRefNet-portrait")
WEIGHTS = MODEL_DIR / "model.safetensors"
GOLDEN = WS / "golden"

sys.path.insert(0, str(WS))

import numpy as np  # noqa: E402

# handler.py / ImagePreprocessor preprocessing (resolution (1024, 1024) for Portrait)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def array_stats(a):
    a = np.asarray(a)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean(dtype=np.float64)),
        "sum_abs": float(np.abs(a).sum(dtype=np.float64)),
    }


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def build_model(threads=None):
    import torch

    threads = threads or int(os.environ.get("REF_THREADS", min(12, os.cpu_count() or 1)))
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)

    from refpkg.birefnet import BiRefNet  # noqa: F401  (relative import needs package)
    from safetensors.torch import load_file

    t0 = time.time()
    model = BiRefNet(bb_pretrained=False)  # Config() default: bb='swin_v1_l', no pretrained DL
    t_ctor = time.time() - t0

    t0 = time.time()
    sd = load_file(str(WEIGHTS))
    t_load = time.time() - t0

    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing={missing} unexpected={unexpected}")

    model = model.to(dtype=torch.float32, device="cpu")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    log(
        f"[model] construct={t_ctor:.1f}s load_safetensors={t_load:.1f}s "
        f"keys={len(sd)}/754 strict=True OK torch_threads={threads}"
    )
    return model, threads


def preprocess_image(path, size=(1024, 1024)):
    """Exactly handler.py's ImagePreprocessor: Resize -> ToTensor -> Normalize."""
    import torch  # noqa: F401
    from PIL import Image
    from torchvision import transforms

    tf = transforms.Compose(
        [
            # PIL default interpolation is BILINEAR and antialias=True (torchvision >= 0.17);
            # stated explicitly so the behaviour is pinned.
            transforms.Resize(
                tuple(size),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0).contiguous()
    meta = {"src_path": str(path), "src_size": list(img.size), "src_mode": img.mode,
            "resolution": list(size), "interpolation": "bilinear", "antialias": True,
            "mean": MEAN, "std": STD}
    return x, meta


def make_random(seed, size, dtype=None):
    import torch

    rng = np.random.RandomState(seed)
    arr = rng.randn(1, 3, size, size).astype(np.float32)
    return torch.from_numpy(arr)


# --------------------------------------------------------------------------- #
# forward + capture
# --------------------------------------------------------------------------- #
def forward_capture(model, x):
    """Run model(x) in eval/no_grad and capture the intermediate tensors.

    Hooks (no source patching):
      * squeeze_module -> input (encoder x4 after mul_scl_ipt='cat' + cxt concat)
                          and output (x4 fed to the decoder)
      * decoder        -> its `features` argument [x, x1, x2, x3, x4]

    decoder.forward() in eval mode gets 5 elements (out_ref is only used when
    training) and returns [p1_out]; model.forward returns scaled_preds.
    """
    import torch

    cap = {}

    def squeeze_hook(module, args, kwargs, out):
        cap["x4_enc"] = args[0].detach()
        cap["x4_dec"] = out.detach()

    def decoder_hook(module, args, kwargs, out):
        cap["features"] = [t.detach() for t in args[0]]
        cap["outs"] = [t.detach() for t in out]

    h1 = model.squeeze_module.register_forward_hook(squeeze_hook, with_kwargs=True)
    h2 = model.decoder.register_forward_hook(decoder_hook, with_kwargs=True)
    try:
        t0 = time.perf_counter()
        preds = model(x)
        dt = time.perf_counter() - t0
    finally:
        h1.remove()
        h2.remove()

    p1 = preds[-1]
    assert torch.equal(p1, cap["outs"][-1]), "preds[-1] != decoder p1_out"
    logits = p1[0, 0]
    mask = logits.sigmoid()
    return {
        "preds": preds,
        "p1": p1,
        "logits": logits,
        "mask": mask,
        "x1": cap["features"][1],
        "x2": cap["features"][2],
        "x3": cap["features"][3],
        "x4_enc": cap["x4_enc"],
        "x4_dec": cap["x4_dec"],
        "seconds": dt,
    }


# --------------------------------------------------------------------------- #
# golden writing
# --------------------------------------------------------------------------- #
def save_golden(name, x, model, outdir, timing=False, record=None):
    import torch

    outdir.mkdir(parents=True, exist_ok=True)
    x = x.contiguous()
    x_np = x.numpy().astype(np.float32, copy=False)

    with torch.no_grad():
        r = forward_capture(model, x)

    arrays = {
        "input": x_np,
        "mask": r["mask"].numpy().astype(np.float32, copy=False),
        "logit": r["logits"].numpy().astype(np.float32, copy=False),
        "p1": r["p1"][0, 0].numpy().astype(np.float32, copy=False),
        "squeeze": r["x4_dec"][0].numpy().astype(np.float32, copy=False),
    }
    feats = {
        "x1": r["x1"][0].numpy().astype(np.float32, copy=False),
        "x2": r["x2"][0].numpy().astype(np.float32, copy=False),
        "x3": r["x3"][0].numpy().astype(np.float32, copy=False),
        "x4": r["x4_enc"][0].numpy().astype(np.float32, copy=False),
        "x4_dec": r["x4_dec"][0].numpy().astype(np.float32, copy=False),
    }

    files = {}
    for key, arr in arrays.items():
        p = outdir / f"{key}_{name}.npy"
        np.save(p, arr)
        files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    p = outdir / f"feats_{name}.npz"
    np.savez_compressed(p, **feats)
    files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    log(f"\n[{name}] forward {r['seconds']:.2f}s  input {tuple(x.shape)} float32")
    for key, arr in feats.items():
        s = array_stats(arr)
        log(f"  feats.{key:<6} {tuple(s['shape'])}  dtype={s['dtype']}  "
            f"min={s['min']:.6f} max={s['max']:.6f} mean={s['mean']:.6f} sum_abs={s['sum_abs']:.3f}")
    for key in ("mask", "logit", "p1", "squeeze", "input"):
        s = array_stats(arrays[key])
        log(f"  {key:<8} {tuple(s['shape'])}  dtype={s['dtype']}  "
            f"min={s['min']:.6f} max={s['max']:.6f} mean={s['mean']:.6f} "
            f"sum_abs={s['sum_abs']:.6f}")

    rec = {
        "input": {"shape": list(x_np.shape), "dtype": "float32",
                  "min": float(x_np.min()), "max": float(x_np.max()),
                  "mean": float(x_np.mean(dtype=np.float64)),
                  "sum_abs": float(np.abs(x_np).sum(dtype=np.float64))},
        "mask": array_stats(arrays["mask"]),
        "logit": array_stats(arrays["logit"]),
        "p1": array_stats(arrays["p1"]),
        "squeeze": array_stats(arrays["squeeze"]),
        "feats": {k: array_stats(v) for k, v in feats.items()},
        "files": files,
        "forward_seconds": r["seconds"],
    }

    if timing:
        import torch as _t

        with _t.no_grad():
            model(x)  # warmup
            ts = []
            for _ in range(2):
                t0 = time.perf_counter()
                model(x)
                ts.append(time.perf_counter() - t0)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rec["timing"] = {
            "runs_s": ts,
            "mean_s": sum(ts) / len(ts),
            "min_s": min(ts),
            "peak_rss": peak,
            "peak_rss_note": "ru_maxrss on macOS is bytes; process high-water mark",
            "threads": _t.get_num_threads(),
            "dtype": "float32",
            "device": "cpu",
        }
        log(f"  timing: warmup + 2 runs = {['%.2f' % t for t in ts]} s "
            f"(mean {rec['timing']['mean_s']:.2f}s), peak RSS {peak/1e9:.2f} GB, "
            f"threads={_t.get_num_threads()}")

    if record is not None:
        record[name] = rec
    return rec


# --------------------------------------------------------------------------- #
# metadata
# --------------------------------------------------------------------------- #
def write_weights_meta(out):
    with open(WEIGHTS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
    md = hdr.pop("__metadata__", None)
    meta = {k: {"shape": v["shape"], "dtype": v["dtype"]} for k, v in hdr.items()}
    obj = {
        "source": str(WEIGHTS),
        "source_bytes": WEIGHTS.stat().st_size,
        "source_sha256": sha256_file(WEIGHTS),
        "header_bytes": n,
        "metadata": md,
        "num_tensors": len(meta),
        "dtypes": sorted({v["dtype"] for v in meta.values()}),
        "tensors": dict(sorted(meta.items())),
    }
    p = out / "weights_meta.json"
    p.write_text(json.dumps(obj, indent=2) + "\n")
    log(f"[meta] wrote {p.name}: {len(meta)} tensors, dtypes={obj['dtypes']}")
    return obj


def write_config_effective(out):
    from refpkg.birefnet import Config

    cfg = Config()
    d = {}
    for k, v in vars(cfg).items():
        if k.startswith("_"):
            continue
        try:
            json.dumps(v)
            d[k] = v
        except TypeError:
            d[k] = str(v)
    obj = {
        "source": str(MODEL_DIR / "birefnet.py"),
        "class": "Config (birefnet.py module-level Config, used by BiRefNet.__init__ via self.config = Config())",
        "attributes": dict(sorted(d.items())),
    }
    p = out / "config_effective.json"
    p.write_text(json.dumps(obj, indent=2) + "\n")
    log(f"[meta] wrote {p.name}: {len(d)} attributes")
    return obj


def scan_traces(out):
    """Summarise golden/trace*/ produced by trace_acts.py."""
    found = {}
    for d in sorted(p for p in out.glob("trace*") if p.is_dir()):
        mp = d / "trace_manifest.json"
        if not mp.exists():
            continue
        tm = json.loads(mp.read_text())
        found[d.name] = {
            "dir": str(d),
            "input_shape": tm.get("input_shape"),
            "num_tensors": len(tm.get("tensors", {})),
            "checks": tm.get("checks", {}),
            "shapes_txt": str(d / "shapes.txt"),
            "trace_manifest": str(mp),
        }
    return found


def write_index(out):
    """Deterministic inventory of every file under `out` (bytes + sha256)."""
    entries = {}
    total = 0
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        if p.name in ("files_index.json", "gen.log"):
            continue
        rel = str(p.relative_to(out))
        n = p.stat().st_size
        total += n
        entries[rel] = {"bytes": n, "sha256": sha256_file(p)}
    obj = {"root": str(out), "num_files": len(entries), "total_bytes": total,
           "files": entries}
    p = out / "files_index.json"
    p.write_text(json.dumps(obj, indent=2) + "\n")
    log(f"[index] wrote {p.name}: {len(entries)} files, {total/1e6:.1f} MB")
    return obj


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="rand(1024) + rand512 + photo(1024)")
    ap.add_argument("--random", type=int, metavar="SEED", help="synthesize input from RandomState(seed).randn")
    ap.add_argument("--image", type=str, help="image path; uses handler.py preprocessing")
    ap.add_argument("--size", type=int, default=1024, help="spatial size for --random (default 1024)")
    ap.add_argument("--name", type=str, help="golden array prefix")
    ap.add_argument("--out", type=str, default=str(GOLDEN))
    ap.add_argument("--timing", action="store_true", help="also time 2 forwards after warmup")
    ap.add_argument("--meta", action="store_true", help="(re)write weights_meta.json + config_effective.json")
    ap.add_argument("--index", action="store_true",
                    help="write golden/files_index.json (bytes + sha256 of every golden file)")
    ap.add_argument("--manifest", action="store_true", help="(kept for symmetry; manifest is always updated)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    if args.all:
        jobs = [("rand", "random", dict(seed=1234, size=1024), True),
                ("rand512", "random", dict(seed=1234, size=512), False),
                ("photo", "image", dict(path=str(GOLDEN / "photo_src.jpg")), False)]
    elif args.random is not None:
        if not args.name:
            ap.error("--name is required with --random")
        jobs = [(args.name, "random", dict(seed=args.random, size=args.size), args.timing)]
    elif args.image:
        if not args.name:
            ap.error("--name is required with --image")
        jobs = [(args.name, "image", dict(path=args.image), args.timing)]
    elif args.meta or args.index:
        record = {}
        if args.meta:
            write_weights_meta(out)
            write_config_effective(out)
        if args.index:
            write_index(out)
        return
    else:
        ap.error("nothing to do: pass --all, --random/--image (+ --name), or --meta")

    model, threads = build_model()

    record = {}
    manifest_path = out / "manifest.json"
    old = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text())
        except Exception:
            old = {}

    inputs_meta = {}
    for name, kind, kw, timing in jobs:
        if kind == "random":
            x = make_random(kw["seed"], kw["size"])
            imeta = {"kind": "random", "numpy_RandomState": kw["seed"],
                     "generator": "numpy.random.RandomState(seed).randn(1,3,size,size)",
                     "shape": list(x.shape)}
        else:
            x, imeta = preprocess_image(kw["path"])
            imeta["kind"] = "image"
            if Path(kw["path"]).name == "photo_src.jpg":
                imeta["source_url"] = ("https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d"
                                       "?w=1200&q=85")
                imeta["source_sha256"] = sha256_file(kw["path"])
        inputs_meta[name] = imeta
        save_golden(name, x, model, out, timing=timing, record=record)

    if args.all or args.meta:
        wm = write_weights_meta(out)
        cf = write_config_effective(out)

    # manifest
    merged_inputs = dict(old.get("inputs", {}))
    merged_inputs.update(record)
    merged_spec = dict(old.get("input_spec", {}))
    merged_spec.update(inputs_meta)
    import torch, torchvision, timm, transformers, kornia

    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": {"platform": platform.platform(), "machine": platform.machine(),
                 "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                     "numpy": np.__version__, "timm": timm.__version__,
                     "transformers": transformers.__version__, "kornia": kornia.__version__},
        "settings": {"dtype": "float32", "device": "cpu", "grad": "disabled",
                     "model_eval": True, "torch_threads": threads,
                     "float32_matmul_precision": torch.get_float32_matmul_precision(),
                     "note": "torch.set_grad_enabled(False); model.eval(); BatchNorm uses running stats"},
        "model": {"dir": str(MODEL_DIR), "weights": str(WEIGHTS),
                  "weights_sha256": sha256_file(WEIGHTS),
                  "num_tensors": 754, "load": "state_dict strict=True, 0 missing / 0 unexpected",
                  "import": "refpkg.birefnet.BiRefNet (byte-identical copy of birefnet.py)"},
        "input_spec": merged_spec,
        "inputs": merged_inputs,
    }
    if old.get("weights_meta_summary") and not (args.all or args.meta):
        manifest["weights_meta_summary"] = old["weights_meta_summary"]
    if args.all or args.meta:
        manifest["weights_meta_summary"] = {
            "num_tensors": wm["num_tensors"], "dtypes": wm["dtypes"],
            "header_bytes": wm["header_bytes"],
        }
    manifest["torch_interop_threads"] = torch.get_num_interop_threads()
    manifest["traces"] = scan_traces(out)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"\n[manifest] wrote {manifest_path}")
    write_index(out)


if __name__ == "__main__":
    main()
