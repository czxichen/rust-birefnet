# birefnet-mlx

**BiRefNet 人像抠图（Portrait Matting）在 Apple Silicon 上的原生 Rust + Apple MLX 推理引擎**

基于纯 **Rust** 与 **Apple MLX**（通过 `mlx-c` C API 直接驱动 Apple GPU Metal 流水线），运行时不依赖 Python、PyTorch、ONNX 或 CoreML。项目包含核心推理库 `birefnet-mlx`、命令行工具 `birefnet`，以及基于 GPUI 的 macOS 桌面应用 `BiRefNet Studio`（`ui/`）。

针对 [`ZhengPeng7/BiRefNet-portrait`](https://huggingface.co/ZhengPeng7/BiRefNet-portrait) 深度优化：全链路 Channels-Last (NHWC) FP16（支持 FP32 与 W8A16 8-bit 量化）、加载期 BatchNorm 折叠、相对位置偏置静态展开、运行时 JIT 编译 Metal 内核、与 PyTorch `align_corners=True` 对齐的双线性插值，以及复刻 Pillow `Resample.c` 的 Q22 定点预处理流水线。

---

## 推理模式概览

> **参考测试平台**：Apple M6（12 核 GPU / 24 GB 统一内存），macOS 27.2，MLX 0.32.4，Rust 1.88+，batch=1。

| 模式 | 分辨率 | 延迟 | 帧率 | 独立显存 | vs PyTorch IoU | 适用场景 |
|---|---|---|---|---|---|---|
| **Standard** | 1024×1024 | 619 ms | 1.6 FPS | 1.48 GB | 99.9992% (MAE 1.0e-5) | 高精度人像、发丝细节质检 |
| **Fast** | 1024×1024 | 515 ms | 1.9 FPS | 1.48 GB | 99.8080% (MAE 8.8e-4) | 单图快速处理（跳过半分辨率辅助分支） |
| **Balanced** | 1024×1024 | 455 ms | 2.2 FPS | 1.48 GB | 99.8326% (MAE 6.9e-4) | **推荐单图模式**（Fast + Stage 2 13 块） |
| **Turbo** | 1024×1024 | 423 ms | 2.4 FPS | 1.48 GB | 99.7471% (MAE 1.2e-3) | 高吞吐单图（Fast + Stage 2 11 块） |
| **Turbo (9:16)** | 576×1024 | 236 ms | 4.2 FPS | 1.31 GB | 99.5318% (MAE 1.8e-3) | 竖屏人像拍照与封面处理 |
| **Video Stream** | 1024×1024 | 275 ms | 3.6 FPS | 1.48 GB | 99.0960% (MAE 2.9e-3) | 连续高清视频抠像（时序深层特征复用） |
| **Video Stream (9:16)** | 576×1024 | 155 ms | 6.4 FPS | 1.35 GB | 99.0245% (MAE 3.2e-3) | 竖屏视频流实时人像分离 |
| **FP32** | 1024×1024 | 981 ms | 1.0 FPS | 3.90 GB | 100.0000% (MAE 1.1e-8) | 数值对齐验证 |

* **预处理与后处理**：端到端约 5.3 ms（Pillow `Resample.c` Q22 定点算法，与 `torchvision` 逐像素对齐）。
* **零堆分配流式接口**：`segment_*_into` 与 `StreamSession` 复用预处理 LUT 与目标缓冲区，支持原地写入 RGBA / BGRA / 灰度图。

---

## 快速开始

### 1. 准备环境与构建

```bash
# 下载预编译 libmlx.dylib 与 mlx.metallib 到 .native/mlx（无需 Xcode）
./scripts/fetch_mlx.sh

# 编译 Release 二进制
cargo build --release
```

### 2. 命令行使用

```bash
# 标准全精度抠图（输出原图尺寸 RGBA 透明图与灰度蒙版）
./target/release/birefnet \
    --model /path/to/BiRefNet-portrait \
    --input portrait.jpg \
    --output cutout.png \
    --mask mask.png

# 均衡模式
./target/release/birefnet \
    --model /path/to/BiRefNet-portrait \
    --input portrait.jpg \
    --output cutout.png \
    --balanced

# 9:16 竖屏极速模式
./target/release/birefnet \
    --model /path/to/BiRefNet-portrait \
    --input portrait.jpg \
    --output cutout.png \
    --size 576x1024 \
    --turbo

# 连续流时序特征复用基准测试（每 5 帧刷新一次 Keyframe）
./target/release/birefnet \
    --model /path/to/BiRefNet-portrait \
    --input frame.jpg \
    --stream 5 \
    --bench 10
```

### 3. 打包分发

```bash
./scripts/bundle.sh
# 生成便携目录 dist/（含 birefnet、libmlx.dylib 与 mlx.metallib）
./dist/birefnet --model /path/to/BiRefNet-portrait --input photo.jpg --output cutout.png
```

---

## 桌面应用（BiRefNet Studio）

`ui/` 是基于 GPUI 的 macOS 原生桌面应用，支持摄像头实时抠像、图片/视频/图片序列处理、拍照导出 PNG 与视频录制导出 MOV（H.264）。

```bash
# 本地开发运行
cd ui && cargo run --release --offline

# 打包为带相机权限声明的 .app
./scripts/bundle-ui.sh
open "dist/BiRefNet Studio.app"
```

### 主要功能

* **输入来源**：macOS 摄像头（AVFoundation 实时采集）或本地图片 / 视频 / 图片序列目录。
* **模式与预设**：拍照（冻结抠像并导出 PNG）与视频实时预览；支持**标准 / 快速 / 均衡 / 极速**预设、推理分辨率（512 / 768 / 1024）、画面长边限制（原始 / 1920 / 1280）及 8-bit 量化开关。
* **本地视频/序列缓存回放**：首遍逐帧完整推理并将结果按 960 长边、JPEG q80 缓存（上限 256 MB），完成后自动切换为低占用的循环回放；支持随时点击「重新处理视频」清空缓存重跑。
* **录制与导出**：录制期间仅缓存原始帧（JPEG q88）以避免掉帧；导出时按当前预设编码 `MOV / H.264`（可选黑/白/绿背景），并支持使用标准预设高精度重导出 `*_hq.mov`。
* **权限说明**：首次使用摄像头需在「系统设置 → 隐私与安全性 → 相机」中授权，建议使用 `scripts/bundle-ui.sh` 打包后的 `.app` 运行。

### 环境变量预填与端到端测试

支持通过环境变量预设启动参数：
`BIREFNET_MODEL_DIR`、`BIREFNET_MODE=photo|video`、`BIREFNET_INPUT=camera|file`、`BIREFNET_MEDIA=/path/to/file`、`BIREFNET_PRESET=standard|fast|balanced|turbo`、`BIREFNET_SIZE=512`、`BIREFNET_MAX_SIZE=1920`、`BIREFNET_Q8=1`、`BIREFNET_AUTOSTART=1`。

```bash
cd ui
BIREFNET_MODEL_DIR=/path/to/BiRefNet-portrait \
BIREFNET_TEST_IMAGE=/path/to/portrait.jpg \
  cargo test --offline --test engine_file_source -- --nocapture
```

---

## Rust API

### 单张图像抠图

```rust
use birefnet_mlx::{Options, Segmenter};

fn main() -> birefnet_mlx::Result<()> {
    let mut seg = Segmenter::load("/path/to/BiRefNet-portrait", Options::default())?;

    let img = image::open("portrait.jpg")
        .map_err(birefnet_mlx::Error::Image)?
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);

    let (_model_mask, full_mask, stats) = seg.segment_rgb(img.as_raw(), w, h)?;
    println!("Inference: {:.1} ms, Peak GPU Memory: {:.1} MB", stats.inference_ms, stats.peak_memory_mb);

    let rgba = full_mask.composite_rgba(img.as_raw());
    image::save_buffer("cutout.png", &rgba, w as u32, h as u32, image::ColorType::Rgba8)
        .map_err(birefnet_mlx::Error::Image)?;
    Ok(())
}
```

### 预设与自定义分辨率

```rust
use birefnet_mlx::{Options, Segmenter};

// 均衡模式
let seg = Segmenter::load(
    "/path/to/BiRefNet-portrait",
    Options::default().with_balanced(true),
)?;

// 9:16 极速模式 + 8-bit 量化
let seg = Segmenter::load(
    "/path/to/BiRefNet-portrait",
    Options::default()
        .with_resolution(576, 1024)
        .with_turbo(true)
        .with_quantize_8bit(true),
)?;
```

### 零堆分配流式推理

```rust
use birefnet_mlx::{Options, Segmenter};

fn process_stream(frames: &[Vec<u8>], width: usize, height: usize) -> birefnet_mlx::Result<()> {
    let mut seg = Segmenter::load(
        "/path/to/BiRefNet-portrait",
        Options::default().with_fast(true),
    )?;
    let mut session = seg.new_stream_session(5);
    let mut out_rgba = vec![0u8; width * height * 4];

    for frame_rgb in frames {
        let _stats = seg.segment_stream_into_rgba(&mut session, frame_rgb, width, height, &mut out_rgba)?;
        // 消费 out_rgba
    }
    Ok(())
}
```

流式原地写入接口：
* `segment_stream_rgb_into`：写入原图分辨率 `f32` 概率蒙版
* `segment_stream_into_rgba`：寄存器融合重采样并合成 RGBA
* `segment_stream_into_bgra`：寄存器融合重采样并合成 BGRA（macOS / GPUI 原生像素序）
* `segment_stream_into_gray8`：寄存器融合重采样并量化为 8-bit 灰度蒙版

`Segmenter` 实现了 `Send`，可在主线程加载后安全移交至工作线程。

---

## 命令行参数一览

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model <DIR>` | *(必选)* | 包含 `model.safetensors` 的模型目录 |
| `--input <FILE>` (`-i`) | *(必选)* | 输入图像路径（PNG / JPEG / WebP / BMP / TIFF） |
| `--output <FILE>` (`-o`) | — | 输出原图分辨率 RGBA PNG 透明抠图 |
| `--mask <FILE>` | — | 输出原图分辨率 8-bit 灰度蒙版 PNG |
| `--mask-model <FILE>` | — | 输出模型推理分辨率的原始灰度蒙版 PNG |
| `--size <N\|WxH>` | `1024` | 推理分辨率（正方形或矩形，宽高须为 32 的正倍数） |
| `--fast` | `false` | 快速模式：混合浅层多尺度 + 16 个 Stage 2 块 |
| `--balanced` | `false` | 均衡模式：混合浅层多尺度 + 13 个 Stage 2 块 |
| `--turbo` | `false` | 极速模式：混合浅层多尺度 + 11 个 Stage 2 块 |
| `--stage2-blocks <N>` | `18` | 手动指定 Swin Stage 2 计算块数（`1..=18`） |
| `--stream <N>` | — | 流式模式：时序深层特征复用，每 `N` 帧刷新一次 Keyframe |
| `--q8` | `false` | 将 Swin Stage 2/3 线性层量化为 8-bit 仿射权重（W8A16） |
| `--dtype <f16\|f32>` | `f16` | 计算精度 |
| `--chunk <N>` | `0` | 注意力窗口分块大小（`0` 为关闭） |
| `--mem-limit <MB>` | — | MLX 软内存上限 |
| `--cache-limit <MB>` | — | MLX 缓冲区缓存上限 |
| `--tail-bands <N>` | `4` | 解码器全分辨率尾部条带分块数（`1` 为关闭） |
| `--bench <N>` | `1` | 预热后重复推理 `N` 次并报告耗时统计 |
| `--json` | `false` | 输出 JSON 格式结果 |

---

## 项目结构

```text
Birefnet/
├── src/
│   ├── lib.rs              # 公共 API（Segmenter、StreamSession、Options、Mask）
│   ├── preprocess.rs       # Pillow Q22 定点 Resize、归一化与原位插值合成
│   ├── safetensors.rs      # 零拷贝 SafeTensors 内存映射解析
│   ├── bin/birefnet.rs     # CLI 工具
│   ├── mlx/                # Apple MLX C API 绑定与安全封装
│   ├── model/              # BiRefNet 网络、Swin、Decoder、DeformConv 与 Metal JIT 内核
│   └── util/npy.rs         # NPY 读写（测试与数值校验）
├── ui/                     # BiRefNet Studio（GPUI 桌面应用）
│   ├── Info.plist          # macOS .app 元数据与相机权限
│   ├── src/                # 界面、推理引擎、帧源管理与 AVFoundation FFI
│   └── tests/              # H.264 MOV 编码与引擎端到端测试
├── tests/
│   ├── unit.rs             # 单元测试
│   └── parity.rs           # PyTorch 数值对齐测试
├── examples/
│   ├── bench.rs            # 基准测试
│   ├── eval_precision_speed.rs # 全模式精度与速度评测
│   ├── parity.rs           # 逐层数值对齐诊断
│   └── smoke.rs            # 烟雾测试
└── scripts/
    ├── fetch_mlx.sh        # 下载预编译 MLX 运行库
    ├── bundle.sh           # 打包 CLI 分发目录
    └── bundle-ui.sh        # 打包 BiRefNet Studio.app
```

---

## 测试与检查

```bash
# 核心库单元测试与数值对齐测试
cargo test --test unit
cargo test --test parity

# 代码检查
cargo clippy --all-targets

# 桌面端检查与视频编码测试
cd ui && cargo clippy --all-targets --offline && cargo test --offline --test encoder_mov

# 全模式精度与速度评测（需本地模型与测试图像）
cargo run --release --example eval_precision_speed
```

---

## 许可证

本项目采用 [MIT 许可证](LICENSE)。BiRefNet 模型架构与权重遵循原项目 [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) 的开源协议。
