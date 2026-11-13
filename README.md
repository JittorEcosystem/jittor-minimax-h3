# Jittor MiniMax-H3

[English](README.en.md) · [使用文档](docs/index.md)

用**未改动的 vLLM-Omni** 和**未改动的 MiniMax-H3 权重**做文生视频与音频服务：
Jittor 的 compat 层顶替 PyTorch，vLLM-Omni 从它自己的 checkout 原样导入。

下文数字都来自真实运行，不是推算：早期单机数字在一台 8×H100-96GB（CUDA 12.9、驱动 535、
Python 3.12）上记录；2026-11-13 起增加了 Ascend 910B3（双卡 TP2）的记录，见文末。

## 版本与状态

| 组件 | 配套版本 |
| --- | --- |
| 本包 | `2.0.0.dev1` |
| Jittor core | `2.0.2` / `0a23c2410`（本地集成提交） |
| jittor-compat | `2.0.2` / `0a23c2410`（本地集成提交） |
| vLLM-Omni | `v0.29.0rc1-58-g446c2b54`（commit `446c2b547`） |
| vLLM | `0.29.0`（commit `98dff2a81`） |
| 权重 | `MiniMaxAI/MiniMax-H3`，按 `--task-type` 分别下载 |

当前验收以[支持范围](docs/support.md)和[验证状态](docs/validation.md)中绑定当前源码的记录为准；历史数字（8×H100）保留原框架与硬件身份，2026-11-13 起增加了 Ascend 910B3 的记录。

Jittor 必须新到带**跨线程 compute-stream 交接**（`backend_compute_stream_acquire` /
`backend_compute_stream_release`，`src/runtime/backend_streams.cc`）。没有它这套栈解码出
噪声：VAE 解码在一个 Python 线程构建、在另一个线程取回，修复前大约三分之二的请求得到
全 NaN 或垃圾画面，而**失败是静默的**——服务器返回 200，任务 `error=None`，mp4 是噪声。

- 主机契约（pin、环境、启动参数、客户端协议）：已验证，见 [`docs/testing.md`](docs/testing.md)。
- 设备侧：**Ascend 910B3 双卡 TP2 已记录**（2026-11-13，见文末实测与
  [`docs/validation.md`](docs/validation.md)）；CUDA 侧本 checkout 未验证，需要 pin 住的
  vLLM-Omni、权重和 1–8 张 H100。

## 开始使用

1. 按[快速开始](docs/quickstart.md)准备 vLLM-Omni checkout、权重和 flash-attention 桥。
2. 用 `h3.serve_argv(...)` 与 `h3.build_environment(...)` 起服务（见下方[安装与启动](#安装与启动)）。
3. 用[客户端协议](#请求)提交请求；测速口径见[实测](#实测单机)与[Ascend 实测](#实测ascend-910b32026-11-13)。

## 在能跑起来之前要准备什么

这个仓库只驱动一个**已经在跑**的服务；把服务跑起来还需要：

| 需要 | 说明 |
| --- | --- |
| vLLM-Omni checkout | 上表 pin 的 commit，通过 `PYTHONPATH` 导入，不编它的 CUDA 扩展 |
| MiniMax-H3 权重 | 按 `--task-type` 分别下载，每份约 135 GB |
| 显卡 | 记录的运行是 8×H100-96GB；单卡至少要放得下编码器 + DiT + float32 VAE（约 95 GB），24 GB 的消费卡跑不了 |
| flash-attention 桥 | `--diffusion-attention-backend FLASH_ATTN` 由 [jittor-flash-attn](https://github.com/JittorEcosystem/jittor-flash-attn) 提供；**它首次使用要用 nvcc 编译官方 kernel**（数分钟起），镜像构建阶段跑它的 `tools/prewarm.py` 预热 |

冷启动就绪约 260–330 s，取决于权重是否已在本地、以及 flash-attention 的缓存是否已预热。

## 验证边界

- **已验证（本 checkout）**：launcher 的参数集、环境变量、客户端协议、pin 一致性，见
  [`docs/testing.md`](docs/testing.md)。
- **已验证（依赖链）**：`jittor-flash-attn` 的 `flash_attn_func` 在本树同一提交上跑通
  （4090、bf16、head_dim 64），数值与稳态耗时见该仓库 README。
- **已验证（Ascend 910B3）**：双卡 TP2 的 `t2va` 请求（256x448、107 帧、2 步、含音频解码），
  记录见下节与 [`support/cases/serve-ascend-tp2-t2va.json`](support/cases/serve-ascend-tp2-t2va.json)。
- **未验证（本机做不到）**：CUDA 侧的真实服务（TP1/TP4）、`ref2va`，以及上面表中的端到端数字——
  它们来自记录中的 8×H100 运行。

## 安装与启动

```bash
pip install pybind11
git clone https://github.com/vllm-project/vllm-omni && git -C vllm-omni checkout 446c2b54
pip install -e /path/to/jittor-minimax-h3
```

```python
import jittor_minimax_h3 as h3

argv = h3.serve_argv("/models/MiniMax-H3", num_gpus=4, tensor_parallel_size=4)
print(h3.serve_command(argv))
```

`serve_argv` 给出的就是记录中那次运行的完整参数集，并对三种用不了的情况直接拒绝：
未知 `task_type`、`tensor_parallel_size` 不能整除 `num_gpus`、以及**单卡却没有
text-encoder offload**（单卡下编码器 + DiT + float32 VAE 放不下）。

环境变量同样由 `h3.build_environment(...)` 生成，多条只在多卡时出现（动态 NCCL 引导）。

## 请求

服务器的形状是"创建任务 → 轮询状态 → 单独下载字节"，内联 base64 的客户端会在任务其实
成功时写出空文件：

```python
import jittor_minimax_h3 as h3

state, mp4 = h3.client.run("http://127.0.0.1:18091", form)
open("out.mp4", "wb").write(mp4)
```

## 实测（单机）

同一请求、同一提示词、同一 seed：

| 请求 | TP1 | TP4 |
| --- | --- | --- |
| 512x512，5 s，50 步 | 255.6 s | 156 s |
| 1024x768，10 s，50 步 | 67.65 s/步 | 18.7 s/步 |

与同脚本、同请求的真 PyTorch 对比（512x512、124 帧、6 步、各自单卡、预热后）：

| 阶段 | jittor | torch | 比值 |
| --- | --- | --- | --- |
| DiT | 25.92 | 23.35 | 1.11x |
| 文本编码器 | 3.77 | 10.18 | **0.37x** |
| 视频 VAE | 15.69 | 6.79 | 2.31x |
| 音频 VAE | 5.64 | 0.28 | 20.1x |
| **端到端** | **92.34** | **75.94** | **1.22x** |

shim 在 DiT 上与 torch 持平、文本编码器更快、两个 VAE 落后；任意形状的第一次运行要付
JIT 编译代价（约 2.7x），不是速度数字。


## 实测（Ascend 910B3，2026-11-13）

双卡 TP2、`t2va`、256x448、107 帧（24 fps）、2 步、含音频解码，暖请求：

| 运行 | jittor | torch_npu（音频打桩） |
| --- | --- | --- |
| 窗口 1 | 11.54 / **10.96** / 11.42 s | 11.89 / 11.77 / 11.53 s |
| 窗口 2 | **11.22 / 11.61 s** | 12.06 / 11.89 s |

- jittor 侧包含音频解码；torch_npu 侧因 CANN 9.0 的 `SetPrecisionMode`（500001）问题
  只能给音频解码打桩，算上它只会更慢。
- 进程内第一个请求 50–57 s（kernel 编译），不属于稳态数字。
- 机器负载波动 2–4 倍，只有同窗口背靠背配对有意义。
- 这次运行用的是 Jittor `0a23c2410` 加上已合并的 #18142–#18144 与仍开放的 #18149
  （异步拷贝原语）；要从公开提交复现，需要 #18149 合入。

## 文档

| 我要做什么 | 入口 |
| --- | --- |
| 安装并跑通服务 | [快速开始](docs/quickstart.md)（服务、调用、`ref2va` 参考图） |
| 查询某个任务或芯片是否支持 | [支持范围](docs/support.md) |
| 查看选定的 pin 与执行证据 | [验证状态](docs/validation.md) |
| 运行测试、查看当前验收 | [测试](docs/testing.md) |
| 升级适配或维护本仓 | [开发](docs/development.md) |

## 仓库结构

```text
jittor_minimax_h3/  MiniMax-H3 专属集成（pin、launcher 参数、客户端协议）
tests/              adapter 自身测试
examples/           最小可运行示例
support/            支持声明、场景模板与运行记录
tools/              宿主测试、支持页生成与打包检查
docs/               面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。本仓维护集成代码和该库专属测试，原始日志、缓存、模型权重和上游 checkout 不进入本仓库。

[许可证](LICENSE.txt) · [官方 MiniMax-H3](https://github.com/MiniMaxAI/MiniMax-H3)
