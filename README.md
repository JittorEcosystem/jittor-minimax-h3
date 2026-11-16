# Jittor MiniMax-H3

[English](README.en.md) · [使用文档](docs/index.md)

用**未改动的 vLLM-Omni** 与**未改动的 MiniMax-H3 权重**提供文生视频与音频服务：Jittor 的
compat 层顶替 PyTorch，vLLM-Omni 从它自己的 checkout 原样导入。运行记录来自 8×H100-96GB
与 Ascend 910B3 双卡，数字与口径见[测速](docs/benchmarks.md)。

## 版本与状态

| 组件 | 配套版本 |
| --- | --- |
| 本包 | `2.0.0.dev1` |
| Jittor core | `2.0.2` / `0a23c2410`（本地集成提交） |
| jittor-compat | `2.0.2` / `0a23c2410`（本地集成提交） |
| vLLM-Omni | `v0.29.0rc1-58-g446c2b54` / `446c2b547` |
| vLLM | `0.29.0` / `98dff2a81` |
| 权重 | `MiniMaxAI/MiniMax-H3`，按 `--task-type` 分别下载 |

验收以[支持范围](docs/support.md)与[验证状态](docs/validation.md)中绑定当前源码的记录为准。

Jittor 必须带**跨线程 compute-stream 交接**（`backend_compute_stream_acquire` /
`backend_compute_stream_release`）。没有它 VAE 解码会静默产出噪声，原因与修复见
[开发](docs/development.md)。

## 开始使用

1. 按[快速开始](docs/quickstart.md)准备 vLLM-Omni checkout、权重与 flash-attention 桥。
2. 用 `h3.serve_argv(...)` 与 `h3.build_environment(...)` 起服务，参数与环境变量见同一页。
3. 用 `h3.client.run(...)` 提交请求；测速口径见[测速](docs/benchmarks.md)。

## 文档

| 我要做什么 | 入口 |
| --- | --- |
| 安装并跑通服务 | [快速开始](docs/quickstart.md)（环境、服务、调用、`ref2va`） |
| 查询某个任务或芯片是否支持 | [支持范围](docs/support.md) |
| 查看选定的 pin 与执行证据 | [验证状态](docs/validation.md) |
| 运行测试、查看当前验收 | [测试](docs/testing.md) |
| 比较延迟、查看实测数字 | [测速](docs/benchmarks.md) |
| 升级适配或维护本仓 | [开发](docs/development.md) |
| 用浏览器或命令行生成、把 5 s 续成 10 s | [交互界面与长视频](docs/studio.md) |

## 仓库结构

```text
jittor_minimax_h3/  MiniMax-H3 专属集成（pin、launcher 参数、客户端协议）
tests/              adapter 自身测试
examples/           最小可运行示例
support/            支持声明、场景模板与运行记录
tools/              宿主测试、支持页生成与打包检查
docs/               面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。本仓维护
集成代码和该库专属测试，原始日志、缓存、模型权重与上游 checkout 不进入本仓库。

[许可证](LICENSE.txt) · [官方 MiniMax-H3](https://github.com/MiniMaxAI/MiniMax-H3)
