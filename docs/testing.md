# 测试

主机契约不需要 Jittor、PyTorch、显卡或网络：

```bash
python tools/run_host_tests.py
python tools/support_matrix.py --check
python tools/upstream_inventory.py
python -m build --outdir dist && python tools/check_package.py dist
```

| 文件 | 钉住的事 |
| --- | --- |
| `tests/test_pins.py` | `compatibility.json` 与 `pins.py` 一致；三处 commit 是完整 SHA；每个 `task_type` 有分区说明 |
| `tests/test_environment.py` | 环境映射；单卡不设动态 NCCL 引导，多卡才设；flash-attn 变量按记录设置 |
| `tests/test_launcher.py` | `serve_argv` 与记录中的参数集逐项一致；三种非法组合被拒绝；命令行可安全引用 |
| `tests/test_client.py` | 创建 → 轮询 → 下载协议（可注入 HTTP 层）；失败任务抛出服务器原因；超时是错误而非静默成功 |
| `tests/test_boundary.py` | 导入本包不引入 jittor / torch / requests |

真正跑服务、跑 `ref2va`、测速度都需要设备与权重，结论记在
[验证状态](validation.md)，不在单测里冒充。

## 验证边界

- **已验证（本 checkout）**：launcher 的参数集、环境变量、客户端协议、pin 一致性，见上表。
- **已验证（依赖链）**：`jittor-flash-attn` 的 `flash_attn_func` 在本树同一提交上跑通（4090、
  bf16、head_dim 64），数值与稳态耗时见该仓库 README。
- **已验证（Ascend 910B3）**：双卡 TP2 的 `t2va` 请求（256x448、107 帧、2 步、含音频解码），
  记录见 [support/cases/serve-ascend-tp2-t2va.json](../support/cases/serve-ascend-tp2-t2va.json)
  与[测速](benchmarks.md)。
- **未验证（本机做不到）**：CUDA 侧的真实服务（TP1/TP4）、`ref2va`，以及早期 8×H100 的端到端
  数字——它们来自记录中的那台机器。
