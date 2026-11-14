# 测速

口径：同一请求、同一提示词、同一 seed，预热后取稳态；机器负载波动 2–4 倍，只有同一窗口的
背靠背配对有意义。每张表注明机器，历史数字保留其原框架与硬件身份。

## 图模式与对比口径（Ascend 910B3）

两套栈都设 `enforce_eager=True`，但 Jittor 默认开启内部的 `auto_graph_replay`（对反复调用的
最外层 module 捕获 device graph），native 侧没有等价行为。所以分别给出：

| 配置 | 暖请求 |
| --- | --- |
| jittor 默认（graph replay 开 + VAE patch 并行） | **10.4–11.0 s** |
| jittor 默认，关 VAE patch 并行 | 11.4 s |
| jittor 关闭 replay + VAE patch 并行（同模式） | 11.3–11.9 s |
| jittor 关闭 replay（`MM_AUTO_REPLAY=0`） | 14.2 s（decode 7.3–8.4 s） |
| native eager（本仓对比所用的配置） | 11.5–12.1 s（音频打桩，计入约 +0.3–0.8 s） |
| native 请求图模式（`enforce_eager=False`） | 31–33 s（该栈上 ACL graph capture 告警并退化） |

- **同模式（都 eager）**：jittor 11.3–11.9 s（含音频解码）对 native 11.5–12.1 s（音频打桩、
  计入约 +0.3–0.8 s），jittor 略快。
- **各自最优可用配置**：jittor 10.4–11.0 s，明显快于 native 的 11.5–12.1 s。这里两份收益
  叠加：Jittor 内部的 graph replay（约 2.6–3.0 s，集中在 VAE 解码）和 910B 上的
  PromptFlashAttention V3 分派（见下节）。
- native 的图模式在这个栈上不可用，所以它的“最优配置”就是 eager。

### 910B 上的 SDPA 分派

jittor 的 `scaled_dot_product_attention` 在 910B 上此前统一走 `FlashAttentionScoreV2`；
新增的 PFA V3 分支（`task/acl-pfa-full`）对 non-causal、fp16、无 mask 的方形 batch 走
`aclnnPromptFlashAttentionV3`。实测 `[1, 32, 1797, 64]`：**2.5 ms → 0.3–1.1 ms**，
与 softmax 参考的 maxdiff 1.2e-4（fp16 噪声内），整条 pipeline 输出不变（音频 bit-identical、
图像 2/255 于 2.4e-7 像素）。

下文保留默认配置的配对数字。

## Ascend 910B3（2026-11-13）

双卡 TP2、`t2va`、256x448、107 帧（24 fps）、2 步、含音频解码，暖请求：

| 运行 | jittor | torch_npu（音频打桩） |
| --- | --- | --- |
| 窗口 1 | 11.54 / **10.96** / 11.42 s | 11.89 / 11.77 / 11.53 s |
| 窗口 2 | **11.22 / 11.61 s** | 12.06 / 11.89 s |
| 窗口 3（5、6 卡空闲，host load 12–14） | 10.95 / **10.44** s | 11.72 / 11.45 s |

窗口 3 是同窗口背靠背配对：jittor 快 8.6–11.7%，且 jittor 侧开着音频解码。

### 分辨率扫描（2026-11-14）

同一请求、2 步、107 帧、TP2；每档跑一组同窗口背靠背（REPEAT=3），原生侧音频打桩。
384 和 512 的 jittor 侧关闭 VAE tiling（与开 tiling 的输出逐字节相同，省 1–2 s）。
当天 host load 在 20–230 之间波动，只有同窗口的配对可比。

| 分辨率 | jittor 默认 | jittor 关闭 replay（同模式） | torch_npu eager |
| --- | --- | --- | --- |
| 192×320 | 10.37 / 10.49 s | 11.30 / 11.88 s | 10.96 / 11.00 s |
| 256×448 | 10.14 / 11.18 s | 12.26 / 12.63 s | 11.67 / 11.73 s |
| 384×640 | 14.38 / 16.33 s | 20.12 / 20.30 s | 16.29 / 16.47 s |
| 512×896 | 25.43 / 28.12 s | 34.80 / 35.45 s | 27.98 / 28.02 s |

- 默认配置下 jittor 在每一档都不慢于 native；同模式下每一档都慢，且差距随分辨率
  增大——graph replay 的收益集中在越来越大的 VAE 解码上（512 时 decode 13.7 s、
  diffuse 10.5 s、encode 0.7 s）。
- 512×896 此前跑不起来：`full_qk` mask 展开为 `bool[1,28,14720,14720]`（5.7 GiB）
  加 24 GiB workspace，报 207001。改为按模型已发布的 `valid_kv_length` 切片 K/V 后，
  mask 不再构造。

- jittor 侧包含音频解码；torch_npu 侧因 CANN 9.0 的 `SetPrecisionMode`（500001）问题只能给
  音频解码打桩，算上它只会更慢。
- 进程内第一个请求 50–57 s（kernel 编译），不属于稳态数字。
- 这次运行用的是 Jittor `0a23c2410` 加上已合并的 #18142–#18144、#18149（异步拷贝原语）和仍开放
  的 #18150（PFA 分派）；要从公开提交复现 10.4 s，需要 #18150 合入。

## 8×H100-96GB（早期记录）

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

shim 在 DiT 上与 torch 持平、文本编码器更快、两个 VAE 落后；任意形状的第一次运行要付 JIT
编译代价（约 2.7x），不是速度数字。这些是早期记录，当前 Ascend 表现见上一节。
