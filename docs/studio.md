# 交互界面与长视频

仓库自带一个轻量页面，把 `vllm-omni serve` 暴露的 `/v1/videos` 协议包成"填提示词、点生成"：
`examples/studio/`。它不引入新依赖（HTTP 用标准库，视频拼接用 PyAV），也不改变服务端。

## 两部分

- `examples/studio/server.py`：无依赖的页面服务 + 转发。浏览器只和它通信，它把请求换算成
  视频 API 的表单，避免跨域，并在需要时串接多段生成。
- `examples/studio/index.html`：单页界面（提示词、宽高、总时长、单段上限、fps、步数、种子）。

## 长视频（例如 5 s → 10 s）

一次请求受模型单段长度限制。`jittor_minimax_h3/extend.py` 的做法是：

1. 第一段用 `t2va`（文本生成视频+音频）；
2. 取这一段的最后一帧，作为下一段 `fl2va` 的首帧参考（视频 API 的 `input_reference` 上传）；
3. 依次生成并按 `fps` 重新编码拼接，音轨一起拼接。

分段计划由 `plan_segments()` 决定：整段优先，尾段不足 0.5 s 时并入前一段，避免为两帧视频
再付一次生成成本。

模型要求**单段时长在 4–15 秒之间**；`plan_segments()` 按这个边界规划，尾段过短时会摊回其他段，而不是生成一个非法片段。


## 用法

先按 `docs/quickstart.md` 起服务，然后：

```bash
# 页面（浏览器打开 http://127.0.0.1:8080）
python examples/studio/server.py --base http://127.0.0.1:18091 --port 8080

# 命令行直接生成 10 秒
python examples/extend.py "a red fox walking through snow at dusk" \
    --seconds 10 --segment-seconds 5 --width 512 --height 512 --out fox.mp4
```

`examples/extend.py` 与页面走同一条路径；没有服务时两者都会给出服务器错误，而不是静默失败。

## 已知边界

- 分段交接是"上一段最后一帧"，不是潜空间续接；镜头运动跨度大时接缝处会有一次重新起势。
- 拼接会重新编码，画质取决于编码器；音频按第一段的采样率与声道数对齐。
- 页面串行执行任务；同时提交多个会排队（每段生成本身是串行的）。

关键帧交接还有尺寸约束：服务要求条件图像每边在 **256–5760 像素**之间，所以分段生成的宽高不能低于 256。
