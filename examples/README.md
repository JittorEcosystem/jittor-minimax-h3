# 示例

- `serve.py`：打印一次 `vllm-omni serve` 的完整命令行（由 `serve_argv` 生成）。
- `client.py`：提交一次请求、轮询、把 mp4 写到 `out.mp4`。

```bash
python examples/serve.py /models/MiniMax-H3 --num-gpus 4 --tensor-parallel-size 4
python examples/client.py http://127.0.0.1:18091 /models/MiniMax-H3
```

两个脚本本身不需要显卡；它们驱动的是已经跑起来的服务，或在没有服务时给出服务器错误。
- `extend.py`：把一次生成续成更长的视频（默认 5 s 一段，逐段用上一段最后一帧作首帧）。
- `studio/`：浏览器界面，`python examples/studio/server.py --base <服务地址>` 后打开即可。
