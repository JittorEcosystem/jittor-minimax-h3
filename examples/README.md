# 示例

- `serve.py`：打印一次 `vllm-omni serve` 的完整命令行（由 `serve_argv` 生成）。
- `client.py`：提交一次请求、轮询、把 mp4 写到 `out.mp4`。

```bash
python examples/serve.py /models/MiniMax-H3 --num-gpus 4 --tensor-parallel-size 4
python examples/client.py http://127.0.0.1:18091 /models/MiniMax-H3
```

两个脚本本身不需要显卡；它们驱动的是已经跑起来的服务，或在没有服务时给出服务器错误。
