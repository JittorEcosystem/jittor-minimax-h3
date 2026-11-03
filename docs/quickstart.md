# 快速开始

## 环境

```bash
export use_cuda=1
export CUDA_VISIBLE_DEVICES=4,5,6,7
export PYTHONPATH=/path/to/vllm-omni${PYTHONPATH:+:$PYTHONPATH}
export JITTOR_TORCH_SKIP_EXT_BUILD=1          # 用 vLLM-Omni checkout，不编它的 CUDA 扩展
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export JITTOR_FLASH_ATTN_JITTOR_SRC=/path/to/flash-attention
export JITTOR_FLASH_ATTN_JITTOR_REQUIRED=1    # 构建失败即报错，不静默退回
export JITTOR_FLASH_ATTN_HEAD_DIMS=64,128
export JITTOR_FLASH_ATTN_DTYPES=bf16,fp16
export JITTOR_FLASH_ATTN_CAST_FLOAT32=bf16
export JITTOR_TORCH_DISTRIBUTED_AUTO_INIT=1   # 多卡才需要
```

这些都可以由 `jittor_minimax_h3.build_environment(...)` 生成，避免三处手抄。

## 服务

```bash
vllm-omni serve /path/to/MiniMax-H3 \
  --omni --host 0.0.0.0 --port 18091 \
  --trust-remote-code --task-type fl2va \
  --num-gpus 4 --tensor-parallel-size 4 \
  --usp 1 --ring 1 --cfg-parallel-size 1 \
  --text-encoder-tp-size 1 \
  --vae-patch-parallel-size 1 --vae-parallel-mode tile --vae-use-tiling \
  --max-model-len 8192 \
  --diffusion-attention-backend FLASH_ATTN \
  --enforce-eager \
  --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}'
```

冷启动就绪约 260–330 s。单卡把 `--num-gpus` / `--tensor-parallel-size` 都设 1，
并让 `CUDA_VISIBLE_DEVICES` 只点名一张卡；**单卡必须保留 text-encoder offload**，
否则 51.5 GB 的编码器加 DiT 加 float32 VAE 放不进 95 GB。

同一份参数由 `jittor_minimax_h3.serve_argv(...)` 给出（含上述三种非法组合的拒绝）。

## 调用

服务器的响应带元数据和 `file_name`，字节走另一个端点：

```python
import requests, time

form = {"model": "/path/to/MiniMax-H3", "prompt": "…", "width": "512", "height": "512",
        "fps": "24", "seconds": "5", "num_inference_steps": "50", "seed": "0",
        "extra_params": '{"task":"t2va","duration":5.0,"aspect_ratio":"1:1","flow_shift":12.0,"audio_flow_shift":3.0}'}
base = "http://127.0.0.1:18091"
job = requests.post(base + "/v1/videos", data=form, timeout=180).json()["id"]
while True:
    state = requests.get("%s/v1/videos/%s" % (base, job), timeout=30).json()
    if state["status"] in ("completed", "failed"):
        break
    time.sleep(15)
mp4 = requests.get("%s/v1/videos/%s/content" % (base, job), timeout=300).content
```

`jittor_minimax_h3.client.run(...)` 就是这段，只是把 HTTP 层做成可注入的，便于主机测试。

## 参考图 / 参考视频 / 参考音频（`ref2va`）

`--task-type` 决定**启动时**加载哪一份权重分区，不是每请求切换：用 `fl2va` 起的服务
没有 `Ref2VA` 权重，接不了参考请求。两份分区各约 135 GB。

```bash
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/*" --local-dir "$MODEL"
```

参考素材放在 `input_references` 字段（每张图一次），**提示词必须点名它们**，
标签从 1 开始、按类型编号：`<Picture i>`、`<Video k>`、`<Audio j>`。

```bash
curl -X POST http://127.0.0.1:18091/v1/videos \
  --form-string 'prompt=<Picture 1> and <Picture 2> rotating slowly' \
  -F "input_references=@ref1.png;type=image/png" \
  -F "input_references=@ref2.png;type=image/png" \
  --form-string 'width=384' --form-string 'height=384' \
  --form-string 'num_frames=61'
```

**提示词用 `--form-string`，不要用 `-F`**：curl 的 `-F` 把以 `<` 开头的值当成"从文件读"，
和 `@` 一样，于是 `<Picture 1> ...` 会去打开一个叫 `Picture 1> ...` 的文件，报
`curl: (26) Failed to open/read local data from file/application`——既不提示词也不提标签。

## 常见陷阱

- **画面正常不代表跑过。** ComfyUI 按图哈希缓存节点输出，重发同一工作流会返回成功且不写文件；换 seed 强制真跑。
- **状态成功不代表画面正确。** 修复前损坏的运行也报 `completed`/`error=None`；看像素：相邻像素平均差约为健康值的 10 倍、标准差减半，是损坏的特征。
- **杀掉服务器不能释放显存。** worker rank 是 `multiprocessing.spawn` 的子进程，命令行里没有 `vllm-omni serve`，`pkill` 匹配不到，会继续占几十 GB。
- **端口安静不等于端口空闲。** 服务以 `0.0.0.0`、`reuse_port=False` 绑定，残留 socket 在 `/proc/net/tcp6`。
