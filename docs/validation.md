# 验证状态

本 checkout 的主机契约见 `docs/testing.md`；设备侧结论需要真实执行才能填写。

| id | 任务 | 状态 |
| --- | --- | --- |
| `unit-tests` | 主机契约（pin / 环境 / 启动参数 / 客户端协议） | 已验证 |
| `serve-ascend-tp2-t2va` | Ascend 910B3 双卡 TP2 `t2va` 请求（256x448、107 帧、2 步，含音频） | 已验证 |
| `serve-tp4-fl2va` | 4 卡 `fl2va` 服务与一次 512x512 请求 | 未验证 |
| `serve-tp1-offload` | 单卡 + text-encoder offload | 未验证 |
| `ref2va` | `ref2va` 参考图请求（需要 Ref2VA 分区） | 未验证 |
