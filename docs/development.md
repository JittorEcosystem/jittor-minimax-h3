# 开发

- 改 pin：同时改 `compatibility.json` 与 `jittor_minimax_h3/pins.py`，再跑
  `tools/run_host_tests.py`。
- 改启动参数：`launcher.serve_argv` 是唯一来源；文档里的命令行必须与它一致，
  `tests/test_launcher.py` 逐项对照。
- 支持页与验证页由 `tools/support_matrix.py` 生成（`--check` 报过期），任务顺序只在
  `support/tasks.json` 里维护。
- 新增一条设备结论：先真跑，再把命令、GPU 数、框架 commit 与结果写进验证页；没有
  执行的组合不进入准入。
