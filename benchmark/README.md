# 推理评测

在仓库根目录运行以下命令。前两条只使用 Python 3.10+ 标准库，第三条预览单次短问计划。

```console
python -X utf8 -B benchmark/verify.py
python -X utf8 -B -m unittest discover -s benchmark -p "test_*.py"
python -X utf8 -B benchmark/runner.py
```

[评测方法与复现](../docs/benchmark.md) · [Coding Agent 实战](../docs/coding-agent.md) · [脱敏数据](data/)

[runner.py](runner.py) 仅在显式选择 `send` 时发起请求。完整回归和百万输入的构造还需要本地分词器。测试默认使用合成流与日志，缺少词表时跳过分词器集成测试。
