# Lightning 训练开关

`LitPotentialBase`、`LitLinearMtp`、`LitNep`、`LitNNMtp`（别名 `LitNnmtp`）都接受以下构造参数。三个默认值均为 `False`。

| 参数 | 开启后的行为 |
|---|---|
| `use_tt` | 训练、验证和测试调用模型的 CUDA TT 损失。需要相应的 TT 动态库。 |
| `use_cuda_graph` | 在 Lightning 训练步骤里用 CUDA Graph 重放当前批次的 TT 损失和均值梯度。需要 `use_tt=True`。 |
| `fused_optimizer` | 设置 PyTorch AdamW 的 `fused=True`，独立于前两个开关。关闭时保留 PyTorch 原有的 AdamW 默认实现。 |

```python
from ai2pot.models import LitLinearMtp

lit = LitLinearMtp(
    type_map=[32, 51, 52], mtp_level=18, fit_virial=True,
    use_tt=True, use_cuda_graph=True, fused_optimizer=False,
)
# 继续使用 trainer.fit(lit, datamodule=...)。
```

Lightning 保留原数据加载、梯度累积、EMA 梯度裁剪、学习率预热与余弦退火、优化器更新、日志和 checkpoint。验证与测试执行普通前向。无需调用手写循环的 graph.step()。以上参数适用于 Python 类，外部 AI2Pot-cli 需自行传入这些参数。

图模式支持单张 GPU、原生单位、无 ghost、所有模型参数可训练的批次。保持模型配置和存储固定。可以使用普通 DataLoader，也可以使用 [GPU 常驻数据](extxyz-usett.md)。批次会复制到固定地址，最多保留两种形状的图，适合完整批和尾批。频繁变化的形状会触发重复捕获。图本身不写入 checkpoint，重新 fit 时按需捕获。旧 checkpoint 缺失的开关使用默认值。

要隔离 TT 算子的数值影响，保持数据、初始化、批序和调度相同，先只切换 use_tt，再分别打开另外两个开关。
