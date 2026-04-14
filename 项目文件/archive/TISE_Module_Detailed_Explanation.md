# TISE模块详细讲解（对照代码）

## 1. TISE类的完整实现

在 `tise_lstm.py` 中，TISE模块的核心是 `TISE` 类（第28-95行），它完整实现了Time-aware Irregular Sampling Encoding。

### 初始化参数（`__init__` 方法）：
```python
def __init__(self, d_periodic=16, d_decay=8, d_linear=8, d_model=32):
    # Periodic component: learnable frequency and phase
    self.omega = nn.Parameter(torch.randn(d_periodic) * 0.1)
    self.phi = nn.Parameter(torch.zeros(d_periodic))

    # Decay component: learnable decay rates (pre-softplus to ensure positivity)
    init_alphas = torch.linspace(-3, 1, d_decay)
    self.alpha_raw = nn.Parameter(init_alphas)

    # Linear component
    self.linear_w = nn.Parameter(torch.randn(d_linear) * 0.01)
    self.linear_b = nn.Parameter(torch.zeros(d_linear))

    # Projection: fuse three components into d_model dimensions
    self.proj = nn.Sequential(
        nn.Linear(d_periodic + d_decay + d_linear, d_model),
        nn.LayerNorm(d_model),
        nn.GELU(),
    )
```

**对应三个分量**：
- **周期编码**：`self.omega` 和 `self.phi` 是可学习的频率和相位参数
- **衰减编码**：`self.alpha_raw` 是衰减率参数（通过softplus确保正值）
- **线性编码**：`self.linear_w` 和 `self.linear_b` 是权重和偏置

### 2. 前向传播实现三个分量（`forward` 方法）

```python
def forward(self, delta_t):
    dt = delta_t.unsqueeze(-1)  # (B, L, 1)

    # A. Periodic: sin(omega * dt + phi)
    periodic = torch.sin(self.omega * dt + self.phi)  # (B, L, d_p)

    # B. Decay: exp(-softplus(alpha) * dt)
    alpha = nn.functional.softplus(self.alpha_raw)    # strictly positive
    decay = torch.exp(-alpha * dt)                     # (B, L, d_d)

    # C. Linear: W * dt + b
    linear = self.linear_w * dt + self.linear_b        # (B, L, d_l)

    # Fuse all three components
    raw = torch.cat([periodic, decay, linear], dim=-1)
    encoding = self.proj(raw)

    return encoding, decay
```

**详细对应**：
- **周期编码**：`torch.sin(self.omega * dt + self.phi)` - 学习正弦函数捕获时间间隔的周期性模式
- **衰减编码**：`torch.exp(-alpha * dt)` - 指数衰减，时间间隔越大，值越接近0，表示信息越不可靠
- **线性编码**：`self.linear_w * dt + self.linear_b` - 简单的线性变换捕获非周期趋势

### 3. 门控机制实现（`DecayGating` 类）

```python
class DecayGating(nn.Module):
    def __init__(self, d_decay, d_features):
        super().__init__()
        self.gate_proj = nn.Linear(d_decay, d_features)

    def forward(self, x, decay, x_mean):
        gate = torch.sigmoid(self.gate_proj(decay))        # (B, L, F)
        x_gated = gate * x + (1 - gate) * x_mean           # interpolate
        return x_gated
```

**门控机制原理**：
- 从TISE的衰减编码生成门控信号：`gate = torch.sigmoid(self.gate_proj(decay))`
- 门控调制输入特征：`x_gated = gate * x + (1 - gate) * x_mean`
- **物理含义**：
  - 当时间间隔Δt很小（刚刚观测过）：衰减编码≈1，门控gate≈1，信任原始特征
  - 当时间间隔Δt很大（很久没观测）：衰减编码≈0，门控gate≈0，回退到全局均值

### 4. 完整模型整合（`TISE_LSTM` 类）

```python
def forward(self, x_features, delta_t, x_mean):
    # Step 1: TISE encoding
    time_enc, decay = self.tise(delta_t)          # (B,L,d_time), (B,L,d_decay)

    # Step 2: Gate input features using decay
    x_gated = self.decay_gating(x_features, decay, x_mean)  # (B,L,F)

    # Step 3: Concatenate gated features with time encoding
    lstm_input = torch.cat([x_gated, time_enc], dim=-1)      # (B,L,F+d_time)

    # Step 4: LSTM
    lstm_out, _ = self.lstm(lstm_input)
    # ... 后续预测
```

**完整流程**：
1. `time_diff` 不再作为普通特征，而是输入TISE生成时间编码和衰减值
2. 衰减值用于门控调制其他传感器特征（prev_fillrate, prev_battery等）
3. 门控后的特征与时间编码拼接，作为LSTM输入
4. LSTM处理时序依赖，输出预测

### 5. 关键创新点总结

- **不规则采样处理**：传统方法将time_diff作为普通特征，TISE将其转换为丰富的编码
- **多尺度衰减**：多个不同的alpha参数捕获不同时间尺度的衰减模式
- **自适应门控**：根据观测新鲜度动态调整对历史信息的信任程度
- **端到端可学习**：所有参数（频率、衰减率、门控权重）都是可学习的

这个实现完全对应了TISE_DETAILED_DESIGN.md中的理论设计，并在实际代码中得到了高效的PyTorch实现。