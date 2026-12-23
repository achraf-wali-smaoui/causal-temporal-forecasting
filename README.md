# Causal temporal forecasting

An independently written example of one-step forecasting with a causal convolutional network, an LSTM and a persistence baseline. Chronological target ranges prevent a window from including its target; normalization is fitted on training data only.

```text
training prefix → fit normalization → causal windows → model
later targets ─────────────────────→ held-out evaluation
```

Install with `python -m pip install .`. Run `python examples/train.py` and `python -m unittest discover -s tests`. The synthetic experiment compares mean absolute errors in the original units. Its result is not evidence of performance on real data.

The TCN uses two left-padded convolutions. Prefix-invariance tests cover the encoder; they cannot establish that upstream data were available at decision time. The LSTM initializes its hidden state afresh for each call.

Reference: [Bai, Kolter and Koltun, 2018](https://arxiv.org/abs/1803.01271).
