# Causal temporal forecasting

Forecast the next value in a series using only earlier observations. The package provides a temporal convolutional network (TCN), an LSTM, and helpers for building chronological training and evaluation windows.

```text
training prefix → fit normalization → causal windows → model
later targets ─────────────────────→ held-out evaluation
```

From the repository root, with Python 3.10 or newer:

```sh
python -m pip install .
python examples/train.py
python -m unittest discover -s tests
```

The example fits the scaler and TCN on the first 300 samples of a noisy sine wave, then evaluates the next 120 targets against persistence (predict the last observed value). In one CPU run, held-out mean absolute error was 0.1114 for the TCN and 0.1116 for persistence. The LSTM is available as an alternative, but the example does not benchmark it. This near tie on synthetic data does not establish an advantage on real series.

The TCN uses two left-padded convolutions. Each evaluation window can use earlier observed values, including those in the evaluation period, but never its own target. The prefix test checks that changing later inputs cannot affect earlier convolution outputs; it does not check upstream data availability. The LSTM starts with fresh hidden state on each call.

Reference: [Bai, Kolter and Koltun, 2018](https://arxiv.org/abs/1803.01271).
