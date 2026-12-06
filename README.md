# CLRF-Net

Structured Cross-Layer Low-Rank Fusion for Spatio-Temporal Traffic Forecasting.

[Repository](https://github.com/GridBard/CLRF-Net)

## Installation

Use Python 3.10. The tested environment uses PyTorch 2.3.1+cu121 and NumPy 1.26.4. Select a PyTorch build compatible with your hardware.

```bash
pip install -r requirements.txt
```

Place the dataset files in `datasets/` following [the data format and directory layout](datasets/README.md).

## Run

```bash
python main.py
```

The default run trains, validates, and tests on PEMS04 with seed 42.

```bash
python main.py --dataset chibike --seed 42
python main.py --dataset pems03 --seed 123 --gpu 0
python main.py --device cpu
python main.py --check-data
```

Dataset names are case-insensitive. Use `--check-data` to check that the selected input file exists.

## Configuration

Dataset settings are defined in `configurations/<dataset>.json`:

| Dataset | Input / forecast steps | Spatial stages | Evaluation mask |
| --- | --- | --- | --- |
| PEMS03 | 12 / 12 | 2 | 0 |
| PEMS04 | 12 / 12 | 2 | 0 |
| PEMS08 | 12 / 12 | 1 | 0 |
| NYCTaxi | 6 / 6 | 3 | 10 |
| CHIBike | 6 / 6 | 3 | 5 |
| T-Drive | 6 / 6 | 3 | 10 |

All six configurations use batch size **16**, 100 epochs, AdamW, learning rate 0.001, weight decay 0.0001, and cosine scheduling with five warm-up epochs. The regression loss is Huber with a fixed threshold of **2** and equal weighting across forecast horizons.

Early stopping is disabled by default. Enable it with `--early_stop true`; its patience is controlled by `early_stop_step`. PEMS08 defaults to `cuda:1`; use `--gpu 0` on a single-GPU machine.

| Configuration section | Contents |
| --- | --- |
| `data_config` | Dataset, sequence lengths, calendar slots, channels, and chronological split ratios. |
| `model_config` | Feature widths, spatial stages, temporal kernel, dropout, activations, bottleneck ratio, expert routing, and diagnostic output. |
| `training_config` | Device, batch size, optimizer settings, epochs, early stopping, learning-rate schedule, loss, and evaluation mask. |

Explicit command-line arguments override JSON settings. `--gpu` takes precedence over `--device`. Node counts are inferred from the data; Z-score statistics are fitted on the training portion.

An evaluation mask of 0 excludes zero targets. A positive mask also excludes targets below that threshold from MAE, RMSE, and MAPE.

## Model

The model combines input and temporal/spatial embeddings, temporal convolution, adaptive proxy spatial interaction, shared CLRF, an external skip connection, latest-slice Soft-MoE, and direct multi-horizon Delta prediction.

Spatial stages have separate parameters, while the same CLRF module is applied at every stage, including the first. Proxy interaction uses single-head attention with 4--16 proxy slots. The CLRF bottleneck ratio is 0.25, and expert hidden layers have four times the model width. See `models/CLRFNet.py` for the implementation.

Predictions are restored to physical units as:

```text
prediction = latest_observation + scaler_std * model_output
```

## Project structure and outputs

- `main.py`: training, validation, and testing entry point.
- `models/CLRFNet.py`: model implementation.
- `configurations/`: dataset configurations.
- `utils/`: data loading, losses, and metrics.

Each run saves files to `EXP_experiments/CLRFNet/<dataset>/<experiment>/`:

- `metrics.json` and `metrics.csv`: test metrics, including horizon-wise results in JSON; MAPE is reported as a percentage.
- `best.pth`: checkpoint with the lowest validation loss.
- `best.pth.contract.json`: model, scaler, data-index, and source-code checks used when loading the checkpoint.
- Training logs and effective configuration files.
- Prediction NPZ files when `--save_output 1` is enabled.

Overall metrics average across forecast horizons and, for two-channel regional datasets, across inflow and outflow channels. Dataset files, checkpoints, and experiment outputs are excluded from version control.
