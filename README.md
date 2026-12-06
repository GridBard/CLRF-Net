# CLRF-Net

Structured Cross-Layer Low-Rank Fusion for Spatio-Temporal Traffic Forecasting.

Repository: https://github.com/GridBard/CLRF-Net

Full architecture: input encoding and temporal/spatial embeddings -> TCN -> adaptive proxy spatial interaction and shared CLRF -> external skip connection -> latest-slice Soft-MoE -> direct multi-horizon Delta prediction.

## Installation and execution

Python 3.10 is recommended. The locally checked environment uses PyTorch 2.3.1+cu121 and NumPy 1.26.4. Dependencies are listed in requirements.txt and requirements-tested.txt. Choose a PyTorch build compatible with your machine. Training saves logs, checkpoints and results locally.

    pip install -r requirements.txt
    python main.py

The default is one training, validation and test run on PEMS04 with seed 42. There is no multi-seed loop or aggregation across seeds.

    python main.py --dataset chibike --seed 42
    python main.py --dataset pems03 --seed 123 --gpu 0
    python main.py --device cpu
    python main.py --check-data

Dataset names are case-insensitive. Six configurations are provided: PEMS03, PEMS04 and PEMS08 use 12 input and 12 output steps; NYCTaxi, CHIBike and T-Drive use 6 input and 6 output steps. See datasets/README.md for input files. The absolute path to main.py can also be used from another working directory.

## Project structure and outputs

- main.py: the single entry point for one training, validation and test run.
- models/CLRFNet.py: the Full CLRF-Net model.
- configurations/: six dataset-specific configurations.
- utils/: data loading, losses and evaluation metrics.

Each experiment writes to EXP_experiments/CLRFNet/<dataset>/<experiment>/:

- metrics.json: the selected seed's MAE, RMSE, MAPE in percent and horizon-wise results.
- metrics.csv: one row containing the selected seed's metrics.
- best.pth and its contract.json: the best-validation checkpoint and its configuration contract.
- Training logs and effective configuration files.
- Prediction NPZ files when --save_output 1 is specified.

There is no global multi-seed summary table. Horizon averaging and regional-channel averaging retain the original evaluation conventions.

## Computational behavior and validation

The active forward computation is preserved: every spatial block output is fused with its incoming representation through shared CLRF. It does not use the first-block bypass of the former forward1 implementation. State-dictionary parameter names and shapes are unchanged. Before and after the code cleanup, all six configurations produced exactly matching outputs and gradients under the same weights and inputs.

The original partitioning, standardization, evaluation masks and losses are retained. The effective proxy bounds remain 4--16. The unused proxy_max key in the former training configuration was removed because it was not passed to the model. CUDA memory-statistics calls are guarded by the selected device type.

Dataset files, checkpoints and experiment outputs are excluded from version control. Place the required data in datasets/ as described in datasets/README.md. Synthetic forward/backward and end-to-end training/evaluation checks were completed during code preparation; these checks do not establish accuracy on the real datasets.

The original JSON metadata specifies 266 nodes for NYCTaxi and 300 for T-Drive, whereas the manuscript metadata lists 75 and 1024. These values were not silently changed. The entry point uses the node count from the loaded data. Match the intended data versions before comparing results.
