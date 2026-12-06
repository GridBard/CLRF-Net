# Dataset files

PEMS04 and CHIBike raw data and their existing time, index and scaler caches were copied from D:/code/CLRF-Net-revision/datasets. Both datasets passed loading and training-batch checks. The other four datasets have not been added.

Expected layout:

    datasets/PEMS03/PEMS03.npz
    datasets/PEMS04/PEMS04.npz
    datasets/PEMS08/PEMS08.npz
    datasets/NYCTaxi/NYCTaxi.grid
    datasets/CHIBike/CHIBike.grid
    datasets/T-Drive/T-Drive.grid

The sensor NPZ files must contain a data array with shape [time, nodes, channels]. Regional .grid files use CSV format and require time, row_id, column_id, inflow and outflow columns. Preserve the node grouping and chronological ordering expected by the original loader.

Node counts are read from the actual data. When time and index_scaler caches are missing, the loader generates them. Evaluating a historical checkpoint also requires its corresponding raw data, indices, scaler and checkpoint contract.

Copied raw data and cache files are preserved without translation or numerical modification.
