import os
import torch
import numpy as np
import threading
import multiprocessing as mp
import pandas as pd
from datetime import datetime
file_root_path = './datasets'
file_path_dict = {'PEMS04': f'{file_root_path}/PEMS04/PEMS04.npz', 'PEMS08': f'{file_root_path}/PEMS08/PEMS08.npz', 'PEMS03': f'{file_root_path}/PEMS03/PEMS03.npz', 'CHIBike': f'{file_root_path}/CHIBike/CHIBike.grid', 'T-Drive': f'{file_root_path}/T-Drive/T-Drive.grid', 'NYCTaxi': f'{file_root_path}/NYCTaxi/NYCTaxi.grid'}
meta_info_dict = {'PEMS03': ['2018-09-01 00:00:00', '5m'], 'PEMS04': ['2018-01-01 00:00:00', '5m'], 'PEMS08': ['2016-07-01 00:00:00', '5m'], 'CHIBike': ['2020-07-01 00:00:00', '30m'], 'NYCTaxi': ['2014-01-01 00:00:00', '30m'], 'T-Drive': ['2015-02-01 00:00:00', '1h']}

class DataLoader_time(object):

    def __init__(self, data, time_data, idx, seq_len, horizon, bs, logger, pad_last_sample=False, scaler=None):
        if pad_last_sample:
            num_padding = (bs - len(idx) % bs) % bs
            idx_padding = np.repeat(idx[-1:], num_padding, axis=0)
            idx = np.concatenate([idx, idx_padding], axis=0)
        self.data = data
        self.time_data = time_data
        self.idx = idx
        self.size = len(idx)
        self.bs = bs
        self.num_batch = int(self.size // self.bs)
        self.scaler = scaler
        self.current_ind = 0
        logger.info('Sample num: ' + str(self.idx.shape[0]) + ', Batch num: ' + str(self.num_batch))
        self.x_offsets = np.arange(-(seq_len - 1), 1, 1)
        self.y_offsets = np.arange(1, horizon + 1, 1)
        self.seq_len = seq_len
        self.horizon = horizon

    def shuffle(self):
        perm = np.random.permutation(self.size)
        idx = self.idx[perm]
        self.idx = idx

    def write_to_shared_array(self, x, y, x_time_data, y_time_data, idx_ind, start_idx, end_idx):
        for i in range(start_idx, end_idx):
            x[i] = self.data[idx_ind[i] + self.x_offsets, :, :]
            if self.scaler is not None:
                x[i] = self.scaler.transform(x[i])
            y[i] = self.data[idx_ind[i] + self.y_offsets, :, :]
            x_time_data[i] = self.time_data[idx_ind[i] + self.x_offsets, :]
            y_time_data[i] = self.time_data[idx_ind[i] + self.y_offsets, :]

    def get_iterator(self):
        self.current_ind = 0

        def _wrapper():
            while self.current_ind < self.num_batch:
                start_ind = self.bs * self.current_ind
                end_ind = min(self.size, self.bs * (self.current_ind + 1))
                idx_ind = self.idx[start_ind:end_ind, ...]
                x_shape = (len(idx_ind), self.seq_len, self.data.shape[1], self.data.shape[-1])
                x_shared = mp.RawArray('f', int(np.prod(x_shape)))
                x = np.frombuffer(x_shared, dtype='f').reshape(x_shape)
                y_shape = (len(idx_ind), self.horizon, self.data.shape[1], self.data.shape[-1])
                y_shared = mp.RawArray('f', int(np.prod(y_shape)))
                y = np.frombuffer(y_shared, dtype='f').reshape(y_shape)
                x_time_data_shape = (len(idx_ind), self.seq_len, 2)
                x_time_data_shared = mp.RawArray('f', int(np.prod(x_time_data_shape)))
                x_time_data = np.frombuffer(x_time_data_shared, dtype='f').reshape(x_time_data_shape)
                y_time_data_shape = (len(idx_ind), self.seq_len, 2)
                y_time_data_shared = mp.RawArray('f', int(np.prod(y_time_data_shape)))
                y_time_data = np.frombuffer(y_time_data_shared, dtype='f').reshape(y_time_data_shape)
                array_size = len(idx_ind)
                num_threads = len(idx_ind) // 1
                chunk_size = array_size // num_threads
                threads = []
                for i in range(num_threads):
                    start_index = i * chunk_size
                    end_index = start_index + chunk_size if i < num_threads - 1 else array_size
                    thread = threading.Thread(target=self.write_to_shared_array, args=(x, y, x_time_data, y_time_data, idx_ind, start_index, end_index))
                    thread.start()
                    threads.append(thread)
                for thread in threads:
                    thread.join()
                yield ([x, x_time_data], [y, y_time_data])
                self.current_ind += 1
        return _wrapper()

class StandardScaler:

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def _stats_like(self, data):
        if torch.is_tensor(data):
            return (torch.as_tensor(self.mean, device=data.device, dtype=data.dtype), torch.as_tensor(self.std, device=data.device, dtype=data.dtype))
        return (self.mean, self.std)

    def transform(self, data):
        mean, std = self._stats_like(data)
        return (data - mean) / std

    def inverse_delta(self, data):
        """Restore increments without adding the observation mean."""
        _, std = self._stats_like(data)
        return data * std

    def inverse_transform(self, data):
        mean, std = self._stats_like(data)
        return data * std + mean

def load_grid(filename):
    gridfile = pd.read_csv(filename)
    df = gridfile[['inflow', 'outflow']]
    max_row_id = gridfile['row_id'].max()
    max_col_id = gridfile['column_id'].max()
    num_nodes = (max_row_id + 1) * (max_col_id + 1)
    timesolts = list(gridfile['time'][:int(gridfile.shape[0] / num_nodes)])
    len_time = len(timesolts)
    data = []
    for i in range(0, df.shape[0], len_time):
        data.append(df[i:i + len_time].values)
    data = np.array(data, dtype=float)
    return data.swapaxes(0, 1)

def load_raw_data(raw_data_path):
    df_time = None
    if raw_data_path.endswith('npz'):
        data = np.load(raw_data_path)['data']
    elif raw_data_path.endswith('grid'):
        data = load_grid(raw_data_path)
    else:
        raise ValueError(f'Unsupported data format: {raw_data_path}')
    return (data, df_time)

def impute_non_finite_data(data, train_ratio, logger, chunk_size=512):
    """Fill NaN/Inf values with per-node means computed from training data only.

    The CA archive contains missing sensor readings.  Computing a global
    z-score directly from those values makes both scaler parameters NaN and
    poisons every model input.  This implementation works in time chunks so
    that the 8600-node CA array does not require another full-size mask.
    """
    data = np.asarray(data)
    if not np.issubdtype(data.dtype, np.floating):
        data = data.astype(np.float32)
    elif not data.flags.writeable:
        data = data.copy()
    if data.ndim != 3:
        raise ValueError(f'Expected data shaped [T, N, C], got {data.shape}')
    train_end = min(data.shape[0], max(1, round(data.shape[0] * train_ratio)))
    feature_shape = data.shape[1:]
    value_sum = np.zeros(feature_shape, dtype=np.float64)
    value_count = np.zeros(feature_shape, dtype=np.int64)
    non_finite_count = 0
    for start in range(0, train_end, chunk_size):
        chunk = data[start:min(start + chunk_size, train_end)]
        finite = np.isfinite(chunk)
        non_finite_count += int(finite.size - finite.sum())
        value_sum += np.where(finite, chunk, 0.0).sum(axis=0, dtype=np.float64)
        value_count += finite.sum(axis=0, dtype=np.int64)
    node_mean = np.divide(value_sum, value_count, out=np.zeros_like(value_sum), where=value_count > 0)
    replaced_count = 0
    for start in range(0, data.shape[0], chunk_size):
        chunk = data[start:min(start + chunk_size, data.shape[0])]
        bad_positions = np.where(~np.isfinite(chunk))
        count = len(bad_positions[0])
        if count:
            chunk[bad_positions] = node_mean[bad_positions[1], bad_positions[2]]
            replaced_count += count
    if replaced_count:
        logger.warning('Raw data contained %d NaN/Inf values (%d in training split); filled them with per-node training means.', replaced_count, non_finite_count)
    if not all((np.isfinite(data[start:min(start + chunk_size, data.shape[0])]).all() for start in range(0, data.shape[0], chunk_size))):
        raise ValueError('Non-finite values remain after data imputation')
    return data

def generate_datetime_series(start_datetime_str, interval_str, n, col_name='date'):
    start_datetime = datetime.strptime(start_datetime_str, '%Y-%m-%d %H:%M:%S')
    interval = pd.to_timedelta(interval_str)
    date_time_series = [start_datetime + i * interval for i in range(n)]
    df = pd.DataFrame({col_name: date_time_series})
    return df

def generate_time_features(df_time, freq):
    time_ind = (df_time['date'].values - df_time['date'].values.astype('datetime64[D]')) / pd.to_timedelta(freq)
    t_of_d = time_ind.reshape([time_ind.shape[0], 1])
    dow = df_time.date.apply(lambda row: row.dayofweek, 1)
    d_of_w = dow.values.reshape([dow.shape[0], 1])
    return np.concatenate([t_of_d, d_of_w], axis=-1).astype(np.int64)

def create_dataset_files(args, data, df_time):
    output_dir = f'{args.cache_data_path}/{args.dataset_name}'
    dataset_name = args.dataset_name
    input_length = args.input_length
    predict_length = args.predict_length
    train_ratio = args.train_ratio
    test_ratio = args.test_ratio
    os.makedirs(output_dir, exist_ok=True)
    start_time_str, freq = meta_info_dict[dataset_name]
    if df_time is None:
        df_time = generate_datetime_series(start_time_str, freq, data.shape[0], 'date')
    print(f'data.shape: {data.shape}')
    print(f'df_time.shape:{df_time.shape}')
    time_data = generate_time_features(df_time, freq)
    print(f'time_data.shape: {time_data.shape}')
    x_offsets = np.arange(-(input_length - 1), 1, 1)
    y_offsets = np.arange(1, predict_length + 1, 1)
    print('x_offsets:', x_offsets)
    print('y_offsets:', y_offsets)
    total_length, num_nodes, _ = data.shape
    min_t = abs(min(x_offsets))
    max_t = abs(total_length - abs(max(y_offsets)))
    idx = np.arange(min_t, max_t, 1)
    num_samples = len(idx)
    split_line1 = round(num_samples * train_ratio)
    split_line2 = round(num_samples * (1 - test_ratio))
    idx_train = idx[:split_line1]
    idx_val = idx[split_line1:split_line2]
    idx_test = idx[split_line2:]
    x_train = data[:idx_val[0] - input_length, :, 0]
    x_train_mean = np.nanmean(x_train)
    x_train_std = np.nanstd(x_train)
    if not np.isfinite(x_train_mean):
        raise ValueError(f'Invalid scaler mean: {x_train_mean}')
    if not np.isfinite(x_train_std) or x_train_std < 1e-06:
        raise ValueError(f'Invalid scaler std: {x_train_std}')
    with open(os.path.join(output_dir, f'{dataset_name}_{input_length}_{predict_length}_description.txt'), mode='w') as f:
        f.write('data.shape=' + str(data.shape) + '\n')
        f.write('time_data.shape=' + str(time_data.shape) + '\n')
        f.write('idx.shape=' + str(idx.shape) + '\n')
        f.write('idx_train.shape=' + str(idx_train.shape) + '\n')
        f.write('idx_val.shape=' + str(idx_val.shape) + '\n')
        f.write('idx_test.shape=' + str(idx_test.shape) + '\n\n')
        f.write('idx:' + str(split_line1) + ' ' + str(idx_val[0] - input_length) + '\n')
        f.write('idx_train:' + str(idx_train[0]) + ' ' + str(idx_train[-1]) + '\n')
        f.write('idx_val:' + str(idx_val[0]) + ' ' + str(idx_val[-1]) + '\n')
        f.write('idx_test:' + str(idx_test[0]) + ' ' + str(idx_test[-1]) + '\n')
        f.write('mean=' + str(x_train_mean) + ', std=' + str(x_train_std) + '\n')
    print('description file has been generated!')
    np.savez_compressed(f'{output_dir}/{dataset_name}_time.npz', time=time_data)
    np.savez_compressed(f'{output_dir}/{dataset_name}_{input_length}to{predict_length}_index_scaler.npz', idx_train=idx_train, idx_val=idx_val, idx_test=idx_test, scaler_mean=x_train_mean, scaler_std=x_train_std)
    print('Data files has been generated:')
    print(f'- {output_dir}/{dataset_name}_time.npz: {time_data.shape}')
    print(f'- {output_dir}/{dataset_name}_index_scaler.npz: train{len(idx_train)}, valid{len(idx_val)}, test{len(idx_test)}, mean={x_train_mean:2f},std={x_train_std:2f}')
    return (time_data, idx_train, idx_val, idx_test, x_train_mean, x_train_std)

def load_dataset(args, logger):
    raw_data_path = file_path_dict[args.dataset_name]
    time_path = f'datasets/{args.dataset_name}/{args.dataset_name}_time.npz'
    index_path = f'datasets/{args.dataset_name}/{args.dataset_name}_{args.input_length}to{args.predict_length}_index_scaler.npz'
    logger.info(f'loading raw data of {args.dataset_name}...')
    data, df_time = load_raw_data(raw_data_path)
    if data.ndim == 2:
        data = np.expand_dims(data, axis=-1)
    data = data[..., :args.in_dim]
    data = impute_non_finite_data(data, args.train_ratio, logger)
    logger.info(f'Data shape:{data.shape}')
    if not (os.path.exists(time_path) and os.path.exists(index_path)):
        logger.info('creating cache files....')
        time_data, idx_train, idx_val, idx_test, scaler_mean, scaler_std = create_dataset_files(args, data, df_time)
    else:
        logger.info('loading cache files....')
        time_data = np.load(time_path)['time']
        index_scaler = np.load(index_path)
        idx_train = index_scaler['idx_train']
        idx_val = index_scaler['idx_val']
        idx_test = index_scaler['idx_test']
        scaler_mean = index_scaler['scaler_mean']
        scaler_std = index_scaler['scaler_std']
    logger.info(f'Time Data shape: {time_data.shape}')
    num_nodes = data.shape[1]
    scaler = StandardScaler(mean=scaler_mean, std=scaler_std)
    dataloader = {}
    logger.info('creating train_loader ...')
    dataloader['train_loader'] = DataLoader_time(data, time_data, idx_train, args.input_length, args.predict_length, args.batch_size, logger, scaler=scaler)
    logger.info('creating val_loader ...')
    dataloader['val_loader'] = DataLoader_time(data, time_data, idx_val, args.input_length, args.predict_length, args.batch_size, logger, scaler=scaler)
    logger.info('creating test_loader ...')
    num_test_samples = idx_test.shape[0]
    dataloader['test_loader'] = DataLoader_time(data, time_data, idx_test, args.input_length, args.predict_length, args.batch_size, logger, pad_last_sample=True, scaler=scaler)
    return (dataloader, num_nodes, scaler, num_test_samples)
