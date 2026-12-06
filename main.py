#!/usr/bin/env python
# -*- coding: utf-8 -*-


import torch
import numpy as np
import argparse
import time
import random

import csv

from torch import nn
import torch.optim as optim
from models import CLRFNet

import os
import sys
from functools import partial

import logging
from logging import getLogger
import pickle
import json

from utils import utils, datasets_utils
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)


DATASETS = {name.lower(): name for name in
            ('PEMS03', 'PEMS04', 'PEMS08', 'NYCTaxi', 'CHIBike', 'T-Drive')}

def dataset_name(value):
    try:
        return DATASETS[value.lower()]
    except KeyError:
        raise argparse.ArgumentTypeError('Choose one of: ' + ', '.join(DATASETS.values()))

def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes'):
        return True
    if value.lower() in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('Use true or false')


def load_arguments(argv=None):
    """Merge one dataset configuration with explicit command-line overrides."""
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--dataset', '--dataset_name', dest='dataset_name',
                           type=dataset_name, default='PEMS04')
    bootstrap.add_argument('--config_file')
    selected, _ = bootstrap.parse_known_args(argv)
    config_path = Path(selected.config_file or (selected.dataset_name + '.json'))
    if not config_path.is_absolute():
        local_path = PROJECT_ROOT / config_path
        config_path = local_path if local_path.is_file() else PROJECT_ROOT / 'configurations' / config_path
    if not config_path.is_file():
        bootstrap.error(f'Configuration file not found: {config_path}')
    with config_path.open(encoding='utf-8') as handle:
        config = json.load(handle)
    if set(config) != {'data_config', 'model_config', 'training_config'}:
        bootstrap.error('Expected data_config, model_config, and training_config')
    defaults = {}
    for section, fields in config.items():
        if not isinstance(fields, dict):
            bootstrap.error(f'{section} must be an object')
        if defaults.keys() & fields.keys():
            bootstrap.error(f'Duplicate keys in {section}')
        defaults.update(fields)
    requested = any(token.split('=')[0] in ('--dataset', '--dataset_name') for token in argv)
    if requested and defaults['dataset_name'] != selected.dataset_name:
        bootstrap.error('--dataset and --config_file select different datasets')

    parser = argparse.ArgumentParser(
        description='Train and test CLRF-Net once on one dataset and one seed.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config_file', default=str(config_path))
    parser.add_argument('--dataset', '--dataset_name', dest='dataset_name',
                        type=dataset_name, choices=list(DATASETS.values()))
    parser.add_argument('--check-data', action='store_true', help='check data without training')
    integer_keys = ('input_length', 'predict_length', 'slice_size_per_day', 'in_dim', 'pre_dim',
                    'hid_dim', 'd_out', 'num_layers', 'tau', 'batch_size', 'epochs', 'print_every',
                    'early_stop_step')
    float_keys = ('train_ratio', 'test_ratio', 'enc_dropout', 'emb_dropout', 'te_emb_dropout',
                  'se_emb_dropout', 'tle_emb_dropout', 'learning_rate', 'weight_decay',
                  'huber_delta', 'moe_gate_temp', 'moe_alpha')
    for key in integer_keys:
        parser.add_argument('--' + key, type=int, default=argparse.SUPPRESS)
    for key in float_keys:
        parser.add_argument('--' + key, type=float, default=argparse.SUPPRESS)
    parser.add_argument('--rank_ratio', type=float, choices=[CLRFNet.ARCHITECTURE['rank_ratio']], default=argparse.SUPPRESS)
    parser.add_argument('--moe_experts', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--activation_data', choices=['relu', 'gelu'], default=argparse.SUPPRESS)
    parser.add_argument('--activation_dec', choices=['relu', 'gelu'], default=argparse.SUPPRESS)
    parser.add_argument('--return_att', type=int, choices=[0, 1], default=argparse.SUPPRESS,
                        help='save proxy routing diagnostics during the final test')
    parser.add_argument('--device', default=argparse.SUPPRESS)
    parser.add_argument('--gpu', type=int, help='physical CUDA device; overrides --device')
    parser.add_argument('--early_stop', type=parse_bool, default=argparse.SUPPRESS)
    parser.add_argument('--lr_decay', type=int, choices=[0, 1], default=argparse.SUPPRESS)
    parser.add_argument('--lr_scheduler_type', choices=['cosinelr'], default=argparse.SUPPRESS)
    parser.add_argument('--loss_type', choices=['huber', 'masked_huber_0', 'masked_mae_0',
                        'masked_huber_eval'], default=argparse.SUPPRESS)
    parser.add_argument('--eval_mask', type=float, default=argparse.SUPPRESS,
                        help='-1: unmasked MAE/RMSE; 0: nonzero targets; >0: target threshold')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_output', type=int, choices=[0, 1], default=0)
    parser.add_argument('--save_representations', type=int, choices=[0, 1], default=0)
    parser.add_argument('--representation_output', default='')
    parser.add_argument('--representation_max_samples', type=int, default=64)
    parser.add_argument('--note', default='CLRF-Net')
    parser.add_argument('--load_expid', default=None)
    parser.add_argument('--test_only', type=int, choices=[0, 1], default=0)
    parser.add_argument('--ckpt', default='')
    valid_keys = {action.dest for action in parser._actions}
    unknown = defaults.keys() - valid_keys
    if unknown:
        parser.error('Unsupported configuration keys: ' + ', '.join(sorted(unknown)))
    # Validate JSON types and choices too: argparse only validates CLI values.
    for action in parser._actions:
        if action.dest not in defaults:
            continue
        value = defaults[action.dest]
        if action.type is not None:
            if action.type is int and (not isinstance(value, int) or isinstance(value, bool)):
                parser.error(f'{action.dest} must be an integer')
            try:
                value = action.type(value)
            except (TypeError, ValueError, argparse.ArgumentTypeError):
                parser.error(f'Invalid value for {action.dest}: {value!r}')
        if action.choices is not None and value not in action.choices:
            parser.error(f'Invalid value for {action.dest}: {value!r}')
        defaults[action.dest] = value
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    required = set(integer_keys)
    required |= set(float_keys) - {'huber_delta'}
    required |= {'rank_ratio', 'moe_experts', 'activation_data', 'activation_dec', 'return_att',
                 'device', 'early_stop', 'lr_decay', 'lr_scheduler_type', 'loss_type', 'eval_mask'}
    missing = required - vars(args).keys()
    if missing:
        parser.error('Missing configuration keys: ' + ', '.join(sorted(missing)))
    for key in integer_keys + ('moe_experts',):
        if hasattr(args, key) and getattr(args, key) < 1:
            parser.error(f'{key} must be positive')
    if args.hid_dim < 2 or args.pre_dim != args.in_dim:
        parser.error('Require hid_dim >= 2 and pre_dim == in_dim for Delta prediction')
    if not (0 < args.train_ratio < 1 and 0 < args.test_ratio < 1
            and args.train_ratio + args.test_ratio < 1):
        parser.error('Train/test fractions must leave a nonempty validation split')
    for key in ('enc_dropout', 'emb_dropout', 'te_emb_dropout', 'se_emb_dropout', 'tle_emb_dropout'):
        if not 0 <= getattr(args, key) < 1:
            parser.error(f'{key} must be in [0, 1)')
    if args.eval_mask < 0 and args.eval_mask != -1:
        parser.error('eval_mask must be -1 or nonnegative')
    if args.learning_rate <= 0 or args.weight_decay < 0 or args.moe_gate_temp <= 0:
        parser.error('Invalid learning rate, weight decay, or routing temperature')
    if not 0 <= args.moe_alpha <= 1:
        parser.error('moe_alpha must be in [0, 1]')
    if 'huber' in args.loss_type:
        args.huber_delta = getattr(args, 'huber_delta', 2.0)
        if args.huber_delta <= 0:
            parser.error('huber_delta must be positive')
    else:
        vars(args).pop('huber_delta', None)
    if args.gpu is not None:
        if args.gpu < 0:
            parser.error('gpu must be nonnegative')
        args.device = f'cuda:{args.gpu}'
    if args.save_representations and (not args.test_only or args.representation_max_samples < 1):
        parser.error('Representation export requires --test_only 1 and a positive sample limit')
    if args.ckpt and not Path(args.ckpt).is_file():
        parser.error(f'Checkpoint not found: {args.ckpt}')
    args.config_file = str(config_path.resolve())
    args.modelid = 'CLRFNet'
    args.cache_data_path = 'datasets'
    return args


def set_random_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)  # Seed CUDA generators when available.
    torch.backends.cudnn.deterministic = True  # Use deterministic CUDA algorithms.
    torch.backends.cudnn.benchmark = False    # Disable dynamic kernel selection for reproducibility.

def get_logger(log_dir, log_filename, name=None):
    logfilepath = os.path.join(log_dir, log_filename)

    logger = logging.getLogger(name)

    # log_level = 'INFO'
    log_level = 'DEBUG'

    if log_level.lower() == 'info':
        level = logging.INFO
    elif log_level.lower() == 'debug':
        level = logging.DEBUG
    elif log_level.lower() == 'error':
        level = logging.ERROR
    elif log_level.lower() == 'warning':
        level = logging.WARNING
    elif log_level.lower() == 'critical':
        level = logging.CRITICAL
    else:
        level = logging.INFO

    logger.setLevel(level)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(logfilepath)
    file_handler.setFormatter(formatter)

    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info('Log directory: %s', log_dir)
    return logger


class trainer():
    def __init__(self, args, device, scaler):
        self._logger = getLogger()
        self.args = args
        self.scaler = scaler
        self.device = device
        self.clip = 1
        self.eval_mask = args.eval_mask
        self.epochs = args.epochs

        self.model = self._build_model()
        self.loss = self._build_loss_func(args.loss_type)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        self.lr_scheduler = self._build_lr_scheduler()

    def _build_model(self):
        model = CLRFNet.Model(self.args)

        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        model.to(self.device)

        self._logger.info(model)
        for name, param in model.named_parameters():
            self._logger.info(str(name) + '\t' + str(param.shape) + '\t' +
                              str(param.device) + '\t' + str(param.requires_grad))
        total_para_num, trainable_para_num = get_parameter_number(model)
        self._logger.info(f'total_parameter_num is {total_para_num}, trainable_parameter_num is {trainable_para_num}')   
        return model
    
    def _build_loss_func(self, loss_type):
        if loss_type == 'huber':
            loss_func = partial(utils.huber_loss, delta=self.args.huber_delta)
        elif loss_type == 'masked_huber_0':
            loss_func = partial(utils.masked_huber_loss, delta=self.args.huber_delta, null_val = 0.)
        elif loss_type == 'masked_mae_0':
            loss_func = partial(utils.masked_mae_torch, null_val = 0.)
        elif loss_type == 'masked_huber_eval':
            loss_func = partial(utils.masked_huber_loss, delta=self.args.huber_delta, null_val = 0., mask_val= self.args.eval_mask)
        return loss_func
    
    def _build_lr_scheduler(self):
        self.lr_decay = bool(self.args.lr_decay)
        if self.lr_decay:            
            self.lr_scheduler_type = self.args.lr_scheduler_type
            self.lr_decay_ratio = 0.1
            self.lr_T_max = 30
            self.lr_eta_min = 0
            self.lr_warmup_epoch = 5
            self.lr_warmup_init = 1e-6
            if self.lr_scheduler_type.lower() == 'cosinelr':
                lr_scheduler = utils.CosineLRScheduler(
                    self.optimizer, t_initial=self.epochs, lr_min=self.lr_eta_min, decay_rate=self.lr_decay_ratio,
                    warmup_t=self.lr_warmup_epoch, warmup_lr_init=self.lr_warmup_init)
                self._logger.info(f'Use {self.lr_scheduler_type.lower()} lr_scheduler.')
            else:
                lr_scheduler = None
        else:
            lr_scheduler = None
        return lr_scheduler

    def _forward(self, input):
        output, auxiliary = self.model(input)
        return self.scaler.inverse_delta(output), auxiliary

    def _metric(self, predict, real):
        if self.eval_mask == -1:
            mae = utils.mae(predict, real).item()
            rmse = utils.rmse(predict, real).item()
            mape = utils.masked_mape_torch(predict, real, 0.0).item()
        elif self.eval_mask == 0:
            mae = utils.masked_mae_torch(predict, real, 0.0).item()
            rmse = utils.masked_rmse_torch(predict, real, 0.0).item()
            mape = utils.masked_mape_torch(predict, real, 0.0).item()
        elif self.eval_mask > 0:
            mae = utils.masked_mae_torch(
                predict, real, 0.0, self.eval_mask).item()
            rmse = utils.masked_rmse_torch(
                predict, real, 0.0, self.eval_mask).item()
            mape = utils.masked_mape_torch(
                predict, real, 0.0, self.eval_mask).item()
        return mae, mape, rmse


    def train(self, input, real_val, batches_seen):
        # input: (x, x_time), x: (B,T,N,C), real_val: (B,H,N,C)
        self.model.train()
        self.optimizer.zero_grad()

        # Forward prediction of the increment.
        predict, A_list = self._forward(input)  # (B,H,N,C)


        latest_x = self.scaler.inverse_transform(input[0][:, -1:, :, :])
        target_delta = real_val - latest_x.repeat(1, real_val.size(1), 1, 1)
        loss_main = self.loss(predict, target_delta)
        predict_y = predict + latest_x.repeat(1, predict.size(1), 1, 1)

        reg_term = 0.0

        if isinstance(A_list, list):
            for aux in A_list:
                if isinstance(aux, dict):
                    if "reg_proxy" in aux:
                        reg_term += aux["reg_proxy"]  # Proxy utilization regularization.

        loss = loss_main + reg_term  # Add regularization to the primary loss.

        # Log the primary loss and regularization separately.
        if hasattr(self, "_logger"):
            try:
                main_val = float(loss_main.detach())
            except Exception:
                main_val = float(loss_main)
            try:
                reg_val = float(reg_term.detach()) if torch.is_tensor(reg_term) else float(reg_term)
            except Exception:
                reg_val = float(reg_term)
            self._logger.info(f"[loss] main={main_val:.4f} reg={reg_val:.8e}")

        loss.backward()

        # Clip gradients.
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)

        self.optimizer.step()

        # Update the learning-rate schedule.
        if self.lr_scheduler is not None:
            if self.lr_scheduler_type.lower() == 'cosinelr':
                self.lr_scheduler.step_update(num_updates=batches_seen)

        # Evaluate against observed absolute targets.

        mae, mape, rmse = self._metric(predict_y, real_val)


        return loss.item(), mae, mape, rmse


    def eval(self, input, real_val):
        self.model.eval()
        with torch.no_grad():
            predict, A_list= self._forward(input)  # (B,H,N,C)

            latest_x = self.scaler.inverse_transform(input[0][:, -1:, :, :])
            predict_y = predict + latest_x.repeat(1, predict.size(1), 1, 1)
            loss = self.loss(predict_y, real_val)
            mae, mape, rmse = self._metric(predict_y, real_val)

        return loss.item(), mae, mape, rmse


def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_num, trainable_num

# Fixed architecture identifiers belong in checkpoint metadata, not user switches.
ARCHITECTURE = CLRFNet.ARCHITECTURE
CONTRACT_KEYS = ('dataset_name', 'input_length', 'predict_length', 'in_dim', 'pre_dim',
                 'num_nodes', 'num_layers', 'hid_dim', 'd_out', 'tau', 'rank_ratio',
                 'moe_experts', 'moe_alpha', 'moe_gate_temp', 'train_ratio', 'test_ratio',
                 'slice_size_per_day', 'activation_data', 'activation_dec', 'enc_dropout',
                 'emb_dropout', 'te_emb_dropout', 'se_emb_dropout', 'tle_emb_dropout')

def checkpoint_contract(args, scaler):
    import hashlib
    result = {key: getattr(args, key, None) for key in CONTRACT_KEYS}
    result.update(ARCHITECTURE)
    result.update(scaler_mean=float(scaler.mean), scaler_std=float(scaler.std))
    index = f'datasets/{args.dataset_name}/{args.dataset_name}_{args.input_length}to{args.predict_length}_index_scaler.npz'
    for path in ('main.py', 'models/CLRFNet.py', 'utils/datasets_utils.py', index):
        with open(path, 'rb') as source:
            result['sha256:' + path] = hashlib.sha256(source.read()).hexdigest()
    return result

def write_checkpoint_contract(path, args, scaler):
    with open(path + '.contract.json', 'w') as handle:
        json.dump(checkpoint_contract(args, scaler), handle, indent=2)

def validate_checkpoint_contract(path, args, scaler):
    sidecar = path + '.contract.json'
    if not os.path.isfile(sidecar):
        raise ValueError('Checkpoint contract missing: ' + sidecar)
    with open(sidecar) as handle:
        saved = json.load(handle)
    current = checkpoint_contract(args, scaler)
    mismatch = {key: (saved.get(key), value) for key, value in current.items() if saved.get(key) != value}
    if mismatch:
        raise ValueError(f'Checkpoint contract mismatch: {mismatch}')

def save_single_seed_result(save_path, args, mae, mape, rmse):
    result = {
        'dataset': args.dataset_name,
        'seed': args.seed,
        'input_length': args.input_length,
        'predict_length': args.predict_length,
        'MAE': float(np.mean(mae)),
        'RMSE': float(np.mean(rmse)),
        'MAPE_percent': float(np.mean(mape) * 100),
        'horizon_MAE': np.asarray(mae, dtype=float).tolist(),
        'horizon_RMSE': np.asarray(rmse, dtype=float).tolist(),
        'horizon_MAPE_percent': (np.asarray(mape, dtype=float) * 100).tolist(),
    }
    with open(os.path.join(save_path, 'metrics.json'), 'w', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    fields = ['dataset', 'seed', 'MAE', 'RMSE', 'MAPE_percent']
    with open(os.path.join(save_path, 'metrics.csv'), 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({key: result[key] for key in fields})
    return result


def main(args=None):
    args = load_arguments() if args is None else args
    raw_path = PROJECT_ROOT / 'datasets' / args.dataset_name / (
        args.dataset_name + ('.npz' if args.dataset_name.startswith('PEMS') else '.grid'))
    if args.check_data:
        print(f'Dataset: {args.dataset_name}; seed: {args.seed}')
        print(('OK: ' if raw_path.is_file() else 'MISSING: ') + str(raw_path))
        return 0 if raw_path.is_file() else 1
    if not raw_path.is_file():
        raise FileNotFoundError(f'Missing input data: {raw_path}. See datasets/README.md.')
    set_random_seed(args.seed)
    expid = args.load_expid or datetime.now().strftime('%m%d%H%M%S_%f')
    device = torch.device(args.device)

    save_path = f'./EXP_experiments/{args.modelid}/{args.dataset_name}/{args.modelid}_{args.dataset_name}_{args.input_length}to{args.predict_length}_exp' + str(
        expid) + "/"
    log_path = save_path

    if args.load_expid is None:
        log_filename = f'{args.modelid}_{args.dataset_name}_{args.input_length}to{args.predict_length}_exp{expid}.log'
    else:
        current = datetime.now().strftime("%m%d%H%M%S_%f")

        log_filename = f'{args.modelid}_{args.dataset_name}_{args.input_length}to{args.predict_length}_exp{expid}_load_ON{current}.log'
    
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    logger = get_logger(log_path, log_filename)
    exp_name = f'{args.modelid}_{args.dataset_name}'
    logger.info(exp_name)

    dataloader, num_nodes, scaler, num_test_samples = datasets_utils.load_dataset(args, logger)
    dataloader['num_test_samples'] = num_test_samples  # Retain the unpadded test sample count for output export.

    # Save the data loaders and scaler for reproducibility.
    with open(os.path.join(save_path, "dataloader.pkl"), "wb") as f:
        pickle.dump(dataloader, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(save_path, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)


    args.num_nodes = num_nodes
    effective_config = dict(vars(args), architecture=ARCHITECTURE)
    print('[EFFECTIVE_CONFIG] ' + json.dumps(effective_config, sort_keys=True))
    if args.load_expid is None:
        with open(os.path.join(save_path, 'config.pkl'), 'wb') as handle:
            pickle.dump(args, handle)
        with open(os.path.join(save_path, 'config.json'), 'w') as handle:
            json.dump(effective_config, handle, indent=2)
    torch.cuda.empty_cache()

    logger.info(args)
    logger.info(args.note)

    engine = trainer(scaler= scaler, device=device, args=args)
    total_para_num, trainable_para_num = get_parameter_number(engine.model)

    # Evaluation-only mode: load an existing checkpoint and skip training.
    if int(args.test_only) == 1:
        # Ensure the experiment output directory exists.
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

        # Use the common checkpoint-loading procedure.
        if args.ckpt and os.path.isfile(args.ckpt):
            ckpt_path = args.ckpt
        else:
            ckpt_path = os.path.join(save_path, "best.pth")

        logger.info(f'[TEST-ONLY] Loading checkpoint from: {ckpt_path}')
        validate_checkpoint_contract(ckpt_path, args, scaler)
        engine.model.load_state_dict(torch.load(ckpt_path, map_location=device))
        engine.model.eval()

        # Run the evaluation loop.
        outputs = []
        realy_list = []
        latest_list = []
        representation_layers = {}
        representation_sample_count = 0
        if args.save_representations and args.representation_max_samples < 1:
            raise ValueError('--representation_max_samples must be positive')
        inference_time = 0
        for iter, (x, y) in enumerate(dataloader['test_loader'].get_iterator()):
            x, x_time = x
            y, y_time = y
            testx = torch.Tensor(x).to(device)
            testy = torch.Tensor(y).to(device)
            testxtime = torch.LongTensor(x_time).to(device)
            testx = [testx, testxtime]
            capture_this_batch = bool(
                args.save_representations
                and representation_sample_count < args.representation_max_samples
            )
            engine.model.capture_representations = capture_this_batch
            with torch.no_grad():
                t1 = time.time()
                preds, A = engine.model(testx)
                inference_time += time.time() - t1
            if capture_this_batch:
                batch_layers = engine.model.last_representations
                if not batch_layers:
                    raise RuntimeError('model did not expose layer representations')
                keep = min(
                    int(args.representation_max_samples) - representation_sample_count,
                    int(preds.shape[0]),
                )
                for layer_idx, layer_tensor in enumerate(batch_layers):
                    representation_layers.setdefault(f'layer_{layer_idx}', []).append(
                        layer_tensor[:keep].cpu().numpy()
                    )
                representation_sample_count += keep
            outputs.append(preds)
            realy_list.append(testy)
            latest_list.append(testx[0][:, -1:, :, :])

        yhat = torch.cat(outputs, dim=0)
        realy = torch.cat(realy_list, dim=0)
        latest_x = torch.cat(latest_list, dim=0)

        yhat = yhat[:num_test_samples, ...]
        realy = realy[:num_test_samples, ...]
        latest_x = latest_x[:num_test_samples, ...]
        if args.save_representations:
            if not representation_layers or representation_sample_count == 0:
                raise RuntimeError('no representations were captured')
            representation_path = args.representation_output or os.path.join(
                save_path, f'{args.modelid}_{args.dataset_name}_seed{args.seed}_representations.npz'
            )
            representation_dir = os.path.dirname(os.path.abspath(representation_path))
            os.makedirs(representation_dir, exist_ok=True)
            representation_payload = {
                name: np.concatenate(parts, axis=0)[:representation_sample_count]
                for name, parts in representation_layers.items()
            }
            representation_payload.update(
                sample_ids=np.asarray(dataloader['test_loader'].idx[:representation_sample_count], dtype=np.int64),
                layer_stage=np.asarray('post_fusion_pre_external_skip'),
                dataset=np.asarray(args.dataset_name),
                seed=np.asarray(args.seed),
                fusion_variant=np.asarray('clrf'),
                checkpoint=np.asarray(os.path.abspath(ckpt_path)),
            )
            np.savez_compressed(representation_path, **representation_payload)
            logger.info(
                '[REPRESENTATION] saved %d samples and %d layers to %s',
                representation_sample_count, len(representation_layers), representation_path
            )
        all_amae, all_amape, all_armse = [], [], []
        MAE_list, MAPE_list, RMSE_list = [], [], []

        for feature_idx in range(args.pre_dim):
            amae, amape, armse = [], [], []
            pred_feature = yhat[..., feature_idx]
            real_feature = realy[..., feature_idx]
            for i in range(args.predict_length):
                pred = scaler.inverse_delta(pred_feature[:, i])
                latest_x_tiled = scaler.inverse_transform(latest_x[:, 0, :, feature_idx])
                pred = pred + latest_x_tiled
                real = real_feature[:, i]
                metrics = utils.metric_torch(pred, real, mask_val=args.eval_mask)
                log = 'Evaluate best model on test data for [dim{:d}] horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
                logger.info(log.format(feature_idx, i + 1, metrics[0], metrics[1], metrics[2]))
                amae.append(metrics[0]);
                amape.append(metrics[1]);
                armse.append(metrics[2])

            log = '[dim{:d}] On average over {:d} horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
            MAE = np.mean(amae);
            MAPE = np.mean(amape);
            RMSE = np.mean(armse)
            logger.info(log.format(feature_idx, args.predict_length, MAE, MAPE, RMSE))
            MAE_list.append(MAE);
            MAPE_list.append(MAPE);
            RMSE_list.append(RMSE)
            all_amae.append(amae);
            all_amape.append(amape);
            all_armse.append(armse)

        # Report a channel macro-average for every horizon as well as across
        # all horizons.  For two-channel mobility data, dim0 is inflow and
        # dim1 is outflow; keeping the channel-specific lines above preserves
        # both results while these [avg] lines provide the paper-level mean.
        horizon_avg_mae = np.mean(np.asarray(all_amae, dtype=float), axis=0)
        horizon_avg_mape = np.mean(np.asarray(all_amape, dtype=float), axis=0)
        horizon_avg_rmse = np.mean(np.asarray(all_armse, dtype=float), axis=0)
        for horizon_idx in range(args.predict_length):
            logger.info(
                '[avg] horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'.format(
                    horizon_idx + 1,
                    horizon_avg_mae[horizon_idx],
                    horizon_avg_mape[horizon_idx],
                    horizon_avg_rmse[horizon_idx],
                )
            )
        logger.info(
            '[avg] On average over {:d} horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'.format(
                args.predict_length,
                np.mean(horizon_avg_mae),
                np.mean(horizon_avg_mape),
                np.mean(horizon_avg_rmse),
            )
        )

        # Save the single-run metrics.
        save_single_seed_result(save_path, args, horizon_avg_mae, horizon_avg_mape, horizon_avg_rmse)
        logger.info('[TEST-ONLY] done.')
        return  # Finish evaluation-only mode without entering training.

    if args.load_expid is None:
        logger.info("start training...")
        all_start_time = time.time()
        his_loss = []
        trainloss_record = []
        val_time = []
        train_time = []
        best_validate_loss = np.inf
        validate_score_non_decrease_count = 0

        log_in_train_details = []
        batches_seen = 0
        for i in range(1, args.epochs + 1):
            train_loss = []
            train_mae = []
            train_mape = []
            train_rmse = []
            dataloader['train_loader'].shuffle()
            t1 = time.time()
            # Reset peak GPU memory statistics before each epoch.
            if device.type == 'cuda' and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)  # Reset before each epoch
            for iter, (x, y) in enumerate(dataloader['train_loader'].get_iterator()):
                x, x_time = x
                y, y_time = y
                trainx = torch.Tensor(x).to(device)
                trainy = torch.Tensor(y).to(device)
                trainxtime = torch.LongTensor(x_time).to(device)
                trainx = [trainx, trainxtime]
                metrics = engine.train(trainx, trainy, batches_seen)
                batches_seen += 1
                train_loss.append(metrics[0])
                train_mae.append(metrics[1])
                train_mape.append(metrics[2])
                train_rmse.append(metrics[3])
                if iter % args.print_every == 0:
                    log = 'Iter: {:03d} [{:d}], Train Loss: {:.4f},Train MAE: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
                    logger.info(log.format(
                        iter, batches_seen, train_loss[-1], train_mae[-1], train_mape[-1], train_rmse[-1]))
            t2 = time.time()
            train_time.append(t2 - t1)

            # Record peak GPU memory after the epoch.
            if device.type == 'cuda' and torch.cuda.is_available():
                mem_peak_epoch = torch.cuda.max_memory_allocated(device)
                print(f"Peak GPU memory for epoch {i}: {mem_peak_epoch / 1024 ** 2:.2f} MB")
            # validation
            valid_loss = []
            valid_mae = []
            valid_mape = []
            valid_rmse = []

            s1 = time.time()
            for iter, (x, y) in enumerate(dataloader['val_loader'].get_iterator()):
                x, x_time = x
                y, y_time = y
                valx = torch.Tensor(x).to(device)
                valy = torch.Tensor(y).to(device)
                valxtime = torch.LongTensor(x_time).to(device)
                valx = [valx, valxtime]

                metrics = engine.eval(valx, valy)
                valid_loss.append(metrics[0])
                valid_mae.append(metrics[1])
                valid_mape.append(metrics[2])
                valid_rmse.append(metrics[3])

            s2 = time.time()
            log = 'Epoch: {:03d}, Inference Time: {:.4f} secs'
            logger.info(log.format(i, (s2 - s1)))
            val_time.append(s2 - s1)
            mtrain_loss = np.mean(train_loss)
            mtrain_mae = np.mean(train_mae)
            mtrain_mape = np.mean(train_mape)
            mtrain_rmse = np.mean(train_rmse)

            mvalid_loss = np.mean(valid_loss)
            mvalid_mae = np.mean(valid_mae)
            mvalid_mape = np.mean(valid_mape)
            mvalid_rmse = np.mean(valid_rmse)

            if engine.lr_scheduler is not None:
                if engine.lr_scheduler_type.lower() == 'reducelronplateau':
                    engine.lr_scheduler.step(mvalid_loss)
                elif engine.lr_scheduler_type.lower() == 'cosinelr':
                    engine.lr_scheduler.step(i)
                else:
                    engine.lr_scheduler.step()

            his_loss.append(mvalid_loss)
            trainloss_record.append(
                [mtrain_loss, mtrain_mae, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mae, mvalid_mape, mvalid_rmse])
            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f} Train MAPE: {:.4f}, Train RMSE: {:.4f}, '
            log += 'Valid Loss: {:.4f}, Valid MAE: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
            logger.info(log.format(i, mtrain_loss, mtrain_mae, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mae, mvalid_mape,
                                mvalid_rmse, (t2 - t1)))
            log_in_train_details.append([i, mtrain_loss, mtrain_mae, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mae, mvalid_mape,
                                        mvalid_rmse, (t2 - t1)])

            if best_validate_loss > mvalid_loss:
                best_validate_loss = mvalid_loss
                validate_score_non_decrease_count = 0
                torch.save(engine.model.state_dict(), save_path + "best.pth")
                write_checkpoint_contract(save_path + "best.pth", args, scaler)
                logger.info('got best validation result: {:.4f}, {:.4f}, {:.4f}'.format(
                    mvalid_loss, mvalid_mape, mvalid_rmse))
                logger.info(f'---- {expid}_{args.modelid}_{args.dataset_name}_{args.note} ----')
            
            else:
                if i >=50: 
                    validate_score_non_decrease_count += 1

            if args.early_stop and validate_score_non_decrease_count >= args.early_stop_step:
                break
        
        avg_train_time = np.mean(train_time)
        avg_inference_time = np.mean(val_time)
        logger.info(
            "Average Training Time: {:.4f} secs/epoch".format(avg_train_time))
        logger.info("Average Inference Time: {:.4f} secs".format(avg_inference_time))

        training_time = (time.time() - all_start_time) / 60

        bestid = np.argmin(his_loss)
        logger.info("Training finished")
        logger.info(
            f"The valid loss on best model is {str(round(his_loss[bestid], 4))}")
        train_metric = trainloss_record[bestid][0:4]
        valid_metric = trainloss_record[bestid][4:]
    else:
        logger.info(f'Loaded model from {save_path}best.pth')
        train_metric = []
        valid_metric = []
        log_in_train_details = []

    # testing
    # Prefer --ckpt; otherwise load best.pth from the experiment directory.
    if args.ckpt and os.path.isfile(args.ckpt):
        ckpt_path = args.ckpt
    else:
        ckpt_path = os.path.join(save_path, "best.pth")

    logger.info(f'Loading checkpoint from: {ckpt_path}')
    validate_checkpoint_contract(ckpt_path, args, scaler)
    engine.model.load_state_dict(torch.load(ckpt_path, map_location=device))
    engine.model.eval()

    outputs = []
    realy_list = []
    latest_list = []
    inference_time = 0
    all_proxy_gates = []
    # Measure evaluation time and memory usage.
    total_infer_time = 0.0
    num_batches = 0
    num_samples = 0

    # Initialize GPU memory statistics.
    if device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        mem_before = torch.cuda.memory_allocated(device)

    for iter, (x, y) in enumerate(dataloader['test_loader'].get_iterator()):
        x, x_time = x
        y, y_time = y
        testx = torch.Tensor(x).to(device)
        testy = torch.Tensor(y).to(device)
        testxtime = torch.LongTensor(x_time).to(device)
        testx = [testx, testxtime]

        B = testx[0].shape[0]
        num_samples += B

        with torch.no_grad():
            t1 = time.time()
            preds, A = engine.model(testx)
            torch.cuda.synchronize(device) if device.type == 'cuda' and torch.cuda.is_available() else None
            infer_time = time.time() - t1

            total_infer_time += infer_time
            num_batches += 1

            if args.return_att:
                proxy_gate_list = []
                if isinstance(A, list):
                    proxy_gate_list = [
                        aux['proxy_gate'].detach().cpu()
                        for aux in A
                        if isinstance(aux, dict) and aux.get('proxy_gate') is not None
                    ]
                if proxy_gate_list:
                    all_proxy_gates.append(proxy_gate_list)

            inference_time += time.time() - t1
        outputs.append(preds)
        realy_list.append(testy)
        latest_list.append(testx[0][:, -1:, :, :])
        # Collect GPU memory statistics.
        if device.type == 'cuda' and torch.cuda.is_available():
            mem_after = torch.cuda.memory_allocated(device)
            mem_peak = torch.cuda.max_memory_allocated(device)
        else:
            mem_after = mem_peak = 0
    avg_batch_time = total_infer_time / max(num_batches, 1)
    avg_sample_time = total_infer_time / max(num_samples, 1)

    print("=" * 60)
    print(f"[Inference] total time      : {total_infer_time:.4f} s")
    print(f"[Inference] avg per batch   : {avg_batch_time:.4f} s")
    print(f"[Inference] avg per sample  : {avg_sample_time * 1000:.4f} ms")
    print(f"[Inference] num batches     : {num_batches}")
    print(f"[Inference] num samples     : {num_samples}")

    if device.type == 'cuda' and torch.cuda.is_available():
        print(f"[GPU] memory before        : {mem_before / 1024 ** 2:.2f} MB")
        print(f"[GPU] memory after         : {mem_after / 1024 ** 2:.2f} MB")
        print(f"[GPU] peak memory          : {mem_peak / 1024 ** 2:.2f} MB")

    print("=" * 60)
    if args.return_att:
        # Save proxy gates with the dataset name and timestamp.

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        save_dir = "./analysis_cache/"
        os.makedirs(save_dir, exist_ok=True)

        proxy_save_path = os.path.join(
            save_dir,
            f"all_proxy_gates_{args.dataset_name}_{timestamp}.pt"
        )

        torch.save(all_proxy_gates, proxy_save_path)

        print(f"[INFO] all_proxy_gates saved to {proxy_save_path}")

    yhat = torch.cat(outputs, dim=0)
    realy = torch.cat(realy_list, dim=0)
    latest_x = torch.cat(latest_list, dim=0)

    yhat = yhat[:num_test_samples, ...]
    realy = realy[:num_test_samples, ...]
    latest_x = latest_x[:num_test_samples, ...]
    all_amae, all_amape, all_armse = [], [], []  # all results of single time step
    MAE_list, MAPE_list, RMSE_list = [], [], []  # average results of all time steps
    for feature_idx in range(args.pre_dim):
        amae, amape, armse = [], [], []
        pred_feature = yhat[..., feature_idx]
        real_feature = realy[..., feature_idx]
        for i in range(args.predict_length):

            pred = scaler.inverse_delta(pred_feature[:, i])
            latest_x_tiled = scaler.inverse_transform(latest_x[:, 0, :, feature_idx])
            pred = pred + latest_x_tiled
            real = real_feature[:, i]
            
            metrics = utils.metric_torch(pred, real, mask_val=args.eval_mask)
            log = 'Evaluate best model on test data for [dim{:d}] horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
            logger.info(log.format(feature_idx, i + 1, metrics[0], metrics[1], metrics[2]))
            amae.append(metrics[0])
            amape.append(metrics[1])
            armse.append(metrics[2])

        log = '[dim{:d}] On average over {:d} horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
        MAE = np.mean(amae)
        MAPE = np.mean(amape)
        RMSE = np.mean(armse)
        logger.info(log.format(feature_idx, args.predict_length, MAE, MAPE, RMSE))
        MAE_list.append(MAE)
        MAPE_list.append(MAPE)
        RMSE_list.append(RMSE)
        all_amae.append(amae)
        all_amape.append(amape)
        all_armse.append(armse)

    # Report channel-specific metrics above and their macro-average here.
    # This makes horizon 1, all six horizons, inflow, outflow, and the
    # inflow/outflow average recoverable directly from every run log.
    horizon_avg_mae = np.mean(np.asarray(all_amae, dtype=float), axis=0)
    horizon_avg_mape = np.mean(np.asarray(all_amape, dtype=float), axis=0)
    horizon_avg_rmse = np.mean(np.asarray(all_armse, dtype=float), axis=0)
    for horizon_idx in range(args.predict_length):
        logger.info(
            '[avg] horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'.format(
                horizon_idx + 1,
                horizon_avg_mae[horizon_idx],
                horizon_avg_mape[horizon_idx],
                horizon_avg_rmse[horizon_idx],
            )
        )
    logger.info(
        '[avg] On average over {:d} horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'.format(
            args.predict_length,
            np.mean(horizon_avg_mae),
            np.mean(horizon_avg_mape),
            np.mean(horizon_avg_rmse),
        )
    )

    save_single_seed_result(save_path, args, horizon_avg_mae, horizon_avg_mape, horizon_avg_rmse)
    logger.info('log and results saved.')

    if bool(args.save_output):
        output_path = f'{save_path}/{args.modelid}_{args.dataset_name}_exp{expid}_output.npz'
        np.savez_compressed(
            output_path,
            prediction=yhat.cpu().numpy(),
            truth=realy.cpu().numpy(),
            latest=latest_x.cpu().numpy(),
            seed=np.array(args.seed),
            input_length=np.array(args.input_length),
            predict_length=np.array(args.predict_length),
            channel_names=np.asarray(
                ['inflow', 'outflow'] if args.pre_dim == 2
                else [f'dim{idx}' for idx in range(args.pre_dim)]
            ),
            use_delta_supervision=np.array(1),
        )
        logger.info(f'output npz saved: {output_path}')


if __name__ == "__main__":
    t1 = time.time()
    exit_code = main()
    print("Total time spent: {:.4f}".format(time.time() - t1))
    raise SystemExit(exit_code or 0)
