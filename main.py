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

parser = argparse.ArgumentParser(
    description='Train and test Full CLRF-Net once on one dataset and one seed.',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter)

# load configuration from files
parser.add_argument('--config_file', type=str, default=None,
                    help='optional configuration filename; normally selected by --dataset')
parser.add_argument('--check-data', action='store_true', help='check the selected data file without training')

# the information about the data preprocessing
parser.add_argument('--dataset', '--dataset_name', dest='dataset_name', type=dataset_name,
                    choices=list(DATASETS.values()), default='PEMS04', help='one dataset to run')
parser.add_argument('--input_length', type=int, default=-1)
parser.add_argument('--predict_length', type=int, default=-1)
parser.add_argument('--scaler_type', type=str,default='zscore')
parser.add_argument('--slice_size_per_day', type=int, default=-1)

# the hyper-parameter-setting in the model
parser.add_argument('--modelid', type=str, default=None)
parser.add_argument('--hid_dim', type=int, default=-1) # d in the paper
parser.add_argument('--d_out', type=int, default=-1) # d'
parser.add_argument('--n_heads', type=int, default=-1) # h, the number of heads
parser.add_argument('--M', type=int, default=-1) # m, the number of proxy nodes
parser.add_argument('--num_layers', type=int, default=None) # L
parser.add_argument('--tau', type=int, default=3, help='0:no TCN') # \tau
parser.add_argument('--enc_dropout', type=float, default=0.1) # \phi, dropout rate
parser.add_argument('--att_dropout', type=float, default=0.1)
parser.add_argument('--emb_dropout', type=float, default=0.1)
parser.add_argument('--te_emb_dropout', type=float, default=0.1)
parser.add_argument('--se_emb_dropout', type=float, default=0.1)
parser.add_argument('--tle_emb_dropout', type=float, default=0.1)

parser.add_argument('--return_att', type=int, choices=[0, 1], default=None)
parser.add_argument('--att_type', type=str, default='proxy')
parser.add_argument('--norm_flag', type=str, default='none')
parser.add_argument('--activation_data', type=str, default='relu')
parser.add_argument('--activation_enc', type=str, default='gelu')
parser.add_argument('--activation_dec', type=str, default='gelu')
parser.add_argument('--query_cross_time', type=int, default=1)

# the hyper-parameter-setting of the training process
parser.add_argument('--device', type=str, default=None)
parser.add_argument('--gpu', type=int, default=None,
                    help='physical CUDA device index; overrides --device and JSON, e.g. --gpu 0')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--learning_rate', type=float,default=0.001)
parser.add_argument('--weight_decay', type=float,default=0.0001)
parser.add_argument('--epochs', type=int, default=None)
parser.add_argument('--print_every', type=int, default=50)
parser.add_argument('--early_stop', type=bool, default=False)
parser.add_argument('--early_stop_step', type=int, default=20)
parser.add_argument('--lr_decay', type=int, default=1)
parser.add_argument('--huber_delta', type=int, default=2, help='delta in huber loss')
parser.add_argument('--loss_type', type=str, default="huber")

parser.add_argument('--eval_mask', type=int, default=None,
                    help='eval_mask; {-1: not mask; 0: exclude zero; x: exclude values below x}')
parser.add_argument('--lr_scheduler_type', type=str, default='cosinelr')
parser.add_argument('--save_output', type=int, default=0)
parser.add_argument('--save_representations', type=int, choices=[0, 1], default=0,
                    help='test-only: save aligned layer representations for offline diagnostics')
parser.add_argument('--representation_output', type=str, default='',
                    help='test-only output .npz path; defaults to the current experiment directory')
parser.add_argument('--representation_max_samples', type=int, default=64,
                    help='maximum ordered test samples stored for representation diagnostics')
parser.add_argument('--note', type=str, default='CLRF-Net')
parser.add_argument('--load_expid', type=str, default=None)

expid = time.strftime("%m%d%H%M", time.localtime())

#=================PrismFormer
#parser.add_argument('--keep_ratio', type=float, default=1.0)
#parser.add_argument('--proxy_max', type=int, default=8)
#parser.add_argument('--use_delay_bias', type=int, default=1)  # 1/0
parser.add_argument('--no_inverse', action='store_false',  help="Disable inverse transformation")
#parser.add_argument('--use_robust_loss', type=int, default=0)


#=============distill
parser.add_argument('--test_only', type=int, default=0,  # 1 = evaluation only; skip training
                    help='set 1 to skip training and only run test with a given checkpoint')
parser.add_argument('--ckpt', type=str, default='',      # Checkpoint weights to load
                    help='path to checkpoint to load for testing/evaluation')
parser.add_argument('--fusion_variant',
                    choices=['clrf'],
                    default=None,
                    help='shared low-rank fusion for Full CLRF-Net')
parser.add_argument('--rank_ratio', type=float, choices=[0.25], default=None)
parser.add_argument('--use_lowrank_fusion', type=int, choices=[1], default=None)
parser.add_argument('--no_clrf_keep_norm', type=int, choices=[0, 1], default=0,
                    help='when CLRF is disabled, retain its LayerNorm as a fair control')
parser.add_argument('--use_adaptive_proxy', type=int, choices=[1], default=None,
                    help='enable adaptive proxy weighting')
parser.add_argument('--proxy_mode', choices=['adaptive'], default=None)
parser.add_argument('--lowrank_mode', choices=['concat'], default=None)
parser.add_argument('--use_delta_supervision', type=int, choices=[1], default=None)
parser.add_argument('--use_moe_last', type=int, choices=[1], default=None)
parser.add_argument('--delta_restore', choices=['canonical'], default=None,
                    help='restore Delta predictions using std*u')
parser.add_argument('--moe_mode', choices=['soft'], default=None)
parser.add_argument('--absolute_mode', choices=['residual', 'direct'], default='residual',
                    help='residual preserves historical outputs; direct predicts mean+std*u')
parser.add_argument('--seed', type=int, default=42)

args = parser.parse_args()
if args.config_file is None:
    args.config_file = args.dataset_name + '.json'
config_path = PROJECT_ROOT / 'configurations' / args.config_file
if not config_path.is_file():
    parser.error(f'Configuration file not found: {config_path}')
with config_path.open(encoding='utf-8') as handle:
    selected_config = json.load(handle)
selected_dataset = selected_config['data_config']['dataset_name']
dataset_requested = any(token.split('=')[0] in {'--dataset', '--dataset_name'} for token in sys.argv[1:])
if dataset_requested and selected_dataset != args.dataset_name:
    parser.error('--dataset and --config_file select different datasets')
args.dataset_name = selected_dataset
raw_path = PROJECT_ROOT / 'datasets' / selected_dataset / (
    selected_dataset + ('.npz' if selected_dataset.startswith('PEMS') else '.grid'))
if args.check_data:
    print(f'Dataset: {selected_dataset}; seed: {args.seed}')
    print(('OK: ' if raw_path.is_file() else 'MISSING: ') + str(raw_path))
    raise SystemExit(0 if raw_path.is_file() else 1)
if not raw_path.is_file():
    parser.error(f'Missing input data: {raw_path}. See datasets/README.md.')

cli_values = vars(args).copy()
cli_keys = {token.split('=', 1)[0][2:] for token in sys.argv[1:] if token.startswith('--')}


def set_random_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)  # Seed CUDA generators when available.
    torch.backends.cudnn.deterministic = True  # Use deterministic CUDA algorithms.
    torch.backends.cudnn.benchmark = False    # Disable dynamic kernel selection for reproducibility.

# Use the requested random seed.
seed_value = args.seed  # Override with --seed when needed.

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
    def __init__(self, args, device, scaler, inverse=True):
        self._logger = getLogger()
        self.args = args
        self.scaler = scaler
        self.device = device
        self.clip = 1
        self.eval_mask = args.eval_mask
        self.inverse = inverse
        self.epochs = args.epochs

        self.model = self._build_model(args.modelid)
        if args.use_robust_loss:
            self.loss = utils.RobustHorizonLoss(recent_k=6, gamma=0.5, min_delta=0.5)
        else:
            self.loss = self._build_loss_func(args.loss_type)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        self.lr_scheduler = self._build_lr_scheduler()

    def _build_model(self, modelid):
        model_dict = {'CLRFNet': CLRFNet, 'TLASTp1': CLRFNet}
        if modelid in model_dict.keys():
            model = model_dict[modelid].Model(self.args) 
        else:
            self._logger.error(
                f'no model named `{modelid}`, please try again!')
            sys.exit('error')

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
        output, A_list = self.model(input)
        if self.inverse:
            predict = (self.scaler.inverse_delta(output)
                       if self.model.use_delta_supervision and self.args.delta_restore == 'canonical'
                       else self.scaler.inverse_transform(output))
        else:
            predict = output

        return predict, A_list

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

    def train3(self, input, real_val, batches_seen):
        self.model.train()
        self.optimizer.zero_grad()

        if self.model.use_delta_supervision:
            # Delta supervision is performed in standardized space.
            out_delta_norm, _ = self.model(input)  # Δ_norm
            latest_norm = input[0][:, -1:, :, :]  # Keep the latest observation standardized here.
            target_delta_norm = real_val - latest_norm.repeat(1, real_val.size(1), 1, 1)
            loss = self.loss(out_delta_norm, target_delta_norm)

            # Restore absolute predictions for metrics and logging.
            y_pred_norm = out_delta_norm + latest_norm.repeat(1, out_delta_norm.size(1), 1, 1)
        else:
            # Without Delta supervision, output standardized absolute values.
            y_pred_norm, _ = self.model(input)
            loss = self.loss(y_pred_norm, real_val)

        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        if self.lr_scheduler is not None and self.lr_scheduler_type.lower() == 'cosinelr':
            self.lr_scheduler.step_update(num_updates=batches_seen)

        # Apply optional inverse transformation once before evaluation.
        y_pred = self.scaler.inverse_transform(y_pred_norm) if self.inverse else y_pred_norm
        #y_true = self.scaler.inverse_transform(real_val) if self.inverse else real_val

        mae, mape, rmse = self._metric(y_pred, real_val)
        return loss.item(), mae, mape, rmse

    def train(self, input, real_val, batches_seen):
        # input: (x, x_time), x: (B,T,N,C), real_val: (B,H,N,C)
        self.model.train()
        self.optimizer.zero_grad()

        # Forward prediction of the increment.
        predict, A_list = self._forward(input)  # (B,H,N,C)



        if self.model.use_delta_supervision:
            # Latest observed input time step.
            latest_x = input[0][:, -1:, :, :]  # (B,1,N,C)
            if self.inverse:  # Use the same physical units as real_val.
                latest_x = self.scaler.inverse_transform(latest_x)

            # Increment target.
            target_delta = real_val - latest_x.repeat(1, real_val.size(1), 1, 1)  # (B,H,N,C)
            # Compute the regression loss on increments.
            loss_main = self.loss(predict, target_delta)
            predict_y = predict + latest_x.repeat(1, predict.size(1), 1, 1)  # (B,H,N,C)
        else:
            loss_main = self.loss(predict, real_val)
            predict_y = predict

            # Accumulate available auxiliary regularization terms.
        reg_term = 0.0

        if isinstance(A_list, list):
            for aux in A_list:
                if isinstance(aux, dict):
                    if "reg_proxy" in aux:
                        reg_term += aux["reg_proxy"]  # Proxy utilization regularization.
                    if "moe_balance_loss" in aux:
                        reg_term += aux["moe_balance_loss"]  # Expert load-balancing loss.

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

        # Log expert routing diagnostics: overflow, load and entropy.
        if isinstance(A_list, list):
            last_aux = next((a for a in reversed(A_list) if isinstance(a, dict) and ("expert_load" in a)), None)
            if last_aux is not None and hasattr(self, "_logger"):
                # Estimate the token count using the configured prediction length.
                try:
                    B = input[0].shape[0]
                    H = self.model.predict_length        #", predict.shape[1])
                    N = self.model.num_nodes             #", predict.shape[2])
                    M = max(B * H * N, 1)
                    overflow_raw = float(last_aux.get("overflow", 0.0))
                    overflow_ratio = overflow_raw / M
                except Exception:
                    overflow_ratio = 0.0
                ent = float(last_aux.get("router_entropy", 0.0))
                load_list = last_aux.get("expert_load", torch.tensor([]))
                if torch.is_tensor(load_list):
                    load_list = load_list.tolist()
                self._logger.info(
                    f"[MoE] ent={ent:.3f} load={load_list} overflow={overflow_ratio:.3%}"
                )
            # Record peak GPU memory.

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

    def train_raw(self, input, real_val, batches_seen):  # input(B,T,N,C), real_val(B,T,N,C)
        self.model.train()
        self.optimizer.zero_grad()
        predict = self._forward(input)
        loss = self.loss(predict, real_val)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        if self.lr_scheduler is not None:
            if self.lr_scheduler_type.lower() == 'cosinelr':
                self.lr_scheduler.step_update(num_updates=batches_seen)
        mae, mape, rmse = self._metric(predict, real_val)
        return loss.item(), mae, mape, rmse
    def train1(self, input, real_val, batches_seen):  # input(B,T,N,C), real_val(B,T,N,C)
        self.model.train()
        self.optimizer.zero_grad()
        predict = self._forward(input)
        # Horizon-weighted primary loss.
        if self.args.use_horizon_weight:
            H = predict.size(1)
            # Choose the horizon weighting mode.
            mode = self.args.horizon_weight_mode     #  "linear")  # "linear" / "exp" / "uniform"
            if mode == "linear":
                w_end = float(self.args.horizon_weight_end)
                # Optional final-horizon weight for emphasizing longer horizons.
                w = torch.linspace(1.0, w_end, steps=H, device=predict.device)
            elif mode == "exp":
                gamma = float(self.args.horizon_weight_gamma)  # Exponential weighting factor.
                w = gamma ** torch.arange(H, device=predict.device)
            else:  # "uniform"
                w = torch.ones(H, device=predict.device)

            # Accumulate horizon losses using (B,1,N,C) slices.
            loss = 0.0
            for h in range(H):
                loss = loss + w[h] * self.loss(predict[:, h:h + 1], real_val[:, h:h + 1])
            loss = loss / w.sum()
        else:
            loss = self.loss(predict, real_val)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        if self.lr_scheduler is not None:
            if self.lr_scheduler_type.lower() == 'cosinelr':
                self.lr_scheduler.step_update(num_updates=batches_seen)
        mae, mape, rmse = self._metric(predict, real_val)
        return loss.item(), mae, mape, rmse

    def eval3(self, input, real_val):
        self.model.eval()
        with torch.no_grad():
            if self.model.use_delta_supervision:
                out_delta_norm, _ = self.model(input)  # Δ_norm
                latest_norm = input[0][:, -1:, :, :]
                y_pred_norm = out_delta_norm + latest_norm.repeat(1, out_delta_norm.size(1), 1, 1)
            else:
                y_pred_norm, _ = self.model(input)  # Standardized absolute predictions.

            y_pred = self.scaler.inverse_transform(y_pred_norm) if self.inverse else y_pred_norm
            #y_true = self.scaler.inverse_transform(real_val) if self.inverse else real_val

            loss = self.loss(y_pred, real_val)
            mae, mape, rmse = self._metric(y_pred, real_val)
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        with torch.no_grad():
            predict, A_list= self._forward(input)  # (B,H,N,C)

            if self.model.use_delta_supervision:
                latest_x = input[0][:, -1:, :, :]
                if self.inverse:
                    latest_x = self.scaler.inverse_transform(latest_x)
                predict_y = predict + latest_x.repeat(1, predict.size(1), 1, 1)
                loss = self.loss(predict_y, real_val)
            else:
                loss = self.loss(predict, real_val)
                predict_y = predict
            mae, mape, rmse = self._metric(predict_y, real_val)

        return loss.item(), mae, mape, rmse

    def eval_raw(self, input, real_val):
        self.model.eval()
        predict = self._forward(input)
        loss = self.loss(predict, real_val)
        mae, mape, rmse = self._metric(predict, real_val)
        return loss.item(), mae, mape, rmse

    def eval1(self, input, real_val):
        self.model.eval()
        predict = self._forward(input)
        if self.args.use_horizon_weight:
            H = predict.size(1)
            mode = self.args.horizon_weight_mode
            if mode == "linear":
                w_end = float(self.args.horizon_weight_end)
                w = torch.linspace(1.0, w_end, steps=H, device=predict.device)
            elif mode == "exp":
                gamma = float(self.args.horizon_weight_gamma)
                w = gamma ** torch.arange(H, device=predict.device)
            else:
                w = torch.ones(H, device=predict.device)
            loss = 0.0
            for h in range(H):
                loss = loss + w[h] * self.loss(predict[:, h:h + 1], real_val[:, h:h + 1])
            loss = loss / w.sum()
        else:
            loss = self.loss(predict, real_val)
        mae, mape, rmse = self._metric(predict, real_val)
        return loss.item(), mae, mape, rmse


def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_num, trainable_num

CONTRACT_KEYS = ('dataset_name', 'input_length', 'predict_length', 'in_dim', 'pre_dim',
                 'num_layers', 'hid_dim', 'tau', 'fusion_variant', 'rank_ratio',
                 'lowrank_mode', 'proxy_mode', 'use_delta_supervision', 'delta_restore', 'absolute_mode',
                 'use_moe_last', 'moe_mode', 'moe_scope', 'moe_experts', 'moe_alpha',
                 'moe_gate_temp', 'train_ratio', 'test_ratio')

def checkpoint_contract(args, scaler):
    import hashlib
    result = {key: getattr(args, key, None) for key in CONTRACT_KEYS}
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
        if args.delta_restore == 'canonical':
            raise ValueError('Canonical R1 evaluation requires a checkpoint contract; historical checkpoints must use --delta_restore legacy')
        getLogger().warning('Historical checkpoint has no contract: provenance is unverified')
        return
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


def main():
    set_random_seed(seed_value)

    if args.load_expid is None:
        #expid = time.strftime("%m%d%H%M", time.localtime())
        expid = datetime.now().strftime("%m%d%H%M%S_%f")
    else:
        expid = args.load_expid

    inverse = args.no_inverse
    args.cache_data_path = 'datasets'
    
    if os.path.exists(f'./configurations/{args.config_file}'):
        with open(f'./configurations/{args.config_file}', 'r') as f:
            x = json.load(f)
            data_config = x['data_config']
            model_config = x['model_config']
            training_config = x['training_config']

            args.dataset_name =data_config['dataset_name']
            args.slice_size_per_day = data_config['slice_size_per_day']
            args.in_dim = data_config['in_dim']
            args.pre_dim = data_config['pre_dim']
            args.input_length = data_config['input_length']
            args.predict_length = data_config['predict_length']
            args.train_ratio = data_config['train_ratio']
            args.test_ratio = data_config['test_ratio']
            #args.eval_mask = training_config['eval_mask']
            
            args.M = model_config['M']
            args.hid_dim = model_config['hid_dim']
            args.n_heads = model_config['n_heads']
            args.modelid = args.modelid or model_config.get('modelid', 'CLRFNet')
            if args.modelid == 'TLASTp1':
                args.modelid = 'CLRFNet'
            args.num_layers = args.num_layers if args.num_layers is not None else model_config['num_layers']
            args.tau = model_config['tau']
            args.d_out = model_config['d_out']
            args.emb_dropout = model_config['emb_dropout']
            args.se_emb_dropout = model_config['se_emb_dropout']
            args.te_emb_dropout = model_config['te_emb_dropout']
            args.tle_emb_dropout = model_config['tle_emb_dropout']

            args.use_horizon_weight = training_config['use_horizon_weight']
            args.horizon_weight_mode = training_config['horizon_weight_mode']
            args.horizon_weight_end = training_config['horizon_weight_end']
            args.horizon_weight_gamma = training_config['horizon_weight_gamma']
            args.use_moe_decoder = training_config['use_moe_decoder']
            args.moe_experts = training_config['moe_experts']
            #args.moe_layers = training_config['moe_layers']
            #args.moe_topk = training_config['moe_topk']
            #args.capacity_factor = training_config['capacity_factor']
            #args.moe_noisy_std = training_config['moe_noisy_std']
            #args.moe_balance_coef = training_config['moe_balance_coef']
            args.moe_gate_temp = training_config['moe_gate_temp']
            args.moe_alpha = training_config['moe_alpha']
            args.moe_mode = cli_values['moe_mode'] or training_config['moe_mode']
            args.use_moe_last = (args.use_moe_last if args.use_moe_last is not None
                                 else training_config['use_moe_last'])
            args.moe_scope = training_config['moe_scope']



            args.use_delta_supervision = (
                args.use_delta_supervision if args.use_delta_supervision is not None
                else training_config['use_delta_supervision']
            )
            args.use_ms_tlae = training_config['use_ms_tlae']
            args.lags_short = training_config['lags_short']
            #args.medius = training_config['medius']
            args.lags_long = training_config['lags_long']
            args.lag_fusion = training_config['lag_fusion']
            config_adaptive = training_config['use_adaptive_proxy']
            if args.proxy_mode is None:
                if args.use_adaptive_proxy is None:
                    args.proxy_mode = 'adaptive' if config_adaptive else 'fixed'
                else:
                    args.proxy_mode = 'adaptive' if args.use_adaptive_proxy else 'fixed'
            args.use_adaptive_proxy = int(args.proxy_mode == 'adaptive')
            args.use_robust_loss = training_config['use_robust_loss']
            args.use_lowrank_fusion = (
                args.use_lowrank_fusion if args.use_lowrank_fusion is not None
                else training_config['use_lowrank_fusion']
            )
            args.lowrank_mode = args.lowrank_mode or training_config['lowrank_mode']
            args.rank_ratio = (args.rank_ratio if args.rank_ratio is not None
                               else training_config.get('rank_ratio', 0.25))
            args.fusion_variant = args.fusion_variant or training_config.get('fusion_variant', 'legacy')
            if args.fusion_variant != 'legacy':
                args.use_lowrank_fusion = int(args.fusion_variant not in {'none', 'norm_only'})
                args.no_clrf_keep_norm = int(args.fusion_variant == 'norm_only')
                args.lowrank_mode = 'concat'
                if args.fusion_variant in {'concat_mlp', 'full_rank'}:
                    args.rank_ratio = 1.0
            args.device = args.device or training_config.get('device', 'cuda:0')
            args.epochs = args.epochs if args.epochs is not None else training_config.get('epochs', 100)
            args.eval_mask = (args.eval_mask if args.eval_mask is not None
                              else training_config.get('eval_mask', 0))
            args.return_att = (args.return_att if args.return_att is not None
                               else model_config.get('return_att', 0))

    else:
        print('there is no config file!')
        raise NotImplementedError('no config file!')

    # Consistent precedence: explicit CLI > JSON > parser default.
    for section in (data_config, model_config, training_config):
        for key, value in section.items():
            if key in cli_values and key not in {'modelid', 'fusion_variant', 'proxy_mode',
                    'use_adaptive_proxy', 'use_lowrank_fusion', 'no_clrf_keep_norm',
                    'rank_ratio', 'lowrank_mode', 'delta_restore'}:
                setattr(args, key, cli_values[key] if key in cli_keys else value)
    args.delta_restore = cli_values['delta_restore'] or training_config.get('delta_restore', 'legacy')
    if args.fusion_variant != 'legacy':
        args.use_lowrank_fusion = int(args.fusion_variant not in {'none', 'norm_only'})
        args.no_clrf_keep_norm = int(args.fusion_variant == 'norm_only')
        args.lowrank_mode = 'concat'
        if args.fusion_variant in {'full_rank', 'concat_mlp'}:
            args.rank_ratio = 1.0
    args.lags_medium = training_config.get('lags_medium', [6, 12])
    if args.use_delta_supervision and not inverse:
        raise ValueError('Delta supervision requires original-unit restoration; omit --no_inverse')
    if args.ckpt and not os.path.isfile(args.ckpt):
        raise FileNotFoundError(args.ckpt)

    if args.gpu is not None:
        if args.gpu < 0:
            raise ValueError(f'--gpu must be a non-negative integer, got {args.gpu}')
        args.device = f'cuda:{args.gpu}'
    device = torch.device(args.device)
    effective_config = {
        'dataset': args.dataset_name,
        'model': args.modelid,
        'seed': args.seed,
        'gpu': args.gpu,
        'device': args.device,
        'epochs': args.epochs,
        'input_length': args.input_length,
        'predict_length': args.predict_length,
        'pre_dim': args.pre_dim,
        'num_layers': args.num_layers,
        'use_lowrank_fusion': int(args.use_lowrank_fusion),
        'no_clrf_keep_norm': int(args.no_clrf_keep_norm),
        'rank_ratio': args.rank_ratio,
        'lowrank_mode': args.lowrank_mode,
        'fusion_variant': args.fusion_variant,
        'proxy_mode': args.proxy_mode,
        'use_delta_supervision': int(args.use_delta_supervision),
        'use_moe_last': int(args.use_moe_last),
        'save_output': int(args.save_output),
        'save_representations': int(args.save_representations),
        'representation_max_samples': int(args.representation_max_samples),
    }
    effective_config.update(vars(args))
    print('[EFFECTIVE_CONFIG] ' + json.dumps(effective_config, sort_keys=True))


    save_path = f'./EXP_experiments/{args.modelid}/{args.dataset_name}/{args.modelid}_{args.dataset_name}_{args.input_length}to{args.predict_length}_exp' + str(
        expid) + "/"
    log_path = save_path

    if args.load_expid is None:
        log_filename = f'{args.modelid}_{args.dataset_name}_{args.input_length}to{args.predict_length}_exp{expid}.log'
    else:
        #current = time.strftime("%m%d%H%M", time.localtime())
        current = datetime.now().strftime("%m%d%H%M%S_%f")

        log_filename = f'{args.modelid}_{args.dataset_name}_{args.input_length}to{args.predict_length}_exp{expid}_load_ON{current}.log'
    
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    logger = get_logger(log_path, log_filename)
    exp_name = f'{args.modelid}_{args.dataset_name}'
    logger.info(exp_name)

    if args.load_expid is None:
        with open(f'{save_path}/config.pkl','wb') as f:
            pickle.dump(args,f)
        with open(f'{save_path}/config.json','w') as f:
            json.dump(vars(args), f)
    
    
    dataloader, num_nodes, scaler, num_test_samples = datasets_utils.load_dataset(args, logger)
    dataloader['num_test_samples'] = num_test_samples  # Retain the unpadded test sample count for output export.

    # Save the data loaders and scaler for reproducibility.
    with open(os.path.join(save_path, "dataloader.pkl"), "wb") as f:
        pickle.dump(dataloader, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(os.path.join(save_path, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)


    args.num_nodes = num_nodes
    args.prob_factor = 5
    torch.cuda.empty_cache()

    logger.info(args)
    logger.info(args.note)

    engine = trainer(scaler= scaler, device=device, args=args, inverse=inverse)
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
                fusion_variant=np.asarray(args.fusion_variant),
                checkpoint=np.asarray(os.path.abspath(ckpt_path)),
            )
            np.savez_compressed(representation_path, **representation_payload)
            logger.info(
                '[REPRESENTATION] saved %d samples and %d layers to %s',
                representation_sample_count, len(representation_layers), representation_path
            )
        all_amae, all_amape, all_armse = [], [], []
        MAE_list, MAPE_list, RMSE_list = [], [], []

        inverse = args.no_inverse  # Retain the configured inverse-transformation behavior.
        for feature_idx in range(args.pre_dim):
            amae, amape, armse = [], [], []
            pred_feature = yhat[..., feature_idx]
            real_feature = realy[..., feature_idx]
            for i in range(args.predict_length):
                if inverse:
                    pred = (scaler.inverse_delta(pred_feature[:, i])
                        if args.use_delta_supervision and args.delta_restore == 'canonical'
                        else scaler.inverse_transform(pred_feature[:, i]))
                    if args.use_delta_supervision:
                        latest_x_tiled = latest_x[:, 0, :, feature_idx]
                        latest_x_tiled = scaler.inverse_transform(latest_x_tiled)
                        pred = pred + latest_x_tiled
                else:
                    pred = pred_feature[:, i]
                    if args.use_delta_supervision:
                        latest_x_tiled = latest_x[:, 0, :, feature_idx]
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

    # engine.model.load_state_dict(torch.load(save_path + "best.pth"))
    # engine.model.eval()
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

            # preds, latest_x = engine.test(testx)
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

    # Optional CPU memory statistics.
    # print(f"[CPU] RSS memory           : {process.memory_info().rss / 1024**2:.2f} MB")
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

            if inverse:
                pred = (scaler.inverse_delta(pred_feature[:, i])
                        if args.use_delta_supervision and args.delta_restore == 'canonical'
                        else scaler.inverse_transform(pred_feature[:, i]))
                if args.use_delta_supervision:
                    latest_x_tiled = latest_x[:,0,:,feature_idx]
                    latest_x_tiled = scaler.inverse_transform(latest_x_tiled)
                    pred = pred + latest_x_tiled
            else:
                pred = pred_feature[:, i]
                if args.use_delta_supervision:
                    latest_x_tiled = latest_x[:,0,:,feature_idx]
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
            use_delta_supervision=np.array(args.use_delta_supervision),
        )
        logger.info(f'output npz saved: {output_path}')


if __name__ == "__main__":
    t1 = time.time()
    main()
    print("Total time spent: {:.4f}".format(time.time() - t1))
