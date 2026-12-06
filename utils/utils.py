import numpy as np
import torch
import math
from logging import getLogger

def huber_loss(preds, labels, delta=1.0):
    residual = torch.abs(preds - labels)
    condition = torch.le(residual, delta)
    small_res = 0.5 * torch.square(residual)
    large_res = delta * residual - 0.5 * delta * delta
    return torch.mean(torch.where(condition, small_res, large_res))


def masked_huber_loss(preds, labels, delta=1.0, null_val=np.nan, mask_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if not np.isnan(mask_val):
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    residual = torch.abs(preds - labels)
    condition = torch.le(residual, delta)
    small_res = 0.5 * torch.square(residual)
    large_res = delta * residual - 0.5 * delta * delta
    loss = torch.where(condition, small_res, large_res)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def mae(preds,labels):
    loss = torch.mean(torch.abs(preds - labels))
    return loss
def mse(preds,labels):
    loss = torch.mean(torch.square(preds - labels))
    return loss
def rmse(preds,labels):
    loss = torch.mean(torch.square(preds - labels))
    return loss**0.5



def masked_mae_torch(preds, labels, null_val=np.nan, mask_val=np.nan, reduce=True):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if not np.isnan(mask_val):
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    if reduce:
        return torch.mean(loss)
    else:
        return loss


def masked_mape_torch(preds, labels, null_val=np.nan, mask_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if not np.isnan(mask_val):
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs((preds - labels) / labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mse_torch(preds, labels, null_val=np.nan, mask_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    if not np.isnan(mask_val):
        mask &= labels.ge(mask_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.square(torch.sub(preds, labels))
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_rmse_torch(preds, labels, null_val=np.nan, mask_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    return torch.sqrt(masked_mse_torch(preds=preds, labels=labels,
                                       null_val=null_val, mask_val=mask_val))

def metric_torch(predict, real, mask_val=-1):
    if mask_val == -1:
        nmae = mae(predict, real).item()
        nrmse = rmse(predict, real).item()
        mape = masked_mape_torch(predict, real, 0.0).item()
    elif mask_val == 0:
        nmae = masked_mae_torch(predict, real, 0.0).item()
        nrmse = masked_rmse_torch(predict, real, 0.0).item()
        mape = masked_mape_torch(predict, real, 0.0).item()
    elif mask_val > 0:
        nmae = masked_mae_torch(predict, real, 0.0, mask_val).item() #mask_eval
        nrmse = masked_rmse_torch(predict, real, 0.0, mask_val).item()
        mape = masked_mape_torch(predict, real, 0.0, mask_val).item()
    return nmae, mape, nrmse

def mae_np(preds,labels):
    loss = np.mean(np.abs(preds - labels))
    return loss
def mse_np(preds,labels):
    loss = np.mean(np.square(preds - labels))
    return loss
def rmse_np(preds,labels):
    loss = np.mean(np.square(preds - labels))
    return loss**0.5

def masked_mape_np(y_pred, y_true, null_val=np.nan, mask_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        if not np.isnan(mask_val):
            mask &= np.greater_equal(y_true, mask_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(y_pred, y_true).astype('float32'),
                      y_true))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape)

def masked_mae_np(y_pred, y_true, null_val=np.nan, mask_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        if not np.isnan(mask_val):
            mask &= np.greater_equal(y_true, mask_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(y_pred, y_true).astype('float32'))
        mae = np.nan_to_num(mask * mae)
        return np.mean(mae)

def masked_mse_np(y_pred, y_true, null_val=np.nan, mask_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        if not np.isnan(mask_val):
            mask &= np.greater_equal(y_true, mask_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mse = np.square(np.subtract(y_pred, y_true).astype('float32'))
        mse = np.nan_to_num(mask * mse)
        return np.mean(mse)

def masked_rmse_np(y_pred, y_true, null_val=np.nan, mask_val=np.nan):
    return np.sqrt(masked_mse_np(y_pred=y_pred, y_true=y_true,
                                       null_val=null_val, mask_val=mask_val))


def masked_metric_np(predict, real, mask_val=-1):
    print('in metric_np MASK:',mask_val)
    if mask_val == -1:
        nmae = mae_np(predict, real).item()
        nrmse = rmse_np(predict, real).item()
        mape = masked_mape_np(predict, real, 0.0).item()
    elif mask_val == 0:
        nmae = masked_mae_np(predict, real, 0.0).item()
        nrmse = masked_rmse_np(predict, real, 0.0).item()
        mape = masked_mape_np(predict, real, 0.0).item()
    elif mask_val > 0:
        nmae = masked_mae_np(predict, real, 0.0, mask_val).item()
        nrmse = masked_rmse_np(predict, real, 0.0, mask_val).item()
        mape = masked_mape_np(predict, real, 0.0, mask_val).item()
    return nmae, mape, nrmse



class Scheduler:
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 param_group_field: str,
                 noise_range_t=None,
                 noise_type='normal',
                 noise_pct=0.67,
                 noise_std=1.0,
                 noise_seed=None,
                 initialize: bool = True):
        self.optimizer = optimizer
        self.param_group_field = param_group_field
        self._initial_param_group_field = f"initial_{param_group_field}"
        if initialize:
            for i, group in enumerate(self.optimizer.param_groups):
                if param_group_field not in group:
                    raise KeyError(f"{param_group_field} missing from param_groups[{i}]")
                group.setdefault(self._initial_param_group_field, group[param_group_field])
        else:
            for i, group in enumerate(self.optimizer.param_groups):
                if self._initial_param_group_field not in group:
                    raise KeyError(f"{self._initial_param_group_field} missing from param_groups[{i}]")
        self.base_values = [group[self._initial_param_group_field] for group in self.optimizer.param_groups]
        self.metric = None
        self.noise_range_t = noise_range_t
        self.noise_pct = noise_pct
        self.noise_type = noise_type
        self.noise_std = noise_std
        self.noise_seed = noise_seed if noise_seed is not None else 42
        self.update_groups(self.base_values)

    def state_dict(self):
        return {key: value for key, value in self.__dict__.items() if key != 'optimizer'}

    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)

    def get_epoch_values(self, epoch):
        return None

    def get_update_values(self, num_updates):
        return None

    def step(self, epoch, metric=None):
        self.metric = metric
        values = self.get_epoch_values(epoch)
        if values is not None:
            values = self._add_noise(values, epoch)
            self.update_groups(values)

    def step_update(self, num_updates, metric=None):
        self.metric = metric
        values = self.get_update_values(num_updates)
        if values is not None:
            values = self._add_noise(values, num_updates)
            self.update_groups(values)

    def update_groups(self, values):
        if not isinstance(values, (list, tuple)):
            values = [values] * len(self.optimizer.param_groups)
        for param_group, value in zip(self.optimizer.param_groups, values):
            param_group[self.param_group_field] = value

    def _add_noise(self, lrs, t):
        if self.noise_range_t is not None:
            if isinstance(self.noise_range_t, (list, tuple)):
                apply_noise = self.noise_range_t[0] <= t < self.noise_range_t[1]
            else:
                apply_noise = t >= self.noise_range_t
            if apply_noise:
                g = torch.Generator()
                g.manual_seed(self.noise_seed + t)
                if self.noise_type == 'normal':
                    while True:
                        noise = torch.randn(1, generator=g).item()
                        if abs(noise) < self.noise_pct:
                            break
                else:
                    noise = 2 * (torch.rand(1, generator=g).item() - 0.5) * self.noise_pct
                lrs = [v + v * noise for v in lrs]
        return lrs


class CosineLRScheduler(Scheduler):
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 t_initial: int,
                 t_mul: float = 1.,
                 lr_min: float = 0.,
                 decay_rate: float = 1.,
                 warmup_t=0,
                 warmup_lr_init=0,
                 warmup_prefix=False,
                 cycle_limit=0,
                 t_in_epochs=True,
                 noise_range_t=None,
                 noise_pct=0.67,
                 noise_std=1.0,
                 noise_seed=42,
                 initialize=True) -> None:
        super().__init__(
            optimizer, param_group_field="lr",
            noise_range_t=noise_range_t, noise_pct=noise_pct, noise_std=noise_std, noise_seed=noise_seed,
            initialize=initialize)

        assert t_initial > 0
        assert lr_min >= 0
        self._logger = getLogger()
        if t_initial == 1 and t_mul == 1 and decay_rate == 1:
            self._logger.warning("Cosine annealing scheduler will have no effect on the learning "
                                 "rate since t_initial = t_mul = eta_mul = 1.")
        self.t_initial = t_initial
        self.t_mul = t_mul
        self.lr_min = lr_min
        self.decay_rate = decay_rate
        self.cycle_limit = cycle_limit
        self.warmup_t = warmup_t
        self.warmup_lr_init = warmup_lr_init
        self.warmup_prefix = warmup_prefix
        self.t_in_epochs = t_in_epochs
        if self.warmup_t:
            self.warmup_steps = [(v - warmup_lr_init) / self.warmup_t for v in self.base_values]
            super().update_groups(self.warmup_lr_init)
        else:
            self.warmup_steps = [1 for _ in self.base_values]

    def _get_lr(self, t):
        if t < self.warmup_t:
            lrs = [self.warmup_lr_init + t * s for s in self.warmup_steps]
        else:
            if self.warmup_prefix:
                t = t - self.warmup_t

            if self.t_mul != 1:
                i = math.floor(math.log(1 - t / self.t_initial * (1 - self.t_mul), self.t_mul))
                t_i = self.t_mul ** i * self.t_initial
                t_curr = t - (1 - self.t_mul ** i) / (1 - self.t_mul) * self.t_initial
            else:
                i = t // self.t_initial
                t_i = self.t_initial
                t_curr = t - (self.t_initial * i)

            gamma = self.decay_rate ** i
            lr_min = self.lr_min * gamma
            lr_max_values = [v * gamma for v in self.base_values]

            if self.cycle_limit == 0 or (self.cycle_limit > 0 and i < self.cycle_limit):
                lrs = [
                    lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * t_curr / t_i)) for lr_max in lr_max_values
                ]
            else:
                lrs = [self.lr_min for _ in self.base_values]

        return lrs

    def get_epoch_values(self, epoch: int):
        if self.t_in_epochs:
            return self._get_lr(epoch)
        else:
            return None

    def get_update_values(self, num_updates: int):
        if not self.t_in_epochs:
            return self._get_lr(num_updates)
        else:
            return None

    def get_cycle_length(self, cycles=0):
        if not cycles:
            cycles = self.cycle_limit
        cycles = max(1, cycles)
        if self.t_mul == 1.0:
            return self.t_initial * cycles
        else:
            return int(math.floor(-self.t_initial * (self.t_mul ** cycles - 1) / (1 - self.t_mul)))


# robust_horizon_loss.py

class RobustHorizonLoss:
    def __init__(self, recent_k: int = 6, gamma: float = 0.5, min_delta: float = 0.5):
        self.recent_k = int(max(1, recent_k))
        self.gamma = float(max(0.0, gamma))
        self.min_delta = float(max(1e-6, min_delta))

    def _horizon_weights(self, H: int, device) -> torch.Tensor:
        if H <= 1 or self.gamma == 0.0:
            return torch.ones(1, H, 1, 1, device=device)
        w = torch.linspace(1.0, 1.0 + self.gamma, H, device=device)
        return w.view(1, H, 1, 1)

    @staticmethod
    def _huber_elementwise(err: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """
        Elementwise Huber loss:
        if |e| <= δ: 0.5 * e^2
        else:        δ * (|e| - 0.5 * δ)
        The tensor-valued delta can be broadcast to the shape of err.
        """
        abs_err = err.abs()
        # Match the dtype and device of err before broadcasting delta.
        delta = delta.to(dtype=err.dtype, device=err.device)
        small = 0.5 * (err ** 2)
        large = delta * (abs_err - 0.5 * delta)
        return torch.where(abs_err <= delta, small, large)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred/target: (B, H, N, C)
        Return a scalar loss.
        """
        assert pred.shape == target.shape, f"shape mismatch: {pred.shape} vs {target.shape}"
        B, H, N, C = target.shape
        device = target.device

        # 1) Horizon weights.
        W = self._horizon_weights(H, device)  # (1,H,1,1)

        # 2) Adaptive delta from median absolute errors over the first recent_k horizons.
        k = min(self.recent_k, H)
        with torch.no_grad():
            recent_err = (pred[:, :k] - target[:, :k]).abs()    # (B,k,N,C)
            delta = torch.median(recent_err, dim=1).values      # (B,N,C)
            delta = delta.clamp_min(self.min_delta).view(B, 1, N, C)  # Broadcast across H.

        # 3) Elementwise Huber loss without F.huber_loss.
        err = pred - target                                    # (B,H,N,C)
        loss_elem = self._huber_elementwise(err, delta)        # (B,H,N,C)

        # 4) Weighted averaging.
        loss = (W * loss_elem).mean()
        return loss
