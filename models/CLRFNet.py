"""Full CLRF-Net: encoding, TCN, adaptive proxies, shared CLRF, last-slice Soft-MoE, direct Delta heads."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from math import sqrt
from functools import partial

class LowRankFusion(nn.Module):

    def __init__(self, hid_dim, rank_ratio, dropout=0.1, mode='concat'):
        super().__init__()
        self.mode = mode
        if not 0 < rank_ratio <= 1:
            raise ValueError(f'rank_ratio must be in (0, 1], got {rank_ratio}')
        self.rank = max(1, int(round(hid_dim * rank_ratio)))
        self.reduce = nn.Linear(hid_dim * 2, self.rank)
        self.expand = nn.Linear(self.rank, hid_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hid_dim)
        self.act = nn.GELU()

    def forward(self, current, prev):
        x = torch.cat([current, prev], dim=-1)
        z = self.act(self.reduce(x))
        z = self.expand(z)
        return self.norm(current + self.dropout(z))

class MinimalMoEFFN(nn.Module):

    def __init__(self, d_model: int, d_ff: int, num_experts: int=4, dropout: float=0.1, gate_temperature: float=1.0, mode: str='soft', alpha: float=0.5):
        super().__init__()
        assert mode in ('soft', 'switch')
        self.d_model = d_model
        self.num_experts = num_experts
        self.temp = gate_temperature
        self.mode = mode
        self.alpha = alpha
        self.router = nn.Linear(d_model, num_experts)

        def make_expert():
            return nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.LayerNorm(d_model))
        self.experts = nn.ModuleList([make_expert() for _ in range(num_experts)])
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 4:
            B, T, N, D = x.shape
            tokens = x.reshape(B * T * N, D)
        elif x.dim() == 3:
            B, N, D = x.shape
            tokens = x.reshape(B * N, D)
            T = 1
        else:
            raise ValueError(f'Expect (B,T,N,D) or (B,N,D), got {x.shape}')
        logits = self.router(tokens) / max(self.temp, 1e-06)
        probs = F.softmax(logits, dim=-1)
        outs = []
        for e in range(self.num_experts):
            outs.append(self.experts[e](tokens))
        stacked = torch.stack(outs, dim=-1)
        y = (stacked * probs.unsqueeze(1)).sum(dim=-1)
        y = y.reshape(*orig_shape)
        y = self.out_drop(y)
        if y.shape == x.shape:
            y = x * (1.0 - self.alpha) + y * self.alpha
        with torch.no_grad():
            gate_mean = F.softmax(logits, dim=-1).mean(dim=0)
        aux = {'gate_mean': gate_mean}
        return (y, aux)

class time_wise_predictor(nn.Module):

    def __init__(self, num_nodes, input_length, predict_length, in_dim, pre_dim, num_of_filters=128, activation='gelu'):
        super(time_wise_predictor, self).__init__()
        self.num_nodes = num_nodes
        self.input_length = input_length
        self.in_dim = in_dim
        self.pre_dim = pre_dim
        self.predict_length = predict_length
        assert activation in ['gelu', 'relu']
        self.predict_unit = nn.Sequential(nn.Linear(input_length * in_dim, num_of_filters), nn.GELU() if activation == 'gelu' else nn.ReLU())
        self.predict_unit_list = nn.ModuleList([nn.Linear(num_of_filters, pre_dim) for _ in range(predict_length)])

    def forward(self, data):
        data = rearrange(data, 'b t n c -> b n (t c)')
        data = self.predict_unit(data)
        need_concat = []
        B, N, _ = data.shape
        for j in range(self.predict_length):
            unit_out = self.predict_unit_list[j](data)
            unit_out = rearrange(unit_out, 'b n c -> b 1 n c')
            need_concat.append(unit_out)
        final_out = torch.cat(need_concat, dim=1)
        return final_out

class getTimeLagEmbedding(nn.Module):

    def __init__(self, in_dim, out_dim, emb_dropout=0.1):
        super().__init__()
        self.time_lag_mlp = nn.Sequential(nn.Linear(in_dim, in_dim), nn.ReLU(), nn.Linear(in_dim, out_dim))
        self.dropout = nn.Dropout(emb_dropout)

    def forward(self, time_emb, ref_emb):
        time_lag_emb = self.time_lag_mlp(time_emb - ref_emb)
        time_lag_emb = self.dropout(time_lag_emb)
        return time_lag_emb

class getTimeEmbedding(nn.Module):

    def __init__(self, hid_dim, slice_size_per_day, emb_dropout=0.1):
        super().__init__()
        self.time_in_day_embedding = nn.Embedding(slice_size_per_day, hid_dim)
        self.day_in_week_embedding = nn.Embedding(7, hid_dim)
        self.dropout = nn.Dropout(emb_dropout)

    def forward(self, time_data):
        t_hour = time_data[..., 0:1]
        t_day = time_data[..., 1:2]
        time_in_day_emb = self.time_in_day_embedding(t_hour)
        day_in_week_emb = self.day_in_week_embedding(t_day)
        time_emb = time_in_day_emb + day_in_week_emb
        time_emb = self.dropout(time_emb)
        return time_emb

class getSpatialEmbedding(nn.Module):

    def __init__(self, hid_dim, num_nodes, emb_dropout=0.1):
        super().__init__()
        self.spatial_embedding = nn.Embedding(num_nodes, hid_dim)
        self.dropout = nn.Dropout(emb_dropout)

    def forward(self, x, spatial_indexs=None):
        if spatial_indexs is None:
            batch, _, num_nodes, _ = x.shape
            spatial_indexs = torch.LongTensor(torch.arange(num_nodes)).to(x.device)
        spatial_emb = self.spatial_embedding(spatial_indexs).unsqueeze(0).unsqueeze(1)
        spatial_emb = self.dropout(spatial_emb)
        return spatial_emb

class DataEncoding(nn.Module):

    def __init__(self, in_dim, hid_dim, hasCross=True, activation='relu'):
        super().__init__()
        assert activation in ['gelu', 'relu']
        in_units = in_dim * 2 if hasCross else in_dim
        self.hasCross = hasCross
        self.linear1 = nn.Linear(in_units, hid_dim)
        self.activation = nn.GELU() if activation == 'gelu' else nn.ReLU()
        self.linear2 = nn.Linear(hid_dim, hid_dim)

    def forward(self, x, latestX):
        if self.hasCross:
            data = torch.cat([x, latestX], dim=-1)
        else:
            data = x
        data = self.linear1(data)
        data = self.activation(data)
        data = self.linear2(data)
        return data

class AdaptiveSpatialProxyAttention(nn.Module):

    def __init__(self, hid_dim, num_heads, num_nodes, dropout=0.1, att_dropout=0.1, activation='relu', proxy_min=4, proxy_max=16, proxy_mode='adaptive', mask_temperature=0.5):
        super().__init__()
        self.tau_node2proxy = 0.7
        self.tau_proxy2node = 0.7
        self.reg_lambda = 0.0001
        self.hid_dim = hid_dim
        self.num_heads = num_heads
        self.num_nodes = num_nodes
        self.dropout = dropout
        self.att_dropout = att_dropout
        self.activation = activation
        D = self.hid_dim
        self.to_qkv = nn.Linear(D, 3 * D, bias=False)
        self.to_qkv_proxy = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D)
        self.proxy_min = proxy_min
        self.proxy_max = proxy_max
        self.proxy_mode = proxy_mode
        self.mask_temperature = mask_temperature
        if self.proxy_mode not in {'adaptive', 'fixed'}:
            raise ValueError(f"proxy_mode must be 'adaptive' or 'fixed', got {proxy_mode}")
        if not 1 <= self.proxy_min <= self.proxy_max:
            raise ValueError('proxy bounds must satisfy 1 <= proxy_min <= proxy_max')
        self.readout = nn.Linear(self.num_nodes, self.proxy_max, bias=False)
        self.proxy_gate = nn.Sequential(nn.Linear(D, D // 2), nn.ReLU(), nn.Linear(D // 2, 1), nn.Sigmoid())

    def _proxy_mask(self, proxy_gate_node: torch.Tensor):
        """Build a differentiable proxy mask and a hard count for logging.

        Converting the gate to ``float``/``int`` detaches it from autograd.  The
        corrected implementation learns a soft prefix mask over ``proxy_max``
        slots during training while retaining an interpretable integer count.
        """
        batch_size = proxy_gate_node.shape[0]
        gate = proxy_gate_node.mean(dim=(1, 2))
        continuous_count = self.proxy_min + (self.proxy_max - self.proxy_min) * gate
        positions = torch.arange(1, self.proxy_max + 1, device=proxy_gate_node.device, dtype=proxy_gate_node.dtype).unsqueeze(0)
        mask = torch.sigmoid((continuous_count.unsqueeze(1) + 0.5 - positions) / self.mask_temperature)
        count = continuous_count.round().clamp(self.proxy_min, self.proxy_max).long()
        return (mask, count)

    def forward(self, Z: torch.Tensor):
        B, T, N, D = Z.shape
        latest = Z[:, -1]
        proxy_gate_node = self.proxy_gate(latest)
        proxy_mask, proxy_count = self._proxy_mask(proxy_gate_node)
        proxy = latest.permute(0, 2, 1)
        proxy = self.readout(proxy)
        proxy = proxy.permute(0, 2, 1)
        H_out = []
        reg_proxy = Z.new_tensor(0.0)
        proxy_entropy_acc = Z.new_tensor(0.0)
        proxy_util_acc = Z.new_zeros(self.proxy_max)
        for i in range(T):
            nodes = Z[:, i]
            q_p, _, _ = torch.chunk(self.to_qkv_proxy(proxy), 3, dim=-1)
            _, k_n, v_n = torch.chunk(self.to_qkv(nodes), 3, dim=-1)
            scores_np = torch.matmul(q_p, k_n.transpose(-1, -2)) / (D ** 0.5 * self.tau_node2proxy)
            att1 = torch.softmax(scores_np, dim=-1)
            u = torch.matmul(att1, v_n)
            u = u * proxy_mask.unsqueeze(-1)
            q_n, _, _ = torch.chunk(self.to_qkv(nodes), 3, dim=-1)
            _, k_p, v_p = torch.chunk(self.to_qkv_proxy(u), 3, dim=-1)
            scores_pn = torch.matmul(q_n, k_p.transpose(-1, -2)) / (D ** 0.5 * self.tau_proxy2node)
            scores_pn = scores_pn + torch.log(proxy_mask.unsqueeze(1).clamp_min(1e-06))
            att2 = torch.softmax(scores_pn, dim=-1)
            h = torch.matmul(att2, v_p)
            utilization = att2.mean(dim=1)
            target = proxy_mask / proxy_mask.sum(dim=-1, keepdim=True).clamp_min(1e-06)
            reg_proxy = reg_proxy + self.reg_lambda * (utilization - target).pow(2).mean()
            proxy_entropy_acc = proxy_entropy_acc + (-(att2 * (att2 + 1e-12).log()).sum(dim=-1)).mean()
            proxy_util_acc = proxy_util_acc + utilization.mean(dim=0)
            H_out.append(h)
        H = torch.stack(H_out, dim=1)
        H = self.proj(H)
        steps = float(T)
        mean_utilization = proxy_util_acc / steps
        aux = {'reg_proxy': reg_proxy / steps, 'proxy_entropy': proxy_entropy_acc / steps, 'proxy_util_std': mean_utilization.std(), 'proxy_util_mean': mean_utilization.mean(), 'P': proxy_count, 'P_mean': proxy_count.float().mean(), 'proxy_mask': proxy_mask, 'proxy_gate': proxy_gate_node}
        return (H, aux)

class Model(nn.Module):

    def __init__(self, args):
        super().__init__()
        required = dict(att_type='proxy', proxy_mode='adaptive', fusion_variant='clrf', lowrank_mode='concat', rank_ratio=0.25, use_lowrank_fusion=1, use_moe_last=1, moe_mode='soft', moe_scope='last', use_delta_supervision=1, use_ms_tlae=0, use_moe_decoder=0)
        for key, value in required.items():
            if getattr(args, key, None) != value:
                raise ValueError(f'Full CLRF-Net requires {key}={value}')
        if args.tau <= 0:
            raise ValueError('Full CLRF-Net requires the temporal convolution')
        self.input_length = args.input_length
        self.predict_length = args.predict_length
        self.in_dim = args.in_dim
        self.pre_dim = args.pre_dim
        self.num_nodes = args.num_nodes
        self.tau = args.tau
        self.useTCN = self.tau > 0
        self.hid_dim = args.hid_dim
        self.n_heads = args.n_heads
        self.M = args.M
        self.d_out = args.d_out
        self.query_cross_time = bool(args.query_cross_time)
        self.return_att = bool(args.return_att)
        self.capture_representations = False
        self.last_representations = None
        self.num_layers = args.num_layers
        self.norm_flag = args.norm_flag
        self.att_type = args.att_type
        self.activation_data = args.activation_data
        self.activation_enc = args.activation_enc
        self.activation_dec = args.activation_dec
        self.emb_dropout = args.emb_dropout
        self.te_emb_dropout = args.te_emb_dropout
        self.se_emb_dropout = args.se_emb_dropout
        self.tle_emb_dropout = args.tle_emb_dropout
        self.enc_dropout = args.enc_dropout
        self.att_dropout = args.att_dropout
        self.prob_factor = args.prob_factor
        self.slice_size_per_day = args.slice_size_per_day
        self.use_moe_decoder = args.use_moe_decoder
        self.moe_experts = args.moe_experts
        self.use_delta_supervision = args.use_delta_supervision
        self.absolute_mode = getattr(args, 'absolute_mode', 'residual')
        if self.absolute_mode == 'direct' and self.use_delta_supervision:
            raise ValueError('Direct absolute requires use_delta_supervision=0')
        self.use_ms_tlae = args.use_ms_tlae
        self.proxy_mode = args.proxy_mode
        self.use_adaptive_proxy = self.att_type == 'proxy'
        assert self.att_type in ['proxy', 'prob', 'full', 'difformer']
        assert self.norm_flag in ['none', 'first', 'after']
        self.data_encoding = DataEncoding(self.in_dim, self.hid_dim, True, activation=self.activation_data)
        self.x_dropout = nn.Dropout(p=self.emb_dropout)
        self.getTemb = getTimeEmbedding(self.hid_dim, self.slice_size_per_day, self.te_emb_dropout)
        self.get_xTimeLagEmb = getTimeLagEmbedding(self.hid_dim, self.hid_dim, self.tle_emb_dropout)
        self.getSemb = getSpatialEmbedding(self.hid_dim, self.num_nodes, self.se_emb_dropout)
        tcn_pad_l, tcn_pad_r = (self.tau - 2, 1)
        self.padding = nn.ReplicationPad2d((tcn_pad_l, tcn_pad_r, 0, 0))
        self.time_conv = nn.Conv2d(self.hid_dim, self.hid_dim, (1, self.tau))
        self.spatial_agg_list = nn.ModuleList([AdaptiveSpatialProxyAttention(hid_dim=self.hid_dim, num_heads=self.n_heads, num_nodes=self.num_nodes, dropout=self.enc_dropout, att_dropout=self.att_dropout, activation=self.activation_enc, proxy_mode=self.proxy_mode) for _ in range(self.num_layers)])
        self.time_wise_predictor = time_wise_predictor(self.num_nodes, self.input_length, self.predict_length, self.hid_dim, pre_dim=self.pre_dim, num_of_filters=self.d_out, activation=self.activation_dec)
        self.use_moe_last = args.use_moe_last
        moe_mode = args.moe_mode
        moe_alpha = float(args.moe_alpha)
        moe_temp = float(args.moe_gate_temp)
        self.moe_last = MinimalMoEFFN(d_model=self.hid_dim, d_ff=4 * self.hid_dim, num_experts=self.moe_experts, dropout=self.enc_dropout, gate_temperature=moe_temp, mode=moe_mode, alpha=moe_alpha)
        self.moe_scope = args.moe_scope
        self.fusion_variant = getattr(args, 'fusion_variant', 'legacy') or 'legacy'
        variants = {'legacy', 'clrf', 'none', 'norm_only', 'addition', 'concat_mlp', 'gated', 'full_rank', 'matched_add'}
        if self.fusion_variant not in variants:
            raise ValueError(f'Unsupported fusion_variant: {self.fusion_variant}')
        self.use_lowrank_fusion = bool(args.use_lowrank_fusion)
        self.no_clrf_keep_norm = bool(args.no_clrf_keep_norm)
        self.use_lowrank_fusion = self.fusion_variant not in {'none', 'norm_only'}
        self.no_clrf_keep_norm = self.fusion_variant == 'norm_only'
        ratio = 1.0 if self.fusion_variant in {'concat_mlp', 'full_rank'} else args.rank_ratio
        mode = args.lowrank_mode if self.fusion_variant == 'legacy' else 'concat'
        self.lowrank_fusion = LowRankFusion(hid_dim=self.hid_dim, rank_ratio=ratio, dropout=self.enc_dropout, mode=mode)

    def forward(self, x):
        x, x_time = x
        B, T, N, _ = x.shape
        assert x.shape[-1] == self.in_dim
        latestX = x[:, -1:, :, :]
        latestX_tiled = latestX.repeat(1, self.predict_length, 1, 1)
        latestX_for_enc = latestX.repeat(1, self.input_length, 1, 1)
        data = self.data_encoding(x, latestX_for_enc)
        data = self.x_dropout(data)
        x_time_emb = self.getTemb(x_time)
        data = data + x_time_emb
        x_time_lag_emb = self.get_xTimeLagEmb(x_time_emb[:, -1:], x_time_emb)
        data = data + x_time_lag_emb
        x_spa_emb = self.getSemb(data)
        data = data + x_spa_emb
        data = data.transpose(1, 3)
        if self.tau > 1:
            data = self.padding(data)
        data = self.time_conv(data)
        data = data.transpose(1, 3)
        assert data.shape[1] == self.input_length
        skip = data
        captured_layers = [data.detach().clone()] if self.capture_representations else None
        captured_spatial = [] if self.capture_representations else None
        A_list = []
        proxy_gate_list = []
        for i in range(self.num_layers):
            previous = data
            data, aux = self.spatial_agg_list[i](data)
            if aux is not None and 'proxy_gate' in aux:
                proxy_gate_list.append(aux['proxy_gate'])
            A_list.append(aux)
            if captured_spatial is not None:
                captured_spatial.append(data.detach().clone())
            data = self.lowrank_fusion(data, previous)
            if captured_layers is not None:
                captured_layers.append(data.detach().clone())
        data = data + skip
        z_last, aux_moe = self.moe_last(data[:, -1:, :, :])
        data = torch.cat([data[:, :-1, :, :], z_last], dim=1)
        if self.return_att:
            A_list.append(aux_moe)
        if captured_layers is not None:
            self.last_representations = captured_layers
            self.last_spatial_representations = captured_spatial
        y_hat = self.time_wise_predictor(data)
        return (y_hat, A_list)
