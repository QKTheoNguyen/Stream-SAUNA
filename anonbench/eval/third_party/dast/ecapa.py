# Vendored from DAST (https://github.com/monkeyDarefeen/DAST, commit 3047f71),
# file inference/dast_model.py. Copyright (c) 2026 monkey D arefeen, MIT License
# (see LICENSE in this directory).
# Changes: explicit speechbrain imports instead of `import *`, removed commented-out
# code and debug statements, renamed ECAPA_TDNN_test -> DualStreamECAPA. Module
# and parameter names are unchanged so the official checkpoints load as-is.

import torch
from speechbrain.lobes.models.ECAPA_TDNN import (
    AttentiveStatisticsPooling,
    BatchNorm1d,
    Conv1d,
    SERes2NetBlock,
    TDNNBlock,
)
from torch import nn


def resample_tensor(tensor, target_length):
    """Resample (B, D, T) along T: average pooling down, cyclic tiling up."""
    B, D, T = tensor.shape
    if T == target_length:
        return tensor
    if T > target_length:
        base_bin = T // target_length
        extra = T % target_length
        outputs = []
        idx = 0
        for _ in range(target_length - extra):
            outputs.append(tensor[:, :, idx : idx + base_bin].mean(dim=2, keepdim=True))
            idx += base_bin
        for _ in range(extra):
            outputs.append(tensor[:, :, idx : idx + base_bin + 1].mean(dim=2, keepdim=True))
            idx += base_bin + 1
        return torch.cat(outputs, dim=2)
    num_repeats = target_length // T
    remainder = target_length % T
    repeated = tensor.repeat(1, 1, num_repeats) if num_repeats > 0 else tensor.new_empty(B, D, 0)
    return torch.cat([repeated, tensor[:, :, :remainder]], dim=2)


class WeightedLayerSum(nn.Module):
    """Softmax-weighted sum over stacked SSL layer outputs (L, ...)."""

    def __init__(self, num_layers=24):
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.ones(self.num_layers))

    def forward(self, layer_results):
        w = nn.functional.softmax(self.layer_weights, dim=0)
        return (layer_results * w.view((self.num_layers,) + (1,) * (layer_results.dim() - 1))).sum(dim=0)


class DualStreamECAPA(nn.Module):
    """ECAPA-TDNN over fbank, gated frame-wise by a parallel stream over WavLM layers."""

    def __init__(
        self,
        input_size=80,
        lin_neurons=192,
        activation=torch.nn.ReLU,
        channels=(1024, 1024, 1024, 1024, 3072),
        kernel_sizes=(5, 3, 3, 3, 1),
        dilations=(1, 2, 3, 4, 1),
        attention_channels=128,
        res2net_scale=8,
        se_channels=128,
        global_context=True,
        groups=(1, 1, 1, 1, 1),
        dropout=0.3,
    ):
        super().__init__()
        assert len(channels) == len(kernel_sizes) == len(dilations)
        self.channels = channels
        self.blocks = nn.ModuleList()
        self.blocks_features = nn.ModuleList()

        self.blocks.append(
            TDNNBlock(input_size, channels[0], kernel_sizes[0], dilations[0], activation, groups[0], dropout)
        )
        for i in range(1, len(channels) - 1):
            self.blocks.append(
                SERes2NetBlock(
                    channels[i - 1], channels[i], res2net_scale=res2net_scale, se_channels=se_channels,
                    kernel_size=kernel_sizes[i], dilation=dilations[i], activation=activation,
                    groups=groups[i], dropout=dropout,
                )
            )
        for i in range(0, len(channels) - 1):
            self.blocks_features.append(
                SERes2NetBlock(
                    channels[i], channels[i], res2net_scale=res2net_scale, se_channels=se_channels,
                    kernel_size=kernel_sizes[i], dilation=dilations[i], activation=activation,
                    groups=groups[i], dropout=dropout,
                )
            )

        self.mfa = TDNNBlock(
            channels[-2] * (len(channels) - 2), channels[-1], kernel_sizes[-1], dilations[-1],
            activation, groups=groups[-1], dropout=dropout,
        )
        self.weighted_sum = WeightedLayerSum()
        self.asp = AttentiveStatisticsPooling(channels[-1], attention_channels=attention_channels, global_context=global_context)
        self.asp_bn = BatchNorm1d(input_size=channels[-1] * 2)
        self.fc = Conv1d(in_channels=channels[-1] * 2, out_channels=lin_neurons, kernel_size=1)

    def forward(self, x, features, lengths=None):
        """x: fbank (B, T, input_size); features: WavLM layers (L, T', B, C) -> (B, 1, lin_neurons)."""
        features = self.weighted_sum(features).transpose(0, 1).transpose(1, 2)
        x = x.transpose(1, 2)
        xl, xl_features = [], []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)
        for layer in self.blocks_features:
            try:
                features = layer(features, lengths=lengths)
            except TypeError:
                features = layer(features)
            xl_features.append(features)

        x_cat = torch.cat(xl[1:], dim=1)
        x_feature_cat = resample_tensor(torch.cat(xl_features[1:], dim=1), x_cat.shape[-1])
        x_mfa = self.mfa(torch.mul(x_feature_cat, x_cat))
        x_asp = self.asp_bn(self.asp(x_mfa, lengths=lengths))
        return self.fc(x_asp).transpose(1, 2)
