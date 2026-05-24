"""
ToneSpeech — TGCN adapter for external WLASL checkpoints.

Implements the minimal architecture needed to load and run
sharonn18/tgcn-wlasl checkpoints.
"""

import configparser
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter


@dataclass
class TGCNConfig:
    num_samples: int
    drop_p: float
    hidden_size: int
    num_stages: int


class GraphConvolutionAtt(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.att = Parameter(torch.FloatTensor(55, 55))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.att.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        support = torch.matmul(x, self.weight)
        out = torch.matmul(self.att, support)
        if self.bias is not None:
            return out + self.bias
        return out


class GCBlock(nn.Module):
    def __init__(self, in_features: int, p_dropout: float, is_resi: bool = True) -> None:
        super().__init__()
        self.is_resi = is_resi
        self.gc1 = GraphConvolutionAtt(in_features, in_features)
        self.bn1 = nn.BatchNorm1d(55 * in_features)
        self.gc2 = GraphConvolutionAtt(in_features, in_features)
        self.bn2 = nn.BatchNorm1d(55 * in_features)
        self.drop = nn.Dropout(p_dropout)
        self.act = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gc1(x)
        b, n, f = y.shape
        y = self.bn1(y.view(b, -1)).view(b, n, f)
        y = self.act(y)
        y = self.drop(y)

        y = self.gc2(y)
        b, n, f = y.shape
        y = self.bn2(y.view(b, -1)).view(b, n, f)
        y = self.act(y)
        y = self.drop(y)

        if self.is_resi:
            return y + x
        return y


class TGCNModel(nn.Module):
    def __init__(
        self,
        input_feature: int,
        hidden_feature: int,
        num_class: int,
        p_dropout: float,
        num_stage: int,
        is_resi: bool = True,
    ) -> None:
        super().__init__()
        self.gc1 = GraphConvolutionAtt(input_feature, hidden_feature)
        self.bn1 = nn.BatchNorm1d(55 * hidden_feature)
        self.blocks = nn.ModuleList(
            [GCBlock(hidden_feature, p_dropout=p_dropout, is_resi=is_resi) for _ in range(num_stage)]
        )
        self.drop = nn.Dropout(p_dropout)
        self.act = nn.Tanh()
        self.fc_out = nn.Linear(hidden_feature, num_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gc1(x)
        b, n, f = y.shape
        y = self.bn1(y.view(b, -1)).view(b, n, f)
        y = self.act(y)
        y = self.drop(y)

        for block in self.blocks:
            y = block(y)

        out = torch.mean(y, dim=1)
        return self.fc_out(out)


def load_tgcn_config(config_path: str) -> TGCNConfig:
    parser = configparser.ConfigParser()
    parser.read(config_path)

    return TGCNConfig(
        num_samples=int(parser["TRAIN"]["NUM_SAMPLES"]),
        drop_p=float(parser["TRAIN"]["DROP_P"]),
        hidden_size=int(parser["GCN"]["HIDDEN_SIZE"]),
        num_stages=int(parser["GCN"]["NUM_STAGES"]),
    )
