"""Small local-pattern and attention hypotheses, CPU friendly and independently versioned."""
import numpy as np
import torch
from torch import nn


def pool(values, lengths):
    mask = torch.arange(values.shape[1], device=values.device)[None, :] < lengths[:, None]
    maximum = values.masked_fill(~mask[:, :, None], torch.finfo(values.dtype).min).amax(dim=1)
    maximum = torch.where(lengths[:, None] > 0, maximum, torch.zeros_like(maximum))
    mean = (values * mask[:, :, None]).sum(dim=1) / lengths.clamp_min(1)[:, None]
    return torch.cat([maximum, mean], dim=1)


class MultiscaleCNN(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 16, padding_idx=0)
        with torch.no_grad(): self.embedding.weight[1].zero_()
        self.branches = nn.ModuleList([nn.Conv1d(16, 16, k, stride=2, padding=k // 2) for k in [3, 5, 7]])
        self.conv = nn.Conv1d(48, 64, 3, stride=2, padding=1)
        self.hidden = nn.Linear(128, 32); self.dropout = nn.Dropout(.2); self.output = nn.Linear(32, 1)

    def forward(self, tokens):
        lengths = tokens.ne(0).sum(dim=1)
        values = self.embedding(tokens).transpose(1, 2)
        values = torch.cat([torch.relu(branch(values)) for branch in self.branches], dim=1)
        lengths = (lengths + 1) // 2
        mask = torch.arange(values.shape[2], device=values.device)[None, :] < lengths[:, None]
        values = values * mask[:, None, :]
        values = torch.relu(self.conv(values)); lengths = (lengths + 1) // 2
        return self.output(self.dropout(torch.relu(self.hidden(pool(values.transpose(1, 2), lengths))))).squeeze(1)


class CompactTransformer(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, 16, padding_idx=0)
        with torch.no_grad(): self.embedding.weight[1].zero_()
        self.patch = nn.Conv1d(16, 32, 7, stride=4, padding=3)
        self.position = nn.Parameter(torch.empty(64, 32)); nn.init.normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(32, 4, dim_feedforward=64, dropout=.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        # PyTorch clones encoder-layer parameters; initialize cloned layers distinctly.
        for encoder_layer in self.encoder.layers:
            for name, parameter in encoder_layer.named_parameters():
                if parameter.ndim > 1: nn.init.xavier_uniform_(parameter)
                elif name.endswith('bias'): nn.init.zeros_(parameter)
                else: nn.init.ones_(parameter)
        self.hidden = nn.Linear(64, 32); self.dropout = nn.Dropout(.1); self.output = nn.Linear(32, 1)

    def forward(self, tokens):
        lengths = (tokens.ne(0).sum(dim=1) + 3) // 4
        values = torch.relu(self.patch(self.embedding(tokens).transpose(1, 2))).transpose(1, 2)
        if values.shape[1] > len(self.position): raise ValueError('fixed 256-character context required')
        values = values + self.position[None, :values.shape[1], :]
        # Protect an all-PAD guard case from all-masked attention NaNs.
        mask = torch.arange(values.shape[1], device=values.device)[None, :] >= lengths.clamp_min(1)[:, None]
        values = self.encoder(values, src_key_padding_mask=mask)
        return self.output(self.dropout(torch.relu(self.hidden(pool(values, lengths))))).squeeze(1)


def build_model(name, vocabulary_size):
    if name == 'multiscale_cnn': return MultiscaleCNN(vocabulary_size)
    if name == 'compact_transformer': return CompactTransformer(vocabulary_size)
    raise ValueError('unknown model family')


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = build_model(checkpoint['name'], checkpoint['vocabulary_size'])
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    return model, checkpoint
