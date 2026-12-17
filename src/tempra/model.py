import torch
from torch import nn
from torch.nn import functional as F


class CausalBlock(nn.Module):
    def __init__(self, inputs, hidden, dilation):
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(inputs, hidden, 3, dilation=dilation)
        self.skip = nn.Conv1d(inputs, hidden, 1) if inputs != hidden else nn.Identity()

    def forward(self, x):
        return F.relu(self.conv(F.pad(x, (self.padding, 0))) + self.skip(x))


class TEMPRA(nn.Module):
    """Aligned fixed-length windows: resources [B,T,2], events [B,T]."""
    def __init__(self, hidden=24):
        super().__init__()
        self.tcn = nn.Sequential(CausalBlock(2, hidden, 1), CausalBlock(hidden, hidden, 2),
                                 CausalBlock(hidden, hidden, 4))
        self.embedding = nn.Embedding(12, 8, padding_idx=0)
        self.gru = nn.GRU(8, hidden, batch_first=True)
        self.fusion = nn.Linear(hidden * 2, hidden)
        self.attention = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, resources, events):
        usage = self.tcn(resources.transpose(1, 2)).transpose(1, 2)
        event_features, _ = self.gru(self.embedding(events))
        fused = torch.tanh(self.fusion(torch.cat((usage, event_features), dim=-1)))
        weights = self.attention(fused).squeeze(-1).softmax(dim=1)
        context = (fused * weights.unsqueeze(-1)).sum(dim=1)
        return self.head(context).squeeze(-1), weights
