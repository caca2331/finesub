"""FireRedVAD's DFSMN detector network, for inference over a whole input (`singing.py` loads and runs it).

Ported from FireRedVAD's `fireredvad/core/detect_model.py` (https://github.com/FireRedTeam/FireRedVAD), Copyright
2026 Xiaohongshu (Kaituo Xu, Wenpeng Li, Kai Huang, Kun Liu), licensed under the Apache License 2.0
(http://www.apache.org/licenses/LICENSE-2.0). Changed from the original: the streaming caches and the padding mask
are left out (one unpadded input at a time, as `singing.py` runs it); the layers, their names and the arithmetic are
the original's, so its checkpoints load unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DetectModel(nn.Module):
    """[1, T, idim] features -> [1, T, odim] probabilities (sigmoid: the outputs are independent events)."""

    def __init__(self, args) -> None:
        super().__init__()
        self.dfsmn = DFSMN(args.idim, args.R, args.M, args.H, args.P, args.N1, args.S1, args.N2, args.S2, args.dropout)
        self.out = nn.Linear(args.H, args.odim)

    @torch.no_grad()
    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.out(self.dfsmn(feat)))


class DFSMN(nn.Module):
    """R x [H-P(N1, N2, S1, S2)] - M x H: R FSMN blocks (N1 frames back with stride S1, N2 ahead with stride S2),
    then M feed-forward layers."""

    def __init__(self, D, R, M, H, P, N1, S1, N2=0, S2=0, dropout=0.1) -> None:
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(D, H, bias=True), nn.ReLU(), nn.Dropout(dropout))
        self.fc2 = nn.Sequential(nn.Linear(H, P, bias=True), nn.ReLU(), nn.Dropout(dropout))
        self.fsmn1 = FSMN(P, N1, S1, N2, S2)
        self.fsmns = nn.ModuleList([DFSMNBlock(H, P, N1, S1, N2, S2, dropout) for _ in range(R - 1)])
        dnn = [nn.Linear(P, H, bias=True), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(M - 1):
            dnn += [nn.Linear(H, H, bias=True), nn.ReLU(), nn.Dropout(dropout)]
        self.dnns = nn.Sequential(*dnn)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        memory = self.fsmn1(self.fc2(self.fc1(inputs)))
        for fsmn in self.fsmns:
            memory = fsmn(memory)
        return self.dnns(memory)


class DFSMNBlock(nn.Module):
    """Affine + ReLU -> affine -> FSMN, with a skip connection around it."""

    def __init__(self, H, P, N1, S1, N2=0, S2=0, dropout=0.1) -> None:
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(P, H, bias=True), nn.ReLU(), nn.Dropout(dropout))
        self.fc2 = nn.Linear(H, P, bias=False)
        self.fsmn = FSMN(P, N1, S1, N2, S2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fsmn(self.fc2(self.fc1(inputs))) + inputs


class FSMN(nn.Module):
    """A depthwise memory over N1 frames back (stride S1) and N2 ahead (stride S2), added to its input."""

    def __init__(self, P, N1, S1, N2=0, S2=0) -> None:
        super().__init__()
        assert N1 >= 1
        self.N1, self.S1, self.N2, self.S2 = N1, S1, N2, S2
        self.lookback_padding = (N1 - 1) * S1
        self.lookback_filter = nn.Conv1d(P, P, kernel_size=N1, stride=1, padding=self.lookback_padding, dilation=S1,
                                         groups=P, bias=False)
        if N2 > 0:
            self.lookahead_filter = nn.Conv1d(P, P, kernel_size=N2, stride=1, padding=(N2 - 1) * S2, dilation=S2,
                                              groups=P, bias=False)
        else:
            self.lookahead_filter = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T = inputs.size(1)
        x = inputs.permute(0, 2, 1).contiguous()  # [N, T, P] -> [N, P, T]
        lookback = self.lookback_filter(x)
        if self.N1 > 1:
            lookback = lookback[:, :, :-self.lookback_padding]
        memory = x + lookback
        if self.N2 > 0 and T > 1:
            memory = memory + F.pad(self.lookahead_filter(x)[:, :, self.N2 * self.S2:], (0, self.S2))
        return memory.permute(0, 2, 1).contiguous()
