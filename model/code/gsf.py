"""File containing an adapted version of GSf implementation by Swathikiran Sudhakaran, https://github.com/swathikirans/GSF."""

import torch
from torch import nn

class _GSF(nn.Module):
    def __init__(self, fPlane, num_segments=8, gsf_ch_ratio=100):
        super(_GSF, self).__init__()

        fPlane_temp = int(fPlane * gsf_ch_ratio / 100)
        if fPlane_temp % 2 != 0:
            fPlane_temp += 1
        self.fPlane = fPlane_temp
        self.conv3D = nn.Conv3d(self.fPlane, 2, (3, 3, 3), stride=1, padding=(1, 1, 1), groups=2)
        self.tanh = nn.Tanh()

        self.num_segments = num_segments
        self.bn = nn.BatchNorm3d(num_features=self.fPlane)
        self.relu = nn.ReLU()
        self.channel_conv1 = nn.Conv2d(2, 1, (3, 3), padding=(3 // 2, 3 // 2))
        self.channel_conv2 = nn.Conv2d(2, 1, (3, 3), padding=(3 // 2, 3 // 2))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_full):
        frames, _, height, width = x_full.shape
        batch, length = frames // self.num_segments, self.num_segments
        half = self.fPlane // 2
        x = x_full[:, : self.fPlane].reshape(batch, length, self.fPlane, height, width)
        x = x.transpose(1, 2).contiguous()
        gate = self.tanh(self.conv3D(self.relu(self.bn(x))))

        x = x.view(batch, 2, half, length, height, width)
        moved = gate.unsqueeze(2) * x
        kept = x - moved
        shifted = torch.zeros_like(moved)
        shifted[:, 0, :, :-1] = moved[:, 0, :, 1:]
        shifted[:, 1, :, 1:] = moved[:, 1, :, :-1]

        pooled = torch.stack([shifted.mean((-2, -1)), kept.mean((-2, -1))], 2)
        weights = torch.cat([self.channel_conv1(pooled[:, 0]), self.channel_conv2(pooled[:, 1])], 1)
        y = torch.lerp(kept, shifted, self.sigmoid(weights)[..., None, None])

        y = y.view(batch, 2, 2, half // 2, length, height, width).permute(0, 4, 1, 3, 2, 5, 6)
        out = x_full.clone()
        out[:, : self.fPlane].view(batch, length, 2, half // 2, 2, height, width).copy_(y)
        return out
