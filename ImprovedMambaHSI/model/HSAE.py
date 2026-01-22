import torch
import torch.nn as nn
import math

import torch.nn.functional as F



class HSAE(nn.Module):
    def __init__(self, input_channels, reduction_N=16):
        super(HSAE, self).__init__()

        # Determine the maximum possible number of groups
        max_possible_groups = min(input_channels, reduction_N)

        # Find the largest number of groups that can simultaneously divide both input_channels and reduction_N
        groups = 1  # default
        for g in range(max_possible_groups, 0, -1):
            if input_channels % g == 0 and reduction_N % g == 0:
                groups = g
                break

        # Use the appropriate number of groups that has been found
        self.group_conv = nn.Conv2d(
            input_channels,
            reduction_N,
            kernel_size=1,
            padding=0,
            groups=groups,
            bias=False
        )

        self.depth_sep_conv = nn.Sequential(
            nn.Conv2d(
                reduction_N,
                reduction_N,
                kernel_size=3,
                padding=1,
                groups=reduction_N,
                bias=False
            ),
            nn.Conv2d(reduction_N, reduction_N, kernel_size=1, bias=False)
        )

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(reduction_N, reduction_N // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(reduction_N // 2, reduction_N, kernel_size=1),
            nn.Sigmoid()
        )

        self.norm = nn.GroupNorm(1, reduction_N * 2)
        self.activation = nn.LeakyReLU(0.1)

    def forward(self, x):
        x_1 = self.group_conv(x)
        x_2 = self.depth_sep_conv(x_1)

        attn = self.spatial_attn(x_1)
        x_3 = x_1 * attn

        x = torch.cat((x_2, x_3), dim=1)
        x = self.norm(x)
        x = self.activation(x)

        return x







