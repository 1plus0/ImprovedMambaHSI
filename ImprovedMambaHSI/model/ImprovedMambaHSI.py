import math
import torch
from torch import nn
from mamba_ssm import Mamba
import torch.nn.functional as F
from model.HSAE import HSAE
from torch.nn import Conv2d


class SpeMamba(nn.Module):
    def __init__(self,channels, token_num=8, use_residual=True, group_num=4):
        super(SpeMamba, self).__init__()
        self.token_num = token_num
        self.use_residual = use_residual

        self.group_channel_num = math.ceil(channels/token_num)
        self.channel_num = self.token_num * self.group_channel_num

        self.mamba = Mamba( # This module uses roughly 3 * expand * d_model^2 parameters
                            d_model=self.group_channel_num,  # Model dimension d_model
                            d_state=16,  # SSM state expansion factor
                            d_conv=4,  # Local convolution width
                            expand=2,  # Block expansion factor
                            )

        self.proj = nn.Sequential(
            nn.GroupNorm(group_num, self.channel_num),
            nn.SiLU()
        )

    def padding_feature(self,x):
        B, C, H, W = x.shape
        if C < self.channel_num:
            pad_c = self.channel_num - C
            pad_features = torch.zeros((B, pad_c, H, W)).to(x.device)
            cat_features = torch.cat([x, pad_features], dim=1)
            return cat_features
        else:
            return x

    def forward(self,x):
        x_pad = self.padding_feature(x)
        x_pad = x_pad.permute(0, 2, 3, 1).contiguous()
        B, H, W, C_pad = x_pad.shape
        x_flat = x_pad.view(B * H * W, self.token_num, self.group_channel_num)
        x_flat = self.mamba(x_flat)
        x_recon = x_flat.view(B, H, W, C_pad)
        x_recon = x_recon.permute(0, 3, 1, 2).contiguous()
        x_proj = self.proj(x_recon)
        if self.use_residual:
            return x + x_proj
        else:
            return x_proj


class SpaMamba(nn.Module):
    def __init__(self,channels,use_residual=True,group_num=4,use_proj=True):
        super(SpaMamba, self).__init__()
        self.use_residual = use_residual
        self.use_proj = use_proj
        self.mamba = Mamba(  # This module uses roughly 3 * expand * d_model^2 parameters
                           d_model=channels,  #  Model dimension d_model
                           d_state=16,  # SSM state expansion factor
                           d_conv=4,  # Local convolution width
                           expand=2,  # Block expansion factor
                           )
        if self.use_proj:
            self.proj = nn.Sequential(
                nn.GroupNorm(group_num, channels),
                nn.SiLU()
            )

    def forward(self,x):
        x_re = x.permute(0, 2, 3, 1).contiguous()
        B,H,W,C = x_re.shape
        x_flat = x_re.view(1,-1, C)
        x_flat = self.mamba(x_flat)

        x_recon = x_flat.view(B, H, W, C)
        x_recon = x_recon.permute(0, 3, 1, 2).contiguous()
        if self.use_proj:
            x_recon = self.proj(x_recon)
        if self.use_residual:
            return x_recon + x
        else:
            return x_recon




class EnhancedBothMamba(nn.Module):
    def __init__(self, channels, token_num, use_residual, group_num=4, fusion_type='attn'):
        super().__init__()
        self.use_residual = use_residual
        self.fusion_type = fusion_type

        # original branch
        self.spa_mamba = SpaMamba(channels, use_residual=False, group_num=group_num)
        self.spe_mamba = SpeMamba(channels, token_num=token_num, use_residual=False, group_num=group_num)

        # enhanced integration mechanism
        if fusion_type == 'dynamic':
            # dynamic weights (learnable)
            self.weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)
        elif fusion_type == 'conv':
            # convolutional Fusion
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(2 * channels, channels, kernel_size=1),
                nn.GroupNorm(group_num, channels),
                nn.SiLU()
            )
        elif fusion_type == 'attn':
            # spatial Attention Fusion
            self.fusion_attn = nn.Sequential(
                nn.Conv2d(2 * channels, channels // 4, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(channels // 4, 2, kernel_size=1),
                nn.Softmax(dim=1)
            )

        # learnable residual scaling factor
        self.residual_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        spa_x = self.spa_mamba(x)
        spe_x = self.spe_mamba(x)

        # integration strategy
        if self.fusion_type == 'dynamic':
            weights = self.softmax(self.weights)
            fusion_x = spa_x * weights[0] + spe_x * weights[1]
        elif self.fusion_type == 'conv':
            fused = torch.cat([spa_x, spe_x], dim=1)
            fusion_x = self.fusion_conv(fused)
        elif self.fusion_type == 'attn':
            attn_weights = self.fusion_attn(torch.cat([spa_x, spe_x], dim=1))
            w1, w2 = attn_weights.chunk(2, dim=1)
            fusion_x = w1 * spa_x + w2 * spe_x
        else:  # default addition fusion
            fusion_x = spa_x + spe_x

        if self.use_residual:
            # add learnable residual scaling
            return fusion_x + self.residual_scale * x
        return fusion_x


class GatedBothMamba(nn.Module):
    def __init__(self, channels, token_num, use_residual, group_num=4):
        super().__init__()
        self.use_residual = use_residual

        # original branch
        self.spa_mamba = SpaMamba(channels, use_residual=False, group_num=group_num)
        self.spe_mamba = SpeMamba(channels, token_num=token_num, use_residual=False, group_num=group_num)

        # Gate-controlled fusion mechanism
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(group_num, channels),
            nn.Sigmoid()
        )

        # learnable residual scaling factor
        self.residual_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        spa_x = self.spa_mamba(x)
        spe_x = self.spe_mamba(x)

        # Gate-controlled fusion
        fused = torch.cat([spa_x, spe_x], dim=1)
        gate_value = self.gate(fused)
        fusion_x = gate_value * spa_x + (1 - gate_value) * spe_x

        if self.use_residual:
            return fusion_x + self.residual_scale * x
        return fusion_x

class ClsHead(nn.Module):
    def __init__(self, hsae_out_channels,num_classes):
        super(ClsHead, self).__init__()
        self.conv3 = nn.Sequential(
            nn.Conv2d(hsae_out_channels, hsae_out_channels, kernel_size=3, dilation=1, stride=1, padding=1,
                      bias=False),
            nn.BatchNorm2d(hsae_out_channels),
            nn.ReLU6())
        self.conv1 = nn.Sequential(
            nn.Conv2d(hsae_out_channels, hsae_out_channels, kernel_size=1, dilation=1, stride=1, padding=0,
                      bias=False),
            nn.BatchNorm2d(hsae_out_channels),
            nn.ReLU6())
        self.drop = nn.Dropout(0.1)
        self.conv_out = nn.Conv2d(hsae_out_channels, num_classes, kernel_size=1, dilation=1, stride=1, padding=0,
                                  bias=False)

    def forward(self, x):
        h, w = x.size()[-2:]
        local1 = self.conv3(x)
        local2 = self.conv1(x)
        x_lsm = self.drop(local1 + local2)
        x_lsm = self.conv_out(x_lsm)
        x_lsm = F.interpolate(x_lsm, size=(h, w), mode='bilinear', align_corners=True)

        return x_lsm



class ImprovedMambaHSI(nn.Module):
    def __init__(self,
                 in_channels=128,
                 num_classes=10,
                 use_residual=True,
                 mamba_type='both',
                 token_num=4,
                 group_num=4,
                 use_att=True,
                 hsae_reduction_N=28,
                 ):
        super(ImprovedMambaHSI, self).__init__()
        self.mamba_type = mamba_type
        self.use_residual = use_residual
        self.hsae_reduction_N = hsae_reduction_N

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hsae_reduction_N * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hsae_reduction_N * 2),
            nn.ReLU6()
        )


        self.hsae=nn.Sequential(
            HSAE(input_channels=in_channels, reduction_N=hsae_reduction_N),  # reduction_N can be adjusted
            nn.GroupNorm(group_num, 2 * chsae_reduction_N),  # The output channel of hsae is 2 * reduction_N (after concatenation)
            nn.SiLU()
        )

        # Calculate the number of output channels after applying HSAE.
        hsae_out_channels = 2 * hsae_reduction_N


        self.mamba = nn.Sequential(
            EnhancedBothMamba(channels=hsae_reduction_N*2,token_num=token_num,
                                                     use_residual=use_residual,group_num=group_num,use_att=use_att),
            nn.AvgPool2d(kernel_size=2, stride=2, padding=0),

            EnhancedBothMamba(channels=hsae_reduction_N*2,token_num=token_num,
                                                         use_residual=use_residual,group_num=group_num,use_att=use_att),
            nn.AvgPool2d(kernel_size=2, stride=2, padding=0),

            EnhancedBothMamba(channels=hsae_reduction_N*2,token_num=token_num,
                                                         use_residual=use_residual,group_num=group_num,use_att=use_att),
                                               )

        # self.mamba = nn.Sequential(
        #     GatedBothMamba(channels=hsae_reduction_N * 2, token_num=token_num,
        #               use_residual=use_residual, group_num=group_num),
        #     nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
        #
        #     GatedBothMamba(channels=hsae_reduction_N * 2, token_num=token_num,
        #               use_residual=use_residual, group_num=group_num),
        #     nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
        #
        #     GatedBothMamba(channels=hsae_reduction_N * 2, token_num=token_num,
        #               use_residual=use_residual, group_num=group_num),
        # )


        self.cls = ClsHead(hsae_out_channels,num_classes)
        self.conf= nn.Sequential(
            Conv2d(hsae_out_channels,num_classes,kernel_size=3,padding=1),
            nn.BatchNorm2d(num_classes),
            nn.ReLU6()
        )



    def forward(self, x):
        # x = self.conv1(x)
        x = self.hsae(x)

        # Mamba module
        x = self.mamba(x)


        x = self.cls(x)
        # x = self.conf(x)

        return  x





