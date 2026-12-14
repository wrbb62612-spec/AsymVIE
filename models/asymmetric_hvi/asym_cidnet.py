"""Generalized Original topology with separate HV/I capacities and exchange space.

No I_LCA5 or stage3 routing cleanup: frozen historical behavior is intentional.
"""
import torch
from torch import nn
from net.HVI_transform import RGB_HVI
from .asym_transformer_utils import NormDownsample, NormUpsample
from .asym_lca import AsymHV_LCA, AsymI_LCA


class AsymCIDNet(nn.Module):
    def __init__(self, hv_channels=(36, 36, 72, 144), i_channels=(36, 36, 72, 144),
                 exchange_channels=(36, 36, 72, 144), heads=(1, 2, 4, 8), norm=False):
        super().__init__()
        for label, values in [('hv_channels', hv_channels), ('i_channels', i_channels),
                              ('exchange_channels', exchange_channels), ('heads', heads)]:
            if len(values) != 4 or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in values):
                raise ValueError(label + ' must contain four positive integers')
        if any(e % h for e, h in zip(exchange_channels, heads)):
            raise ValueError('Each exchange stage must be divisible by corresponding heads')
        self.hv_channels, self.i_channels = tuple(hv_channels), tuple(i_channels)
        self.exchange_channels, self.heads = tuple(exchange_channels), tuple(heads)
        self.use_norm = norm
        h1, h2, h3, h4 = hv_channels
        i1, i2, i3, i4 = i_channels
        self.HVE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(3, h1, 3, padding=0, bias=False))
        self.HVE_block1 = NormDownsample(h1, h2, use_norm=norm)
        self.HVE_block2 = NormDownsample(h2, h3, use_norm=norm)
        self.HVE_block3 = NormDownsample(h3, h4, use_norm=norm)
        self.HVD_block3 = NormUpsample(h4, h3, use_norm=norm)
        self.HVD_block2 = NormUpsample(h3, h2, use_norm=norm)
        self.HVD_block1 = NormUpsample(h2, h1, use_norm=norm)
        self.HVD_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(h1, 2, 3, padding=0, bias=False))
        self.IE_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(1, i1, 3, padding=0, bias=False))
        self.IE_block1 = NormDownsample(i1, i2, use_norm=norm)
        self.IE_block2 = NormDownsample(i2, i3, use_norm=norm)
        self.IE_block3 = NormDownsample(i3, i4, use_norm=norm)
        self.ID_block3 = NormUpsample(i4, i3, use_norm=norm)
        self.ID_block2 = NormUpsample(i3, i2, use_norm=norm)
        self.ID_block1 = NormUpsample(i2, i1, use_norm=norm)
        self.ID_block0 = nn.Sequential(nn.ReplicationPad2d(1), nn.Conv2d(i1, 1, 3, padding=0, bias=False))
        # LCA nodes use stages [2,3,4,4,3,2], as Original. exchange stage1 is
        # explicitly reserved by the four-stage API; no stage1 LCA is invented.
        for index, stage in enumerate((1, 2, 3, 3, 2, 1), 1):
            setattr(self, 'HV_LCA' + str(index), AsymHV_LCA(hv_channels[stage], i_channels[stage],
                                                        exchange_channels[stage], heads[stage]))
        for index, stage in enumerate((1, 2, 3, 3, 2, 1), 1):
            setattr(self, 'I_LCA' + str(index), AsymI_LCA(i_channels[stage], hv_channels[stage],
                                                      exchange_channels[stage], heads[stage]))
        self.trans = RGB_HVI()

    def forward(self, x):
        dtypes = x.dtype
        hvi = self.trans.HVIT(x)
        i = hvi[:, 2, :, :].unsqueeze(1).to(dtypes)
        i_enc0 = self.IE_block0(i)
        i_enc1 = self.IE_block1(i_enc0)
        hv_0 = self.HVE_block0(hvi)
        hv_1 = self.HVE_block1(hv_0)
        i_jump0 = i_enc0
        hv_jump0 = hv_0
        i_enc2 = self.I_LCA1(i_enc1, hv_1)
        hv_2 = self.HV_LCA1(hv_1, i_enc1)
        v_jump1 = i_enc2
        hv_jump1 = hv_2
        i_enc2 = self.IE_block2(i_enc2)
        hv_2 = self.HVE_block2(hv_2)
        i_enc3 = self.I_LCA2(i_enc2, hv_2)
        hv_3 = self.HV_LCA2(hv_2, i_enc2)
        v_jump2 = i_enc3
        hv_jump2 = hv_3
        i_enc3 = self.IE_block3(i_enc2)
        hv_3 = self.HVE_block3(hv_2)
        i_enc4 = self.I_LCA3(i_enc3, hv_3)
        hv_4 = self.HV_LCA3(hv_3, i_enc3)
        i_dec4 = self.I_LCA4(i_enc4, hv_4)
        hv_4 = self.HV_LCA4(hv_4, i_enc4)
        hv_3 = self.HVD_block3(hv_4, hv_jump2)
        i_dec3 = self.ID_block3(i_dec4, v_jump2)
        i_dec2 = self.I_LCA5(i_dec3, hv_3)
        hv_2 = self.HV_LCA5(hv_3, i_dec3)
        hv_2 = self.HVD_block2(hv_2, hv_jump1)
        i_dec2 = self.ID_block2(i_dec3, v_jump1)
        i_dec1 = self.I_LCA6(i_dec2, hv_2)
        hv_1 = self.HV_LCA6(hv_2, i_dec2)
        i_dec1 = self.ID_block1(i_dec1, i_jump0)
        i_dec0 = self.ID_block0(i_dec1)
        hv_1 = self.HVD_block1(hv_1, hv_jump0)
        hv_0 = self.HVD_block0(hv_1)
        output_hvi = torch.cat([hv_0, i_dec0], dim=1) + hvi
        output_rgb = self.trans.PHVIT(output_hvi)
        return output_rgb

    def HVIT(self, x):
        return self.trans.HVIT(x)
