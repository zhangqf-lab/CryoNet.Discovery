import torch
import torch.nn as nn
import numpy as np
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce
from timm.models.layers import trunc_normal_, DropPath
from functools import partial
import torch.nn.functional as F

if __package__:
    from .frn import FilterResponseNorm3d
    from .unet3d_density.buildingblocks import Encoder, Decoder, DoubleConv, ExtResNetBlock
    from .unet3d_density.utils import number_of_features_per_level
else:
    from frn import FilterResponseNorm3d
    from unet3d_density.buildingblocks import Encoder, Decoder, DoubleConv, ExtResNetBlock
    from unet3d_density.utils import number_of_features_per_level


class WMSA(nn.Module):

    def __init__(self, input_dim, output_dim, head_dim, window_size, type):
        super(WMSA, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.n_heads = input_dim//head_dim
        self.window_size = window_size
        self.type=type
        self.embedding_layer = nn.Linear(self.input_dim, 3*self.input_dim, bias=True)

        self.relative_position_params = nn.Parameter(torch.zeros((2 * window_size - 1)*(2 * window_size -1)*(2 * window_size -1), self.n_heads))

        self.linear = nn.Linear(self.input_dim, self.output_dim)

        trunc_normal_(self.relative_position_params, std=.02)
        self.relative_position_params = torch.nn.Parameter(self.relative_position_params.view(2*window_size-1, 2*window_size-1, 2*window_size-1, self.n_heads).transpose(2,3).transpose(1,2).transpose(0,1))

        cord = torch.tensor(np.array([[i, j, k] for i in range(self.window_size) for j in range(self.window_size) for k in range(self.window_size)]))
        self.relation = cord[:, None, :] - cord[None, :, :] + self.window_size -1

    def generate_mask(self, h, w, d, p, shift):
        attn_mask = torch.zeros(h, w, d, p, p, p, p, p, p, dtype=torch.bool, device=self.relative_position_params.device)
        if self.type == 'W':
            return attn_mask

        s = p - shift
        attn_mask[-1, :,  :, :s, :,  :,  s:, :,  :] = True
        attn_mask[-1, :,  :, s:, :,  :,  :s, :,  :] = True
        attn_mask[:, -1,  :, :, :s,  :,  :, s:,  :] = True
        attn_mask[:, -1,  :, :, s:,  :,  :, :s,  :] = True
        attn_mask[:,  :, -1, :,  :, :s,  :,  :, s:] = True
        attn_mask[:,  :, -1, :,  :, s:,  :,  :, :s] = True
        attn_mask = rearrange(attn_mask, 'w1 w2 w3 p1 p2 p3 p4 p5 p6 -> 1 1 (w1 w2 w3) (p1 p2 p3) (p4 p5 p6)')
        return attn_mask

    def forward(self, x):
        if self.type!='W': x = torch.roll(x, shifts=(-(self.window_size//2), -(self.window_size//2), -(self.window_size//2)), dims=(1,2,3))
        x = rearrange(x, 'b (w1 p1) (w2 p2) (w3 p3) c -> b w1 w2 w3 p1 p2 p3 c', p1=self.window_size, p2=self.window_size, p3=self.window_size)
        h_windows = x.size(1)
        w_windows = x.size(2)
        d_windows = x.size(3)
        assert h_windows == w_windows == d_windows

        x = rearrange(x, 'b w1 w2 w3 p1 p2 p3 c -> b (w1 w2 w3) (p1 p2 p3) c', p1=self.window_size, p2=self.window_size, p3=self.window_size)

        qkv = self.embedding_layer(x)

        q, k, v = rearrange(qkv, 'b nw np (threeh c) -> threeh b nw np c', c=self.head_dim).chunk(3, dim=0)
        sim = torch.einsum('hbwpc,hbwqc->hbwpq', q, k) * self.scale
        sim = sim + rearrange(self.relative_position_params[:, self.relation[:,:,0].long(), self.relation[:,:,1].long(), self.relation[:,:,2].long()], 'h p q -> h 1 1 p q')
        if self.type != 'W':
            attn_mask = self.generate_mask(h_windows, w_windows, d_windows, self.window_size, shift=self.window_size//2)
            sim = sim.masked_fill_(attn_mask, float("-inf"))

        probs = nn.functional.softmax(sim, dim=-1)
        output = torch.einsum('hbwij,hbwjc->hbwic', probs, v)
        output = rearrange(output, 'h b w p c -> b w p (h c)')
        output = self.linear(output)
        output = rearrange(output, 'b (w1 w2 w3) (p1 p2 p3) c -> b (w1 p1) (w2 p2) (w3 p3) c', w1=h_windows, w2=w_windows, w3=d_windows, p1=self.window_size, p2=self.window_size, p3=self.window_size)

        if self.type!='W': output = torch.roll(output, shifts=(self.window_size//2, self.window_size//2, self.window_size//2), dims=(1,2,3))
        return output

class Block(nn.Module):
    def __init__(self, input_dim, output_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        super(Block, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        assert type in ['W', 'SW']
        self.type = type
        if input_resolution <= window_size:
            self.type = 'W'

        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, self.type)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, output_dim),
        )

    def forward(self, x):
        x = x + self.drop_path(self.msa(self.ln1(x)))
        x = x + self.drop_path(self.mlp(self.ln2(x)))
        return x


class ConvTransBlock(nn.Module):
    def __init__(self, conv_dim, trans_dim, head_dim, window_size, drop_path, type='W', input_resolution=None):
        super(ConvTransBlock, self).__init__()
        self.conv_dim = conv_dim
        self.trans_dim = trans_dim
        self.head_dim = head_dim
        self.window_size = window_size
        self.drop_path = drop_path
        self.type = type
        self.input_resolution = input_resolution

        assert self.type in ['W', 'SW']
        if self.input_resolution <= self.window_size:
            self.type = 'W'

        self.trans_block = Block(self.trans_dim, self.trans_dim, self.head_dim, self.window_size, self.drop_path, self.type, self.input_resolution)
        self.conv1_1 = nn.Conv3d(self.conv_dim+self.trans_dim, self.conv_dim+self.trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv3d(self.conv_dim+self.trans_dim, self.conv_dim+self.trans_dim, 1, 1, 0, bias=True)

        self.conv_block = nn.Sequential(
                nn.Conv3d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=False),
                FilterResponseNorm3d(self.conv_dim),
                nn.Conv3d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=False),
                FilterResponseNorm3d(self.conv_dim)
                )
    def forward(self, x):
        conv_x, trans_x = torch.split(self.conv1_1(x), (self.conv_dim, self.trans_dim), dim=1)
        conv_x = self.conv_block(conv_x) + conv_x
        trans_x = Rearrange('b c h w d -> b h w d c')(trans_x)
        trans_x = self.trans_block(trans_x)
        trans_x = Rearrange('b h w d c -> b c h w d')(trans_x)
        res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))

        x = x + res

        return x


class SCUNet(nn.Module):

    def __init__(self, in_nc=1, config=[2,2,2,2,2,2,2,2,2], dim=32, drop_path_rate=0.0, input_resolution=48, head_dim=16, window_size=3):
        super(SCUNet, self).__init__()
        self.config = config
        self.dim = dim
        self.head_dim = head_dim
        self.window_size = window_size

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(config))]

        self.m_head = [nn.Conv3d(in_nc, dim, 3, 1, 1, bias=False)]

        begin = 0
        self.m_down1 = [ConvTransBlock(dim//2, dim//2, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution)
                      for i in range(config[0])] + \
                      [nn.Conv3d(dim, 2*dim, 2, 2, 0, bias=False)]

        begin += config[0]
        self.m_down2 = [ConvTransBlock(dim, dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution//2)
                      for i in range(config[1])] + \
                      [nn.Conv3d(2*dim, 4*dim, 2, 2, 0, bias=False)]

        begin += config[1]
        self.m_down3 = [ConvTransBlock(2*dim, 2*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW',input_resolution//4)
                      for i in range(config[2])] + \
                      [nn.Conv3d(4*dim, 8*dim, 2, 2, 0, bias=False)]

        begin += config[2]
        self.m_down4 = [ConvTransBlock(4*dim, 4*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW',input_resolution//4)
                      for i in range(config[2])] + \
                      [nn.Conv3d(8*dim, 16*dim, 2, 2, 0, bias=False)]

        begin += config[3]
        self.m_body = [ConvTransBlock(8*dim, 8*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution//8)
                    for i in range(config[3])]

        begin += config[4]
        self.m_up4 = [nn.ConvTranspose3d(16*dim, 8*dim, 2, 2, 0, bias=False),] + \
                      [ConvTransBlock(4*dim, 4*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW',input_resolution//4)
                      for i in range(config[4])]

        begin += config[5]
        self.m_up3 = [nn.ConvTranspose3d(8*dim, 4*dim, 2, 2, 0, bias=False),] + \
                      [ConvTransBlock(2*dim, 2*dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW',input_resolution//4)
                      for i in range(config[4])]

        begin += config[6]
        self.m_up2 = [nn.ConvTranspose3d(4*dim, 2*dim, 2, 2, 0, bias=False),] + \
                      [ConvTransBlock(dim, dim, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution//2)
                      for i in range(config[5])]

        begin += config[7]
        self.m_up1 = [nn.ConvTranspose3d(2*dim, dim, 2, 2, 0, bias=False),] + \
                    [ConvTransBlock(dim//2, dim//2, self.head_dim, self.window_size, dpr[i+begin], 'W' if not i%2 else 'SW', input_resolution)
                      for i in range(config[6])]

        self.m_tail = [nn.Conv3d(dim, in_nc, 3, 1, 1, bias=False)]

        self.m_head = nn.Sequential(*self.m_head)
        self.m_down1 = nn.Sequential(*self.m_down1)
        self.m_down2 = nn.Sequential(*self.m_down2)
        self.m_down3 = nn.Sequential(*self.m_down3)
        self.m_down4 = nn.Sequential(*self.m_down4)
        self.m_body = nn.Sequential(*self.m_body)
        self.m_up4 = nn.Sequential(*self.m_up4)
        self.m_up3 = nn.Sequential(*self.m_up3)
        self.m_up2 = nn.Sequential(*self.m_up2)
        self.m_up1 = nn.Sequential(*self.m_up1)

        self.active = nn.ReLU(inplace=True)

        self.conv_density = nn.Conv3d(dim, 2*dim, 3, bias=False, padding=1)
        self.conv_density_1 = nn.Conv3d(2*dim, 4*dim, 3, bias=False, padding=1)
        self.linear = nn.Conv3d(4*dim, dim, 1)
        self.linear_1 = nn.Conv3d(dim, 1, 1)
        self.layer_norm_density = nn.LayerNorm([1,1,128])

        in_channels=1
        out_channels=1
        basic_module=ExtResNetBlock
        f_maps=dim
        layer_order='gcr'
        num_groups=2
        num_levels=5
        if isinstance(f_maps, int):
            f_maps = number_of_features_per_level(f_maps, num_levels=num_levels)

        encoders = []
        for i, out_feature_num in enumerate(f_maps):
            if i == 0:
                encoder = Encoder(in_channels, out_feature_num, apply_pooling=False, basic_module=basic_module,
                                  conv_layer_order=layer_order, num_groups=num_groups)
            else:
                encoder = Encoder(f_maps[i - 1], out_feature_num, basic_module=basic_module,
                                  conv_layer_order=layer_order, num_groups=num_groups)
            encoders.append(encoder)

        self.encoders = nn.ModuleList(encoders)
        decoders = []
        reversed_f_maps = list(reversed(f_maps))
        for i in range(len(reversed_f_maps) - 1):
            if basic_module == DoubleConv:
                in_feature_num = reversed_f_maps[i] + reversed_f_maps[i + 1]
            else:
                in_feature_num = reversed_f_maps[i]

            out_feature_num = reversed_f_maps[i + 1]
            decoder = Decoder(in_feature_num, out_feature_num, basic_module=basic_module,
                              conv_layer_order=layer_order, num_groups=num_groups)
            decoders.append(decoder)

        self.decoders = nn.ModuleList(decoders)

    def forward(self, x_posi_0):
        encoders_features = []
        x_posi_1 = self.m_head(x_posi_0) + self.encoders[0](x_posi_0)
        encoders_features.insert(0, x_posi_1)
        x_posi_2 = self.m_down1(x_posi_1) + self.encoders[1](x_posi_1)
        encoders_features.insert(0, x_posi_2)
        x_posi_3 = self.m_down2(x_posi_2) + self.encoders[2](x_posi_2)
        encoders_features.insert(0, x_posi_3)
        x_posi_4 = self.m_down3(x_posi_3) + self.encoders[3](x_posi_3)
        encoders_features.insert(0, x_posi_4)
        x_posi_5 = self.m_down4(x_posi_4) + self.encoders[4](x_posi_4)
        encoders_features.insert(0, x_posi_5)
        x_posi = self.m_body(x_posi_5)
        encoders_features = encoders_features[1:]
        x_posi = self.m_up4(x_posi + x_posi_5) + self.decoders[0](encoders_features[0], x_posi)
        x_posi = self.m_up3(x_posi + x_posi_4) + self.decoders[1](encoders_features[1], x_posi)
        x_posi = self.m_up2(x_posi + x_posi_3) + self.decoders[2](encoders_features[2], x_posi)
        x_posi = self.m_up1(x_posi + x_posi_2) + self.decoders[3](encoders_features[3], x_posi)

        x_posi = self.active(self.conv_density(x_posi))
        x_posi = self.active(self.conv_density_1(x_posi))
        x_posi = self.active(self.linear(x_posi))
        x_posi = self.linear_1(x_posi)
        x_posi = nn.functional.adaptive_avg_pool3d(x_posi, (1, 1, 128))
        x_posi = self.layer_norm_density(x_posi)

        return x_posi

    @staticmethod
    def _joining(pair, single, concat):
        if concat:
            return torch.cat((pair, single), dim=1)
        else:
            return pair + single
