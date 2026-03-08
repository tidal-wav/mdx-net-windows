import torch
import torch.nn as nn
import numpy as np

dim_c = 4
k = 3
model_path = 'model'
n_fft_scale = {'bass': 8, 'drums': 2, 'other': 4, 'vocals': 3, '*': 2}

class Conv_TDF(nn.Module):
    def __init__(self, c, l, f, k, bn, bias=True):
        super(Conv_TDF, self).__init__()
        self.use_tdf = bn is not None
        self.H = nn.ModuleList()
        for i in range(l):
            self.H.append(
                nn.Sequential(
                    nn.Conv2d(in_channels=c, out_channels=c, kernel_size=k, stride=1, padding=k//2),
                    nn.BatchNorm2d(c),
                    nn.ReLU(),
                )
            )

        if self.use_tdf:
            if bn == 0:
                self.tdf = nn.Sequential(
                    nn.Linear(f, f, bias=bias),
                    nn.BatchNorm2d(c),
                    nn.ReLU()
                )
            else:
                self.tdf = nn.Sequential(
                    nn.Linear(f, f // bn, bias=bias),
                    nn.BatchNorm2d(c),
                    nn.ReLU(),
                    nn.Linear(f // bn, f, bias=bias),
                    nn.BatchNorm2d(c),
                    nn.ReLU()
                )
                        
    def forward(self, x):
        for h in self.H:
            x = h(x)
        return x + self.tdf(x) if self.use_tdf else x

class Conv_TDF_net_trim(nn.Module):
    def __init__(self, device, load, model_name, target_name, lr, epoch, 
                 L, l, g, dim_f, dim_t, k=3, hop=1024, bn=None, bias=True):
                 
        super(Conv_TDF_net_trim, self).__init__()
        
        self.dim_f = dim_f
        self.n_fft = 6144
        self.dim_t = 256
        self.hop = 1024
        self.chunk_size = 261120
        self.n_bins = self.n_fft // 2 + 1
        self.window = torch.hann_window(window_length=self.n_fft, periodic=True).to(device)
        self.target_name = target_name
        self.blender = 'blender' in model_name
        
        out_c = 4
        in_c = 4
        self.freq_pad = torch.zeros([1, out_c, self.n_bins - self.dim_f, self.dim_t]).to(device)
        self.n = L // 2

        if load:
            self.first_conv = nn.Sequential(
                nn.Conv2d(in_channels=in_c, out_channels=g, kernel_size=1, stride=1),
                nn.BatchNorm2d(g),
                nn.ReLU(),
            )

            f, c = self.dim_f, g
            self.ds_dense, self.ds = nn.ModuleList(), nn.ModuleList()
            for i in range(self.n):
                self.ds_dense.append(Conv_TDF(c, l, f, k, bn, bias=bias))
                scale = (2, 2)
                self.ds.append(nn.Sequential(
                    nn.Conv2d(in_channels=c, out_channels=c+g, kernel_size=scale, stride=scale),
                    nn.BatchNorm2d(c+g), nn.ReLU()))
                f, c = f // 2, c + g

            self.mid_dense = Conv_TDF(c, l, f, k, bn, bias=bias)

            self.us_dense, self.us = nn.ModuleList(), nn.ModuleList()
            for i in range(self.n):
                scale = (2, 2)
                self.us.append(nn.Sequential(
                    nn.ConvTranspose2d(in_channels=c, out_channels=c-g, kernel_size=scale, stride=scale),
                    nn.BatchNorm2d(c-g), nn.ReLU()))
                f, c = f * 2, c - g
                self.us_dense.append(Conv_TDF(c, l, f, k, bn, bias=bias))

            self.final_conv = nn.Sequential(nn.Conv2d(in_channels=c, out_channels=out_c, kernel_size=1, stride=1))

            model_cfg = f'L{L}l{l}g{g}' 
            model_cfg += ', ' if (bn is None or bn == 0) else f'bn{bn}, '
            stft_cfg = f'f{dim_f}t{dim_t}, '
            full_model_name = model_name[:model_name.index('(')+1] + model_cfg + stft_cfg + model_name[model_name.index('(')+1:]
            
            try:
                self.load_state_dict(torch.load(f'{model_path}/{full_model_name}/{target_name}_lr{lr}_e{epoch:05}.ckpt', map_location=device))
                print(f'Loading model ({target_name})')
            except:
                print(f'Random init ({target_name})') 

    def stft(self, x):
        batch_size = x.shape[0]
        x = x.reshape([-1, self.chunk_size])
        x = torch.stft(x, n_fft=self.n_fft, hop_length=self.hop, window=self.window, center=True, return_complex=True)
        x = torch.view_as_real(x) 
        x = x.permute(0, 3, 1, 2) 
        x = x.reshape([batch_size, 2, 2, self.n_bins, self.dim_t])
        x = x.permute(0, 2, 1, 3, 4) 
        x = x.reshape([batch_size, 4, self.n_bins, self.dim_t])
        return x[:, :, :self.dim_f]

    def istft(self, x, freq_pad=None):
        freq_pad = self.freq_pad.repeat([x.shape[0], 1, 1, 1]) if freq_pad is None else freq_pad
        x = torch.cat([x, freq_pad], -2)
        batch_size = x.shape[0]
        x = x.reshape([batch_size, 2, 2, self.n_bins, self.dim_t]) 
        x = x.permute(0, 2, 1, 3, 4) 
        x = x.permute(0, 1, 3, 4, 2) 
        x = torch.view_as_complex(x.contiguous())
        x = x.reshape([-1, self.n_bins, self.dim_t]) 
        x = torch.istft(x, n_fft=self.n_fft, hop_length=self.hop, window=self.window, center=True)
        return x.reshape([batch_size, 2, self.chunk_size])

    def forward(self, x):
        x = self.first_conv(x).transpose(-1, -2)
        ds_outputs = []
        for i in range(self.n):
            x = self.ds_dense[i](x)
            ds_outputs.append(x)
            x = self.ds[i](x)
        x = self.mid_dense(x)
        for i in range(self.n):
            x = self.us[i](x)
            x *= ds_outputs[-i-1]
            x = self.us_dense[i](x)
        return self.final_conv(x.transpose(-1, -2))

def get_models(name, device, load=True):
    if name == 'tdf_extra':   
        return [
            Conv_TDF_net_trim(device, load, 'Conv-TDF', 'bass', 0.0001, 0, 11, 3, 32, 11, 8, bn=8, bias=False),
            Conv_TDF_net_trim(device, load, 'Conv-TDF', 'drums', 0.0001, 0, 9, 3, 32, 11, 7, bn=8, bias=False),
            Conv_TDF_net_trim(device, load, 'Conv-TDF', 'other', 0.0001, 0, 11, 3, 32, 11, 8, bn=8, bias=False),
            Conv_TDF_net_trim(device, load, 'Conv-TDF', 'vocals', 0.0001, 0, 11, 3, 32, 11, 8, bn=8, bias=False)
        ]
    return None