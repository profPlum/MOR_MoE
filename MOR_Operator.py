import torch
import torch.nn as nn
import torch.fft
from lightning_utils import *
import numpy as np
import warnings

# Verified to work: 9/2/14
def make_rfft_corner_slices(img1_shape, img2_shape, fft_dims=None, rfft=True, verbose=True):
    ''' Creates slices of low-mode corners that match both img1_shape and img2_shape. '''
    import itertools
    if (np.asarray(img1_shape)<np.asarray(img2_shape)).any():
        warnings.warn('you are downsampling the parameters!')
    min_shape = np.minimum(img1_shape, img2_shape) # find shape compatible with both
    if fft_dims is None: fft_dims = np.arange(len(min_shape)) # None implies everything
    else: fft_dims = np.arange(len(min_shape))[fft_dims] # standardize it
    if rfft: min_shape[fft_dims[-1]] *= 2 # last dim is only 1/2! (also last is last in FFT dims)
    if verbose: print(f'{min_shape=}')
    valid_corner_slices = []
    for i, s_i in enumerate(min_shape):
        if i in fft_dims:
            # GOTCHA: parens in -(s_i//2) is needed to avoid surprising behavior with floor + negatives
            # Also we round up b/c fft puts 0 mode on the positive side so it can have extra element.
            valid_corner_slices.append([slice(None, s_i//2+s_i%2), slice(-(s_i//2), None)])
        else: valid_corner_slices.append([slice(None)]) # else select entire dim
    if rfft: del valid_corner_slices[fft_dims[-1]][-1] # last dim has only positive freqs (due to symmetry)
    if verbose: print(f'{valid_corner_slices=}')
    return itertools.product(*valid_corner_slices) # cartesian product gives all corners

class FNO_Layer(L.LightningModule):
    """ A single Nd FNO operator layer. """
    def __init__(self, in_channels=1, out_channels=1, k_modes=32, ndims=2, norm_groups=1,
                 dropout=0.0, activation=nn.SiLU):
        ''' pass norm_groups=0 to disable group norm or >1 for better group norm '''
        super().__init__()
        vars(self).update(locals()); del self.self

        if type(k_modes) is int:
                k_modes = ndims*[k_modes]
        def make_g(in_channels, out_channels): # why is this a function?
            g_shape = [in_channels, out_channels]+list(k_modes[:ndims-1]) + [k_modes[-1]//2+1, 2]
            scale = (2.0/in_channels)**0.5 # similar to kaiming initializaiton
            param = torch.randn(*g_shape)*scale
            return nn.Parameter(param)

        self.norm_layer = ToggleableGroupNorm(norm_groups, in_channels)

        ConvLayer = [nn.Conv1d, nn.Conv2d, nn.Conv3d][ndims-1]
        dropout_layer = [nn.Dropout1d, nn.Dropout2d, nn.Dropout3d][ndims-1]

        # Define the weights in the Fourier domain (complex values)
        g_channels = [in_channels, out_channels]
        self.g_mode_params = make_g(*g_channels)
        self.Wx_conv=ConvLayer(*g_channels, kernel_size=1, bias=False)
        self.dropout = dropout_layer(dropout) if dropout > 0 else lambda x: x
        self.activation = activation()

    def forward(self, u):
        u = torch.as_tensor(u, device=self.device)
        assert len(u.shape)==2+self.ndims # +1 for batch, +1 for channels
        # u.shape==[batch, in_channels, x, y, ...]

        u = self.norm_layer(u) # use the norm layer if it's here
        u = self.activation(u) # apply nonlinearity
        u = self.dropout(u) # dropout after nonlinearity because not all activations map 0 to 0

        # This is the FNO merge step: G(u) + Wx(u)
        return self._learned_fourier_transform_g(u) + self.Wx_conv(u)

    def _learned_fourier_transform_g(self, u):
        # Apply Fourier transform (last ndims need to be spatial!)
        # should FFT the last self.ndims modes, also we pad (if needed) to make low-pass work
        fft_dims = list(range(-self.ndims, 0))
        u_fft = torch.fft.rfftn(u, dim=fft_dims)

        g = torch.view_as_complex(self.g_mode_params) # Convert to complex dtype (makes shape "correct")
        g_padded_shape = list(g.shape[:-self.ndims])+list(u_fft.shape[-self.ndims:]) # fuse shapes

        # idea is: insert G into "G_padded" s.t. it applies a low pass filter, in practice: use optimized algorithms
        # & Apply learned weights in the Fourier domain (einsum does channel reduction)
        if tuple(g.shape)==tuple(g_padded_shape):
            g_padded=g # special optimization to juice out an extra time-step: just one einsum
            g_padded = g_padded[None] # add batch dimension
            assert u_fft.shape[1]==g_padded.shape[1]==g.shape[0] # check channel compatibility
            u_fft = torch.einsum('bi...,bio...->bo...', u_fft, g_padded) # LEGEND: [b,i,o]:=[batch,in,out] (dimensions)
        else: # really we just insert the einsum piece-wise into u_fft_out (padded), since it's more efficient
            warnings.warn('Not using special optimization! tuple(g.shape)!=tuple(g_padded_shape)')
            # NOTE: einsum only changes the number of channels! [batch, g_out_channels, *spatial_dims]
            u_fft_out = torch.zeros(u_fft.shape[0], g.shape[1], *u_fft.shape[2:], dtype=u_fft.dtype, device=u_fft.device)
            assert u_fft.shape[1]==g.shape[0]
            for corner in make_rfft_corner_slices(g_padded_shape, g.shape, fft_dims=fft_dims, verbose=False):
                u_fft_out[corner] = torch.einsum('bi...,bio...->bo...', u_fft[corner], g[corner][None]) #[None] adds batch dimension to g
                # LEGEND: [b,i,o]:=[batch,in,out] (dimensions)
            u_fft = u_fft_out

        # Apply inverse Fourier transform
        u_ifft = torch.fft.irfftn(u_fft, s=u.shape[-self.ndims:], dim=fft_dims).real
        # should IFFT the last self.ndims modes, also crop/pad to original shape

        assert u_ifft.shape[-self.ndims:]==u.shape[-self.ndims:]
        return u_ifft

class FNO(BasicLightningRegressor):
    """
    Essentially a stack of MORLayer-Nd layers + skip connections.
    Skip-connections are important to overcome the low-pass bottleneck!
    """
    hidden_state = None

    def __init__(self, in_channels=1, out_channels=1, hidden_channels=32, n_layers=4, hidden_norm_groups=1, out_norm_groups=1, **kwd_args):
        super().__init__()
        assert n_layers>=3

        ndims = {'ndims': kwd_args['ndims']} if 'ndims' in kwd_args else {} # always pass ndims, NOTE: kwd_args inside lambda not the same as outside
        ProjLayer = lambda *args, **kwd_args: CNN(*args, n_layers=2, hidden_channels=hidden_channels, **ndims, **kwd_args)
        self.layers = nn.ModuleList([ProjLayer(in_channels, hidden_channels)] +
            [FNO_Layer(hidden_channels, hidden_channels, norm_groups=hidden_norm_groups, **kwd_args) for _ in range(n_layers-2)] +
            [ProjLayer(hidden_channels, out_channels, out_norm_groups=out_norm_groups, input_activation=True)])

        self.final_skip_normalization = ToggleableGroupNorm(hidden_norm_groups, hidden_channels)
    def forward(self, X):
        X = self.layers[0](X) # lifting layer
        if self.hidden_state is not None:
            X = X + self.hidden_state
        for layer in self.layers[1:-1]:
            X=layer(X)+X # skip connections
        X = self.final_skip_normalization(X) # final skip connection normalization (there are no more skip blocks to do it)
        if self.hidden_state is not None:
            self.hidden_state = X
        return self.layers[-1](X) # projection layer

MOR_Operator = FNO # alias for backwards compatibility
