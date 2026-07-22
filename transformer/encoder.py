from .attention import Multi_Head_Attention
from .normalization import LayerNorm
from .positional_encoding import Positional_Encoding
from .feed_forward import Feed_Forward_Network

import torch.nn as nn

class Encoder(nn.Module):
    '''
    Implements the Encoder block
    '''
    def __init__(self, d_model, d_ff, d_k, d_v, n_heads):
        super().__init__()

        self.d_model = d_model
        self.mha = Multi_Head_Attention(d_model, d_k, d_v, n_heads)
        
        # use separate layer norms to avoid sharing gradients
        self.layer_norm_1 = LayerNorm(d_model)
        self.layer_norm_2 = LayerNorm(d_model)

        self.feed_forward = Feed_Forward_Network(d_model, d_ff)

    def forward(self, x):
        first_block = self.layer_norm_1(x + self.mha(x))

        return self.layer_norm_2(first_block + self.feed_forward(first_block))