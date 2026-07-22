import torch 
import torch.nn as nn

from .attention import Masked_Multi_Head_Attention, Cross_Multi_Head_Attention
from .normalization import LayerNorm
from .feed_forward import Feed_Forward_Network

class Decoder(nn.Module):
    '''
    Implements the Decoder block
    '''

    def __init__(self, d_model, d_ff, d_k, d_v, n_heads):
        super().__init__()

        self.mmha = Masked_Multi_Head_Attention(d_model, d_k, d_v, n_heads)
        self.cmha = Cross_Multi_Head_Attention(d_model, d_k, d_v, n_heads)
        self.feed_forward = Feed_Forward_Network(d_model, d_ff)

        self.layer_norm_1 = LayerNorm(d_model)
        self.layer_norm_2 = LayerNorm(d_model)
        self.layer_norm_3 = LayerNorm(d_model)

    def forward(self, x, encoder_output):
        first_block = self.layer_norm_1(x + self.mmha(x))
        second_block = self.layer_norm_2(first_block + self.cmha(first_block, encoder_output))

        return self.layer_norm_3(second_block + self.feed_forward(second_block))
