import torch
import torch.nn as nn

class Positional_Encoding(nn.Module):
    '''
    Implements Positional Encoding
    '''
    def __init__(self, d_model, max_seq_len=512):
        super().__init__()

        pe = torch.zeros(max_seq_len, d_model)

        pos = torch.arange(0, max_seq_len).unsqueeze(1)
        div_term = 10000 ** (torch.arange(0, d_model, 2) / d_model)

        # even indices
        pe[:, 0::2] = torch.sin(pos / div_term) 
        # odd indices 
        pe[:, 1::2] = torch.cos(pos / div_term)  

        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(-2)
        
        return x + self.pe[:seq_len]
