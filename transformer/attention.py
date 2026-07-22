import math
import torch
import torch.nn as nn

def attention(Q, K, V, mask = None):
    '''
    Computes the Scaled Dot-Product Attention
    '''
    d_k = Q.size(-1)

    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    # if computing attention in Masked Multi-Head Attention
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    return torch.softmax(scores, dim=-1) @ V

class Attention_Head(nn.Module):
    '''
    Implements a Single-Head Attention block
    '''
    def __init__(self, d_model, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_k, bias= False)
        self.W_k = nn.Linear(d_model, d_k, bias= False)
        self.W_v = nn.Linear(d_model, d_k, bias= False)

    def forward(self, x, mask=None):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        return attention(Q, K, V, mask)

class Multi_Head_Attention(nn.Module):
    '''
    Implements a Multi-Head Attention block
    '''
    def __init__(self, d_model, d_k, d_v, n_heads):
        super().__init__()

        assert d_model % n_heads == 0, "Please make sure n_heads divides d_model"

        self.n_heads = n_heads
        
        self.W_o = nn.Linear(n_heads * d_v, d_model)

        self.heads = nn.ModuleList()

        for _ in range(n_heads):
            self.heads.append(
                Attention_Head(d_model, d_k)
            )

    def forward(self, x):
        results = []

        for h in self.heads:
            results.append(h(x))

        # concatenate along the feature dimension 
        concat_tensor = torch.concat(results, dim=-1)

        return self.W_o(concat_tensor)

class Masked_Multi_Head_Attention(nn.Module):
    '''
    Implements a Masked Multi-Head Attention Block
    '''
    def __init__(self, d_model, d_k, d_v, n_heads, max_seq_len= 512):
        super().__init__()

        assert d_model % n_heads == 0, "Please make sure n_heads divides d_model"

        self.n_heads = n_heads
        
        self.W_o = nn.Linear(n_heads * d_v, d_model)

        self.register_buffer('mask', torch.tril(torch.ones(max_seq_len, max_seq_len)))

        self.heads = nn.ModuleList()

        for _ in range(n_heads):
            self.heads.append(
                Attention_Head(d_model, d_k)
            )
    
    def forward(self, x):
        seq_len = x.size(-2)
        mask = self.mask[:seq_len, :seq_len]

        results = [h(x, mask) for h in self.heads]
        concat_tensor = torch.cat(results, dim=-1)

        return self.W_o(concat_tensor)
    
class Cross_Attention_Head(nn.Module):
    '''
    Implements a Single-Head Cross-Attention block for the decoder, which takes Q and K from the encoder, and V from the first block of the decoder
    '''
    def __init__(self, d_model, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_k, bias=False)

    def forward(self, x, encoder_output):
        Q = self.W_q(x)
        K = self.W_k(encoder_output)
        V = self.W_v(encoder_output)
        
        return attention(Q, K, V)

class Cross_Multi_Head_Attention(nn.Module):
    '''
    Implements a Multi-Head Cross-Attention block
    '''
    def __init__(self, d_model, d_k, d_v, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "Please make sure n_heads divides d_model"

        self.W_o = nn.Linear(n_heads * d_v, d_model)
        self.heads = nn.ModuleList([
            Cross_Attention_Head(d_model, d_k) for _ in range(n_heads)
        ])

    def forward(self, x, encoder_output):
        results = [h(x, encoder_output) for h in self.heads]
        concat_tensor = torch.cat(results, dim=-1)
        return self.W_o(concat_tensor)