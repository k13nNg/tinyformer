import math
import torch
import torch.nn as nn

def attention(Q, K, V):
    '''
    Compute the Scaled Dot-Product Attention
    '''
    d_k = Q.size(-1)

    return torch.softmax(Q @ K.T * 1 / math.sqrt(d_k), dim = -1) @ V

class Attention_Head(nn.Module):
    '''
    Implements a Single-Head Attention Block
    '''
    def __init__(self, d_model, d_k):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_k, bias= False)
        self.W_k = nn.Linear(d_model, d_k, bias= False)
        self.W_v = nn.Linear(d_model, d_k, bias= False)

    def forward(self, x):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        return attention(Q, K, V)

class Multi_Head_Attention:
    '''
    Implements a Multi-Head Attention Block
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

