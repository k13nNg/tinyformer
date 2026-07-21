import torch
import torch.nn as nn

class Feed_Forward_Network(nn.Module):
    '''
    Implements the Feed Forward layer
    '''
    def __init__(self, d_model, d_ff):
        super().__init__()

        self.W_1 = torch.Linear(d_model, d_ff)
        self.W_2 = torch.Linear(d_ff, d_model)

    def forward(self, x):
        return self.W_2(nn.functional.relu(self.W_1(x)))