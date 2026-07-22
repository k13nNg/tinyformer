import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder
from .positional_encoding import Positional_Encoding

class Transformer(nn.Module):
    '''
    Implements the full Transformer model
    '''
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, d_ff, d_k, d_v, n_heads, N, max_seq_len = 512):
        super().__init__()

        # Embeddings
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # Positional encoding (shared is fine — same d_model)
        self.positional_encoding = Positional_Encoding(d_model, max_seq_len)

        self.encoder_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()

        for _ in range(N):
            self.encoder_layers.append(Encoder(d_model, d_ff, d_k, d_v, n_heads))
            self.decoder_layers.append(Decoder(d_model, d_ff, d_k, d_v, n_heads))

        self.linear = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt):
        # Encode
        src = self.positional_encoding(self.src_embedding(src))
        for encoder in self.encoder_layers:
            src = encoder(src)

        encoder_output = src

        # Decode
        tgt = self.positional_encoding(self.tgt_embedding(tgt))
        for decoder in self.decoder_layers:
            tgt = decoder(tgt, encoder_output)

        # Project to vocabulary
        return self.linear(tgt)