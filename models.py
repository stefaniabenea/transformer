import torch
import torch.nn as nn
import math

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
    
    def forward(self, x):
        
        return self.embedding(x) * math.sqrt(self.embedding.embedding_dim)
    
class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, embed_size)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2).float() * (-math.log(10000.0) / embed_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe)

    def forward(self, x):
        
        x = x + self.pe[:, :x.size(1), :]
        return x
    

class TransformerModel(nn.Module):
    def __init__(self, input_vocab_size, target_vocab_size, embed_size=512, num_heads=8, num_encoder_layers=3, num_decoder_layers=3, forward_expansion=4, dropout=0.1, max_len=5000):
        super().__init__()
        self.embed_size = embed_size
        
        self.src_embedding = TokenEmbedding(input_vocab_size, embed_size)
        self.tgt_embedding = TokenEmbedding(target_vocab_size, embed_size)
        self.positional_encoding = PositionalEncoding(embed_size, max_len)
        
        self.transformer = nn.Transformer(
            d_model=embed_size,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=embed_size * forward_expansion,
            dropout=dropout,
            batch_first=True  
        )
        
        self.fc_out = nn.Linear(embed_size, target_vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def make_src_padding_mask(self, src):
      
        src_mask = (src == 0)
        return src_mask  
    
    def make_tgt_padding_mask(self, tgt):
        
        tgt_mask = (tgt == 0)
        return tgt_mask
    
    
    def forward(self, src, tgt, tgt_mask=None):
    
        src_key_padding_mask = self.make_src_padding_mask(src)
        tgt_key_padding_mask = self.make_tgt_padding_mask(tgt)
        tgt_len = tgt.size(1)
        if tgt_mask is None:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(tgt.device)
        
        src_embed = self.dropout(self.positional_encoding(self.src_embedding(src)))
        tgt_embed = self.dropout(self.positional_encoding(self.tgt_embedding(tgt)))
        
        out = self.transformer(
            src_embed,
            tgt_embed,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            tgt_mask=tgt_mask
        )
        out = self.fc_out(out)
        return out
    
