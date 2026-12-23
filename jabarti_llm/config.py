"""
config.py -> the single source of truth for every model dimension
"""


from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    
    vocab_size: int = 32000
    d_model: int = 768  # embedding dimension width]
    dropout: float = 0.1
    max_seq_len: int = 1024
    
    n_heads: int = 12   # (d_model / n_heads) must be an integer not float 
    
    qkv_bias: bool = False  # whether to use bias in QKV linear layers
    @property
    def d_k(self):
        return self.d_model // self.n_heads # must be an integer not float