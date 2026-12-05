"""
config.py -> the single source of truth for every model dimension
"""


from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    
    vocab_size: int = 32000
    d_model: int = 786  # embedding dimension width]
    dropout: float = 0.1
    max_seq_len: int = 1024
    