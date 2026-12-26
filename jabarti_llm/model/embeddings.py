"""
 embeddings.py --> token ids to the vectors that  the model actually reads 
"""


import torch
from torch import nn



class InputEmbeddings(nn.Module):
    """ embeddings for the input tokens """
    def __init__(self ,config):
        super().__init__() 
        self.max_seq_len = config.max_seq_len
        # self.vocab_size = config.vocab_size
        # self.d_model = config.d_model
        self.dropout = nn.Dropout(config.dropout) # dropout layer to prevent overfitting
        
        self.token_embeddings = nn.Embedding(
            config.vocab_size  , config.d_model
        )
        
        # self.position_embeddings = nn.Embedding(  # we will cover positionsal emdeddings updates soon 
        #     config.max_seq_len , config.d_model
        # )  # we applied ALiBi so we donot need it anymore 
        
        
    def forward(self, token_ids: torch.Tensor , position_offset:int = 0) -> torch.Tensor:
        _ , seq_len = token_ids.shape
        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(f"Position offset {position_offset} + sequence length {seq_len} exceeds maximum {self.max_seq_len}")
        positions = torch.arange(
            position_offset, position_offset + seq_len, device=token_ids.device
        )
        tokens = self.token_embeddings(token_ids)
        # pos = self.position_embeddings(positions)
        
        return self.dropout(tokens )  #+ pos)