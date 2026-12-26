""" 
 attention.py -- Implementation of attention mechanisms for the LLM and multihead causal self-attention.
 
 input (B , seq_len , d_model) --> output (B , seq_len , d_model) Batch size B, sequence length seq_len, embedding dimension d_model
"""

import torch 
import torch.nn as nn
import torch.nn.functional as F
class MultiHeadAttention(nn.Module):
    
    # def __init__(self, config):
    #     super().__init__()
        
    #     self.d_k = config.d_k
    #     self.n_heads = config.n_heads
        
        
    #     self.w_q = nn.Linear(                # weigths for query Q linear layer from input embeddings
    #         config.d_model , config.d_model , bias=config.qkv_bias  # linear layer from input embeddings to query Q with d_model * d_model dimension and optional bias
    #     )
    #     self.w_k = nn.Linear(                # weigths for key K linear layer from input embeddings
    #         config.d_model , config.d_model , bias=config.qkv_bias  # linear layer from input embeddings to key K with d_model * d_model dimension and optional bias
    #     )
    #     self.w_v = nn.Linear(                # weigths for value V linear layer from input embeddings
    #         config.d_model , config.d_model , bias=config.qkv_bias  # linear layer from input embeddings to value V with d_model * d_model dimension and optional bias
    #     )
    # #  final step is to combine the outputs of all heads into a single output vector of dimension d_model. This is done by concatenating the outputs of all heads and passing them through a linear layer.
    
    # # final step also has its own weights and bias, which are learned during training. The final output of the multi-head attention mechanism is a vector of dimension d_model that captures the relationships between the input tokens in a more expressive way than a single attention head could.
    
    #     self.w_o = nn.Linear(                # weigths for output linear layer from concatenated heads to output embeddings
    #         config.d_model , config.d_model   # linear layer from concatenated heads to output embeddings with d_model * d_model dimension and optional bias
    #     )
        
        
    #     mask = torch.tril(
    #         torch.ones(config.max_seq_len , config.max_seq_len , dtype=torch.bool)  # lower triangular matrix of ones with shape (max_seq_len , max_seq_len) to mask future tokens in the attention mechanism
            
    #     )
        
    #     # we need for mask buffer kind of tensor that is not a parameter but is part of the model state, so we register it as a buffer
    #     # parameters are learned during training, but buffers are not. Buffers are used for things like running statistics in batch normalization or masks in attention mechanisms.
    #     # next step : save the mask as a buffer so that it is part of the model state but not a parameter that is learned during training. This way, we can use the mask during inference without having to recompute it every time.
    #     self.register_buffer("mask" , mask , persistent=False)  # register the mask as a buffer so that it is part of the model state but not a parameter that is learned during training. persistent=False means that the buffer will not be saved in the model state dict, which is useful for things like masks that are not needed during inference.
    #     # now it is registered as a buffer, we can use it in the forward pass to mask future tokens in the attention mechanism. we can use is as self.mask in the forward pass to apply the mask to the attention scores before applying the softmax function.
        
    
    # def forward(self , x):
    #     pass
    
    
    def __init__(self, config):
        super().__init__()
        
        pos = torch.arange(config.max_seq_len)   # ALiBI
        
        
        self.n_heads = config.n_heads 
        
        m_heads = torch.arange(1,self.n_heads+1)  # ALiBI
        
        self.d_k = config.d_k 
        
        self.W_q = nn.Linear(config.d_model , config.d_model , bias=False)
        self.W_k = nn.Linear(config.d_model , config.d_model , bias=False)
        self.W_v = nn.Linear(config.d_model , config.d_model , bias=False)
        
        self.W_o = nn.Linear(config.d_model , config.d_model)
        
        
        distance = pos[: , None] - pos[None , :]  # : means take all numbers as it is // None in pt means add new dim shape with 1 // if the pos = (4, ) it will be (4,1) this will be suitable for broadcasting in pytorch
        self.register_buffer("distance",distance,persistent=False) #  pos[: , None] for rows , // pos[None , :] for cols   # ALiBI
        
        slopes = 2**(-8*m_heads / self.n_heads).float()
        self.register_buffer("slopes", slopes, persistent=False)
        
                
        mask = torch.tril(
            torch.ones(config.max_seq_len , config.max_seq_len , dtype = torch.bool )
        )
        
        self.register_buffer("mask",mask ,persistent=False )
        
        
    def forward(self , x ):
        batch_size , seq_len , d_model = x.shape 
        
        q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2) # => (B, n_heads, T, d_k)
        v = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        scores = q @ k.transpose(-2, -1)
        scores = scores / self.d_k**0.5
        
        # make all shapes equal by broacasting idea
        penalty= self.slopes.view(1,self.n_heads,1,1) * self.distance[:seq_len , :seq_len]  # (1, n_heads, T, T)
        scores = scores - penalty # (B, n_heads, T, T)
                         #self.slopes.view(1,self.n_heads,1,1) * self.distance[:seq_len , :seq_len] ==>slopes:     (1, 12, 1, 1)
                                                                                                   #==>distance:          (T, T)
                                                                                                   #==>result :    (1, 12, T, T)
        scores = scores.masked_fill(~self.mask[:seq_len, :seq_len], float("-inf"))
        
        weights = F.softmax(scores, dim=-1)
        out = weights @ v

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)

        return self.W_o(out), weights