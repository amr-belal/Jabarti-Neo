"""
Lesson 3: why does a transformer need position information?
Put this file in the root of Jabarti-Neo and run: python lesson03_why_position.py
"""

import torch
import torch.nn.functional as F
import torch.nn as nn


from jabarti_llm.tokenizer import Tokenizer

tok = Tokenizer.from_file()
torch.manual_seed(0)

d= 64 


a = "الولد ضرب الكرة"
b = "الكرة ضرب الولد"


ids_a = torch.tensor([tok.encode(a)])
ids_b = torch.tensor([tok.encode(b)])

print("ids_a", ids_a)
print("ids_b", ids_b)

emb = nn.Embedding(tok.vocab_size, d)
pos = nn.Embedding(64, d)
Wq, Wk, Wv = (nn.Linear(d, d, bias=False) for _ in range(3))

def attention(x):
    """one attention layer, no mask: every token looks at every token"""
    return F.scaled_dot_product_attention(Wq(x) , Wk(x) , Wv(x))

def out_for_word(ids , x_out , word):
    """ output for a specific word in the input sequence"""
    
    i = ids[0].tolist().index(word)
    
    return x_out[0][i]

word_id = tok.encode("الولد")[0]


print(f"\nwe follow token id {word_id} = {tok.tokenize('الولد')[-1]!r}")


for use_pos in (True , False):
    with torch.no_grad():
        xa , xb  = emb(ids_a) , emb(ids_b)
        if use_pos:
            xa  = xa + pos(torch.arange(ids_a.size(1)))
            xb  = xb + pos(torch.arange(ids_b.size(1)))
        ya, yb = attention(xa) , attention(xb)
        va , vb = out_for_word(ids_a , ya , word_id) , out_for_word(ids_b , yb , word_id)
        print(f"\nuse_pos={use_pos} : {va @ vb.T:.4f} = {va.norm():.4f} * {vb.norm():.4f} * cos(theta) , cos(theta)={F.cosine_similarity(va , vb , dim=0):.4f}")
        diff = (va - vb).abs().max().item()
        print(f"  |va - vb|_max = {diff:.4f}")
        
    label = "with position" if use_pos else "without position"
    print(f"{label}: output of that token in A vs in B, max difference = {diff:.6f}")