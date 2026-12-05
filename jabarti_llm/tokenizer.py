""" 
Tokenizer for Jabarti LLM.
"""


from pathlib import Path
from tokenizers import Tokenizer as BackingTokenizer


DEFAULT_TOKENIZER_PATH = Path(__file__).parent / "assets" / "tokenizer.json"

class Tokenizer:
    """ tokenizer for our model not hf"""
    
    # read the tokenizer from the json file and wrap it in a class to provide a simple interface
    PAD = 0
    UNK = 1
    BOS = 2
    EOS = 3
    SEP = 4
    AR = 5
    EN = 6
    SYS = 7
    USER = 8
    ASST = 9

    _SPECIAL_TOKENS = {  # noqa: RUF012
        "[PAD]": PAD, "[UNK]": UNK, "[BOS]": BOS, "[EOS]": EOS, "[SEP]": SEP,
        "[AR]": AR, "[EN]": EN, "[SYS]": SYS, "[USER]": USER, "[ASST]": ASST,
    }

    def __init__(self, backing_tokenizer: BackingTokenizer):
        self._tokenizer = backing_tokenizer
        
    @classmethod
    def from_file(cls , path = DEFAULT_TOKENIZER_PATH):
        """ load the tokenizer from a json file """
        
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found at {path}")
        
        
        backing_tokenizer = BackingTokenizer.from_file(str(path))
        return cls(
            backing_tokenizer
            )
        
        
    def normalize(self , text:str) ->str : 
        return self._tokenizer.normalizer.normalize_str(text) 
    
    def encode(self , text:str , add_special_tokens:bool = False)-> list[int]:
        return self._tokenizer.encode(text , add_special_tokens=add_special_tokens).ids # return the list of token ids
    
    def tokenize (self , text:str , add_special_tokens:bool = False) -> list[str]:
        return self._tokenizer.encode(text , add_special_tokens=add_special_tokens).tokens # return the list of tokens
    
    def decode(self , token_ids:list[int] , skip_special_tokens:bool = False) -> str:
        return self._tokenizer.decode(token_ids , skip_special_tokens=skip_special_tokens) # return the decoded string
    
    
    
    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()