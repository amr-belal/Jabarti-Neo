""" 
01- download , filter and clean corpus
======================================

step1 - Download & filter 

step 2 - Typer A text Cleaning (cleaner.py)
"""


from pathlib import Path

from huggingface_hub import hf_hub_download
import pandas as pd

from cleaning import (
    clean_dataframe,
    build_normalizer,
    normalize_text,
    prepare_document,
)

normalizer = build_normalizer()

REPO = "bakrianoo/jabarti-llm-dataset"

MAX_CHUNKS = 20
# download data in files (recommended paruqet format)

HF_FILES = {
    "phase1_train": "pretrain/phase1_train-00000-of-00001.parquet",
    "phase1_eval": "pretrain/phase1_eval-00000-of-00001.parquet",
    
    
    "phase2_train": "pretrain/phase2_train-00000-of-00001.parquet",
    "phase2_eval": "pretrain/phase2_eval-00000-of-00001.parquet",
    
    "ft_train": "finetune/train-00000-of-00001.parquet",
    "ft_eval": "finetune/eval-00000-of-00001.parquet",
}


TRAIN_SPLITS = {"phase1_train", "phase2_train"}
EVAL_SPLITS = {"phase1_eval", "phase2_eval", "ft_eval"}

OUT_DIR = Path(__file__).parent / "output"


def demo_normalizer():
    
    print("demo: Type B normalization")
    samples = [
        "جُمْهُورِيَّةُ مِصْرَ الْعَرَبِيَّة",      # heavy diacritics
        "أحمد إبراهيم آدم علىّ",                   # alef + ya variants
        "The   United    States",                 # extra spaces
    ]
    
    for s in samples:
        print(f"  before: {s}")
        print(f"  after : {normalize_text(s)}")
        print("=" * 40)



def download_and_filter():
    """Download raw HF split, apply hard criteria to train splits, write *_filtered.parquet """
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    
    for name, filename in HF_FILES.items():
        
        print(f"Downloading {name} from {REPO} ...")
        
        local = hf_hub_download(
            repo_id=REPO,
            repo_type = "dataset",
            filename=filename
            )
        df = pd.read_parquet(local)
        
        if name in TRAIN_SPLITS:
            
            before_filter = len(df)
            
            df = (
                df.sort_values(["article_id", "chunk_index"])
                  .groupby("article_id", sort=False)
                  .head(MAX_CHUNKS)
                  .reset_index(drop=True)  
            )
            
            after_filter = len(df)
            
            print(f"{name}: {before_filter} -> {after_filter} rows after filtering")
        output_path = OUT_DIR / f"{name}_filtered.parquet"
        df.to_parquet(output_path, index=False)
        

def clear_phase(phase, input_path, output_path):
    """
    Clear a phase of the pipeline by deleting its output file.
    """
    df = pd.read_parquet(input_path)
    
    print(f"source {phase} has {len(df)} rows")

    if "text" in df.columns:
        # pretraining article chunks -> full Type A cleanup
        cleaned_df = clean_dataframe(df)
    else:
        # finetune QA pairs: already clean and short, so the article cleaner
        # (section/min-length filters) would wipe them out. Just join Q + A.
        cleaned_df = df.copy()
        cleaned_df["text"] = (
            (cleaned_df["question"].fillna("") + "\n" + cleaned_df["answer"].fillna(""))
            .str.replace(r"[ \t]+", " ", regex=True)
            .str.strip()
        )
        cleaned_df = cleaned_df[cleaned_df["text"].str.len() > 0].reset_index(drop=True)
    
    removed_rows = len(df) - len(cleaned_df)
    
    print(f"cleaned {phase}: removed {removed_rows} rows, kept {len(cleaned_df)} rows")
    cleaned_df.to_parquet(output_path, index=False)
    
def main():
    
    demo_normalizer()
    
    download_and_filter()
    
    for name in TRAIN_SPLITS :
        input_path = OUT_DIR / f"{name}_filtered.parquet"
        output_path = OUT_DIR / f"{name}_clean.parquet"
        clear_phase(name, input_path, output_path)
        
    for name in EVAL_SPLITS :
        input_path = OUT_DIR / f"{name}_filtered.parquet"
        output_path = OUT_DIR / f"{name}_clean.parquet"
        clear_phase(name, input_path, output_path)
        
        
if __name__ == "__main__":
    main()