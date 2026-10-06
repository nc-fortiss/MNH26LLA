"""Step 1: convert the float16 release into normalised uint8 arrays (what the chip will see).

    python prepare_data.py
"""
from landing.config import CACHE_DIR, DATA_DIR
from landing.data import prepare

if __name__ == "__main__":
    print(f"source: {DATA_DIR}\ncache:  {CACHE_DIR}")
    for split in ("train", "val"):
        prepare(split)
