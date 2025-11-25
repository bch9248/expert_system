import lancedb
import json
import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# from rank_bm25 import BM25Okapi
from transformers import BertTokenizer

def Validate_lancedb(lancedb_data, verbose=False):
    nan_vectors = [
        entry for entry in lancedb_data if np.isnan(entry["vector"]).any()
    ]
    if verbose:
        last_10_keys = [dic['content'] for dic in lancedb_data[-10:]]
        print(last_10_keys)

    # Print problematic entries
    if nan_vectors:
        print("Entries with NaNs in the vector:")
        for entry in nan_vectors:
            print(entry)
    else:
        print("No NaNs found in the vectors.")


dataset_name="RF"
# dataset_name="EMC"

model = SentenceTransformer(f'models/{dataset_name}_model')

# read corpus
with open(f"corpus/{dataset_name}_corpus.json") as f:
    corpus = json.load(f)
# lanceDB corpus
# =======================================================
lancedb_data = [
    {
        "id": k,
        "content": v,
        "vector": model.encode(v).tolist()
    }
    for k, v in corpus.items()
]
Validate_lancedb(lancedb_data)

# save to lancedb
db = lancedb.connect(f'{dataset_name}')
table = db.create_table(f'{dataset_name}', data=lancedb_data, mode='overwrite')

# =======================================================
# BM25 corpus
# tokenizer = BertTokenizer.from_pretrained("models/bert-base-multilingual-cased")
# tokenized_corpus = [tokenizer.tokenize(v) for k,v in corpus.items()]
# bm25 = BM25Okapi(tokenized_corpus)

