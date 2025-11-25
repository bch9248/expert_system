import streamlit as st
import json
import os
import pandas as pd
import torch
from datasets import Dataset
from EMC.utils import Excel2Json
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from datetime import datetime
import numpy as np
import lancedb
import gc
import torch

def preprocess(train_file, test_file='', task='all', negative_augmentation=False):
    os.makedirs("Inputs", exist_ok=True)
    EMC_train_oup_file = "Inputs/train.json"
    EMC_test_oup_file = "Inputs/test.json"
    
    Excel2Json(train_file, EMC_train_oup_file, sheet_name=task)
    if len(test_file)>0:
        Excel2Json(test_file, EMC_test_oup_file)
    
    with open(EMC_train_oup_file, 'r') as file:
        content = file.read()
    parsed_data = json.loads(content)
    
    corpus_path = "RAGdb"
    os.makedirs(corpus_path, exist_ok=True)
    
    corpus = {i: f"{d['instruct']}:\n\n\n:{d['output']}" for i, d in enumerate(parsed_data)}
    with open(f"{corpus_path}/corpus.json", 'w') as f:
        json.dump(corpus, f, ensure_ascii=False, indent=4)
    if len(test_file)>0:
        return EMC_train_oup_file, EMC_test_oup_file, corpus_path
    else:
        return EMC_train_oup_file, corpus_path

def train(input_root, src_model_path, batchsize=32, epochs=15, gpu_id=0):
    def no_model_card(self, *args, **kwargs):
        pass

    
    input_file = "Inputs/train.json"
    
    with open(input_file, 'r') as file:
        parsed_data = json.load(file)
    
    anchor_lst, positive_lst = [], []
    sep = ":\n\n\n:"
    for e in parsed_data:
        query_normalized = e['instruct']
        anchor_lst.append(query_normalized)
        positive_lst.append(f"{query_normalized}{sep}{e['output']}")
    
    
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    st.write(f"using gpu cuda:{gpu_id}s")
    print(f"using gpu cuda:{gpu_id}s")
    if "model" not in st.session_state:
        # st.session_state.model = load_model()
        st.session_state.model = SentenceTransformer(src_model_path, device=f"cuda:{gpu_id}")
    
    st.write(f"Training on device: {device}")
    
    train_dataset = Dataset.from_dict({"anchor": anchor_lst, "positive": positive_lst})
    print(f"len(anchor_lst) = {len(anchor_lst)}")
    st.session_state.loss = losses.MultipleNegativesRankingLoss(st.session_state.model)
    
    model_save_path = f"{input_root}/model"
    os.makedirs(model_save_path, exist_ok=True)
    
    
    st.session_state.trainer = SentenceTransformerTrainer(
        model=st.session_state.model,
        args=SentenceTransformerTrainingArguments(
            output_dir=model_save_path,
            num_train_epochs=epochs,
            per_device_train_batch_size=batchsize,
            save_strategy="no",            
        ),
        train_dataset=train_dataset,
        loss=st.session_state.loss,
    )
    st.session_state.trainer._create_model_card = no_model_card
    st.session_state.trainer.train()
    st.session_state.trainer.save_model(model_save_path)
    # Free memory manually
    del st.session_state.model, st.session_state.trainer, st.session_state.loss  # Delete the model
    gc.collect()  # Run garbage collection
    torch.cuda.empty_cache()  # Clear unused memory
    torch.cuda.ipc_collect()  # Collect any IPC tensors
    
    return model_save_path


def test(model_path, corpus_path, top_k=5):
    input_file = "Inputs/test.json"
    with open(input_file, 'r') as file:
        parsed_data = json.load(file)
    
    with open(corpus_path) as f:
        corpus = json.load(f)
    
    embeddings = SentenceTransformer(model_path)
    corpus_embeddings = embeddings.encode(list(corpus.values()), convert_to_tensor=True)
    
    results = []
    for inst in parsed_data:
        query_embedding = embeddings.encode(inst['instruct'], convert_to_tensor=True)
        similarity_scores = embeddings.similarity(query_embedding, corpus_embeddings)[0]
        _, top_indices = torch.topk(similarity_scores, k=top_k)
        
        retrieved_texts = [corpus[idx.cpu().numpy().tolist()] for idx in top_indices]
        results.append({
            "Query": inst['instruct'],
            "Retrieved Texts": retrieved_texts,
        })
    
    return pd.DataFrame(results)


def validate_lancedb(lancedb_data, verbose=False):
    """Check if any vector in LanceDB contains NaN values."""
    nan_vectors = [entry for entry in lancedb_data if np.isnan(entry["vector"]).any()]

    if verbose:
        last_10_keys = [dic['content'] for dic in lancedb_data[-10:]]
        print("Last 10 corpus keys:", last_10_keys)

    if nan_vectors:
        print("⚠️ Entries with NaNs in the vector:")
        for entry in nan_vectors:
            print(entry)
    else:
        print("✅ No NaNs found in the vectors.")

def generate_vector_db(dataset_name, model_path, corpus_path, db_path):
    """
    Generates a vector database from a text corpus using SentenceTransformer.

    Parameters:
    - dataset_name: Name of the dataset (used as table name).
    - model_path: Path to the SentenceTransformer model.
    - corpus_path: Path to the JSON corpus file.
    - db_path: Path to store the LanceDB database.
    """

    st.write(f"🚀 Loading model from {model_path}...")
    st.session_state.model = SentenceTransformer(model_path)

    st.write(f"📖 Loading corpus from {corpus_path}...")
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    st.write("🔄 Generating embeddings...")
    lancedb_data = [
        {
            "id": k,
            "content": v,
            "vector": st.session_state.model.encode(v).tolist()
        }
        for k, v in corpus.items()
    ]

    # Validate vectors
    validate_lancedb(lancedb_data)

    # Save to LanceDB
    st.write(f"💾 Saving vectors to LanceDB at {db_path}...")
    db = lancedb.connect(db_path)
    table = db.create_table(dataset_name, data=lancedb_data, mode='overwrite')

    del st.session_state.model
    gc.collect()  # Run garbage collection
    torch.cuda.empty_cache()  # Clear unused memory
    torch.cuda.ipc_collect()  # Collect any IPC tensors



# Function to get last modified date
def get_last_modified(file_path):
    if os.path.exists(file_path):
        timestamp = os.path.getmtime(file_path)
        return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")
    return "File not found"

# Function to get the number of key-value pairs in JSON
def get_json_key_count(json_file):
    if os.path.exists(json_file):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return len(data) if isinstance(data, dict) else "Not a valid JSON dictionary"
    return "File not found"
def get_jsonl_key_count(jsonl_file):
    """Returns the count of keys in the first valid JSONL record."""
    try:
        with open(jsonl_file, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
            
            if not first_line:
                return "Empty file or invalid JSONL format."
            
            first_record = json.loads(first_line)
            return len(first_record)
    except json.JSONDecodeError as e:
        return f"Error decoding JSON: {e}"
    except FileNotFoundError:
        return "File not found. Please check the file path."

def main():
    # Streamlit UI
    st.title("Model Training and Testing")
    for key in st.session_state.keys():
        del st.session_state[key]
    option = st.selectbox("Choose an operation", [ "Preprocess", "Train", "Model & data Info"])

    if option == "Preprocess":
        train_file = st.file_uploader("Upload Train Excel File", type=["xlsx"])
        # test_file = st.file_uploader("Upload Test Excel File", type=["xlsx"])
        # if st.button("Run Preprocess") and train_file and test_file:
        if st.button("Run Preprocess") and train_file:
            train_path = "uploaded_train.xlsx"
            # test_path = "uploaded_test.xlsx"
            
            with open(train_path, "wb") as f:
                f.write(train_file.getbuffer())
            # with open(test_path, "wb") as f:
            #     f.write(test_file.getbuffer())
            
            # train_json, test_json, corpus_path = preprocess(train_path, test_path)
            train_json, corpus_path = preprocess(train_path)
            
            # st.success(f"Preprocessed data saved: {train_json}, {test_json}, {corpus_path}")
            st.success(f"Preprocessed data saved: {train_json}, {corpus_path}")
            
    elif option == "Train":
        input_root = f"models"
        src_model_path = f"{input_root}/bge-base-zh-v1.5"
        # batchsize = 32
        # epochs = 15
        batchsize = st.number_input("Batch Size", min_value=1, value=4)
        epochs = st.number_input("Epochs", min_value=1, value=3)
        if st.button("Start Training"):
            with st.status("🚀 Training in progress...", expanded=True) as status:
                trained_model_path = train(input_root, src_model_path, batchsize, epochs, gpu_id=0)
                # st.success(f"Model trained and saved at: {trained_model_path}")
                status.update(label=f"Model trained and saved at: {trained_model_path}", state="complete")
            gc.collect()  # Run garbage collection
            torch.cuda.empty_cache()  # Free GPU memory (if using PyTorch)
            st.write(f"generating vector DB ...")
            generate_vector_db("Expert_system", "models/model", "RAGdb/corpus.json", "Expert_system")
            st.success("✅ Vector database creation completed.")

    elif option == "Model & data Info":
        model_path = "models/model/model.safetensors"
        json_path = "RAGdb/corpus.json"
        train_json_path = "Inputs/train.json"
        test_json_path = "Inputs/test.json"
        
        st.subheader("Model File Information")
        st.write(f"📂 **File Path:** `{model_path}`")
        st.write(f"🕒 **Last Modified:** `{get_last_modified(model_path)}`")
        
        # Display JSON File Info
        st.subheader("corpus JSON File Information")
        st.write(f"📂 **File Path:** `{json_path}`")
        json_key_count = get_json_key_count(json_path)
        st.write(f"🔑 **Number of Key-Values:** `{json_key_count}`")
        st.write(f"🕒 **Last Modified:** `{get_last_modified(json_path)}`")
        
        # Display train File Info
        st.subheader("train JSON File Information")
        st.write(f"📂 **File Path:** `{train_json_path}`")
        json_key_count = get_jsonl_key_count(train_json_path)
        st.write(f"🔑 **Number of Key-Values:** `{json_key_count}`")
        st.write(f"🕒 **Last Modified:** `{get_last_modified(train_json_path)}`")
    
    