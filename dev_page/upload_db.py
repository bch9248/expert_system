import streamlit as st
import json
import os
import pandas as pd
import torch
from datasets import Dataset
from scripts.utils import Excel2Json
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from datetime import datetime
import numpy as np
import lancedb
import gc
import torch
import pyarrow as pa


def preprocess(train_path):
    # Configuration
    model_path = "/aic-nas1/llm/model/sentence_transformers/all-MiniLM-L6-v2"
    db_path = "./DB/ee_jira_minilm"  # Can also be passed as a parameter
    table_name = "ee_jira"
    encode_columns = [
        "Key", "Summary", "Executive Summary", "Dell Component", "Root Cause",
        "Disposition Type", "Platform Found", "Status", "Disposition Details", "Last Comment", "additional_comment"
    ]

    # Load model
    model = SentenceTransformer(model_path)

    # Load Excel data
    df = pd.read_excel(train_path)
    df = df.applymap(lambda x: str(x))  # Ensure all data is string

    df["additional_comment"] = ""  # Add an empty column for user input

    if not encode_columns:
        encode_columns = df.columns

    # Store to LanceDB
    db = lancedb.connect(db_path)

    # Build Arrow schema
    schema_items = []
    for col in encode_columns:
        # Temporarily embed to get embedding length
        dim = len(model.encode("temp"))
        schema_items.append(pa.field(col, pa.string()))
        schema_items.append(pa.field(f"{col}_embedding", pa.list_(pa.float32(), dim)))
    schema = pa.schema(schema_items)



    if table_name not in db.table_names():
        row_count_before = 0

        # Compute embeddings
        for col in encode_columns:
            df[f"{col}_embedding"] = df[col].apply(lambda x: np.array(model.encode(x), dtype=np.float32))

        table_data = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
        db.create_table(table_name, data=table_data, schema=schema, mode="overwrite")
        row_count_after = len(df)
    else:
        print(1)
        table = db.open_table(table_name)
        existing_df = table.to_pandas()
        row_count_before = len(existing_df)

        # Separate content and embeddings
        existing_content_df = existing_df[encode_columns].applymap(str)
        existing_embedding_df = existing_df[[f"{col}_embedding" for col in encode_columns]]
        existing_df_combined = existing_content_df.copy()
        for col in existing_embedding_df.columns:
            existing_df_combined[col] = existing_embedding_df[col]

        new_df = df[encode_columns].applymap(str)
        new_keys = set(new_df["Key"])
        existing_keys = set(existing_content_df["Key"])
        print(f"Existing keys: {len(existing_keys)}, New keys: {len(new_keys)}")

        updated_rows = []
        new_rows = []

        for _, new_row in new_df.iterrows():
            key = new_row["Key"]
            print(f"Processing key: {key}")
            if key in existing_keys:
                print("2")
                # Merge with existing
                existing_index = existing_content_df[existing_content_df["Key"] == key].index[0]
                existing_row = existing_content_df.loc[existing_index]

                merged_row = {}
                for col in encode_columns:
                    old_val = existing_row[col]
                    print(f"Old value for {col}: {old_val}")
                    new_val = new_row[col]
                    print(f"New value for {col}: {new_val}")
                    if not old_val or old_val == "nan":
                        merged_row[col] = new_val
                    elif not new_val or new_val == "nan":
                        merged_row[col] = old_val
                    else:
                        merged_row[col] = f"{old_val}\n{new_val}" if old_val != new_val else old_val

                    print(f"Merged row for {col}: {merged_row[col]}")

                # Re-embed merged row
                for col in encode_columns:
                    merged_row[f"{col}_embedding"] = np.array(model.encode(merged_row[col]), dtype=np.float32)

                updated_rows.append(merged_row)
            else:
                # Brand new row
                print("1")
                new_entry = new_row.to_dict()
                for col in encode_columns:
                    new_entry[f"{col}_embedding"] = np.array(model.encode(new_entry[col]), dtype=np.float32)
                new_rows.append(new_entry)

        # Convert updated and new to DataFrame
        updated_df = pd.DataFrame(updated_rows)
        new_df = pd.DataFrame(new_rows)

        # Keep only the existing rows NOT in the upload (untouched ones)
        untouched_df = existing_df_combined[~existing_content_df["Key"].isin(new_keys)].reset_index(drop=True)

        # Final full table = untouched + updated + new
        final_df = pd.concat([untouched_df, updated_df, new_df], ignore_index=True)
        row_count_after = len(final_df)

        # Store safely
        table_data = pa.Table.from_pandas(final_df, schema=schema, preserve_index=False)
        db.create_table(table_name, data=table_data, schema=schema, mode="overwrite")

    preview_rows = table_data.to_pandas().head(100).to_dict(orient="records")
    st.info(f"Rows before: {row_count_before}, Rows after: {row_count_after}")

    return db_path, f"Table '{table_name}' updated successfully", preview_rows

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
            db_path, status_message, preview_rows = preprocess(train_path)
            st.success(f"Preprocessed data stored at: {db_path}")
            st.info(status_message)

            # st.write("🧾 Sample of inserted rows:")
            # for i, row in enumerate(preview_rows):
            #     st.write(f"Row {i+1}:")
            #     st.json(row)

            # st.success(f"Preprocessed data saved: {train_json}, {corpus_path}")

            
    #elif option == "Train":
    #    input_root = f"models"
    #    src_model_path = f"{input_root}/bge-base-zh-v1.5"
    #    # batchsize = 32
    #    # epochs = 15
    #    batchsize = st.number_input("Batch Size", min_value=1, value=4)
    #    epochs = st.number_input("Epochs", min_value=1, value=3)
    #    if st.button("Start Training"):
    #        with st.status("🚀 Training in progress...", expanded=True) as status:
    #            trained_model_path = train(input_root, src_model_path, batchsize, epochs, gpu_id=0)
    #            # st.success(f"Model trained and saved at: {trained_model_path}")
    #            status.update(label=f"Model trained and saved at: {trained_model_path}", state="complete")
    #        gc.collect()  # Run garbage collection
    #        torch.cuda.empty_cache()  # Free GPU memory (if using PyTorch)
    #        st.write(f"generating vector DB ...")
    #        generate_vector_db("Expert_system", "models/model", "RAGdb/corpus.json", "Expert_system")
    #        st.success("✅ Vector database creation completed.")

    #elif option == "Model & data Info":
    #    model_path = "models/model/model.safetensors"
    #    json_path = "RAGdb/corpus.json"
    #    train_json_path = "Inputs/train.json"
    #    test_json_path = "Inputs/test.json"
        
