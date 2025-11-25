import pandas as pd
import json
import jsonlines
import lancedb
import numpy as np
import pyarrow as pa
from sentence_transformers import SentenceTransformer


def get_model_from_path(model_path):
    # load model
    model = SentenceTransformer(model_path)
    return model


def build_table(input_path, model, encode_columns=[]):
    df = pd.read_excel(input_path)
    df = df.applymap(lambda x: str(x))

    # add an empty column for users to input 
    df["additional_comment"] = ""

    if not len(encode_columns):
        encode_columns = df.columns

    schema_items = []
    for col in encode_columns:
        df[f'{col}_embedding'] = df[col].apply(
            lambda x: np.array(model.encode(x), dtype=np.float32)#.tolist()
        )
        dimension = len(df[f'{col}_embedding'].iloc[0])

        schema_items += [
            pa.field(col, pa.string()),
            pa.field(f'{col}_embedding', pa.list_(pa.float32(), dimension)),
        ]
    schema = pa.schema(schema_items)

    # Convert to Arrow Table
    df = pa.Table.from_pandas(df, schema=schema, preserve_index=False)

    return df, schema


def df_to_db(db_path, table_name, df_schema):
    df, schema = df_schema

    db = lancedb.connect(db_path)# Replace with your actual path
    # Create or open the table
    if table_name not in db.table_names():
        db.create_table(table_name, data=df, schema=schema, mode='overwrite')
    print(f"db has built in {db_path}.")


def run_encode_vec_db(db_path):
    input_path = "../corpus/processed_table.xlsx"
    model_path = ("/aic-nas1/llm/model/sentence_transformers/"
        "all-MiniLM-L6-v2"
    )
    table_name = "ee_jira"
    encode_columns = []#["Summary", "Executive Summary", "Disposition Details"]

    model = get_model_from_path(model_path)

    df_schema = build_table(input_path, model, encode_columns=encode_columns)
    #print(type(df["Summary_embedding"].iloc[0][0]))
    df_to_db(db_path, table_name, df_schema)


def test_search_db(db_path):
    table_name = "ee_jira"
    model_path = ("/aic-nas1/llm/model/sentence_transformers/"
        "all-MiniLM-L6-v2"
    )
    db = lancedb.connect(db_path)# Replace with your actual path
    table = db.open_table(table_name)
    print(f"open a table with {len(table)} items.")
    #print(table.schema)
    #print(table.to_pandas().head())
    model = get_model_from_path(model_path)

    # Perform a vector similarity search
    query_text = "PCIe FATAL error"
    print(f"Search for {query_text}")
    print(".."*30)

    query_vector = model.encode(query_text)
    results = (
        table.search(query_vector, vector_column_name="Summary_embedding")
        .select(["Summary"]).limit(5).to_pandas()
    )
    print("Search results ---> ")
    print(results)


if __name__ == "__main__":
    db_path = "../DB/ee_jira_minilm"
    run_encode_vec_db(db_path)
    test_search_db(db_path)

