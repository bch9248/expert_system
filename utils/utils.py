import pandas as pd
import yaml
import math
import os
import glob
import shutil
import numpy as np
from torch import nn
import torch
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
import json
def ReadJson(file:str) -> dict:
    with open(file) as json_data:
        data_dict = json.load(json_data)
        json_data.close()
    return data_dict

def Save_json(indict:dict, outpPath: str) -> None:
    # Write the dictionary to the JSON file
    output_file_path=f"{outpPath}"
    with open(output_file_path, "w", encoding="utf-8") as json_file:
        json.dump(indict, json_file, ensure_ascii=False)

def read_yaml_file(file_path:str):
    with open(file_path, 'r') as file:
        try:
            data = yaml.safe_load(file)
            return data
        except yaml.YAMLError as e:
            print(f"Error reading YAML file {file_path}: {e}")
            return None


def SaveDictAs_csv(data_dict:dict,outpath="Output",filename="RAG_dataset.csv",verbose=False)->pd.DataFrame:
    df_RAG_dataset=pd.DataFrame()
    for key, values in data_dict.items():
        df_RAG_dataset=pd.concat([df_RAG_dataset,pd.Series(values).to_frame().T])
    if verbose:    
        print(df_RAG_dataset)
    df_RAG_dataset.to_csv(f"{outpath}/{filename}")
    return df_RAG_dataset

def SaveDictAs_xlsx(data_dict:dict,outpath="Output",filename="RAG_dataset.xlsx",verbose=False)->pd.DataFrame:
    df_RAG_dataset=pd.DataFrame()
    for key, values in data_dict.items():
        df_RAG_dataset=pd.concat([df_RAG_dataset,pd.Series(values).to_frame().T])    
    df_RAG_dataset.to_excel(f"{outpath}/{filename}")
    if verbose:    
        print(df_RAG_dataset)
        print(f"file saved to {outpath}/{filename}")
    return df_RAG_dataset

def ModifiedXlxs_2_RAGjsonDataset(file:str)->None:
    df_data=pd.read_excel(file)
    df_data['Unnamed: 0']=range(len(df_data))
    data_dict=df_data.set_index('Unnamed: 0').T.to_dict()
    with open('Input/Questions_chi_verified[1].json', 'w', encoding='utf-8') as f:
        json.dump(data_dict, f, ensure_ascii=False, indent=4)
        
def GardRail_outstr(outstr: str):
    return outstr.replace("/","_")

def ExtractHttp(text):
    import re
    url_pattern = r'http[s]?://[^\s.]+'
    urls = re.findall(url_pattern, text)
    return urls