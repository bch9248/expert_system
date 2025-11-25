import os
import re
import requests
from collections import Counter
import argparse
from langchain_text_splitters import SpacyTextSplitter, RecursiveCharacterTextSplitter
import json
import pandas as pd
from utils import (
    read_yaml_file, ReadJson
)
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from rouge_score import rouge_scorer
from hyperParam.hparam import model_kwargs
from utils.processing import (
    ReadJson
)
import numpy as np
from LLM import LLMQuery
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers import SentenceTransformer

home_directory = os.path.expanduser("~")



def Argparse():
    parser = argparse.ArgumentParser(description='Your script description here.')
    parser.add_argument('--verbose', type=bool, default=True,help='')
    args = parser.parse_args(args=[])
    return args

args=Argparse()


# Read in data ###############################
input_file=f"{home_directory}/RAG/Input/EMC_train.json"
# Load data from disk
df_traindata=ReadJson(input_file)


prompt_context="WIFI 6E-Global Country support Spectrum issue:"
#if the user’s query contains chinese, please use chinese.
# Edit Prompt ################################
prompt_template="""You are a multilingual assistant. Your task is to rephrase the user input into alternative questions that have the same meaning. 

If the user input is in Chinese, provide the alternative questions in Chinese. 
If the user input is in English, provide the alternative questions in English. 
If the input contains mixed languages, provide rephrasings in the appropriate language for each part.

Here are examples:

User input: WIFI 6E 頻寬 issue  
Response:  
- 請問 WIFI 6E 頻寬會遇到什麼常見問題？  
- 使用 WIFI 6E 時，頻寬會有哪些挑戰？  
- WIFI 6E 頻寬在實際應用中可能會出現什麼問題？  

User input: WIFI 6E-Global Country support Spectrum issue  
Response:  
- Which countries support WIFI 6E spectrum globally?  
- What spectrum challenges does WIFI 6E face globally?  
- Are there any global limitations on WIFI 6E spectrum support?  

User input: WIFI7 支援頻寬 issue  
Response:  
- 請問 WIFI7 支援的頻寬有哪些問題？  
- WIFI7 在支援頻寬時會遇到什麼困難？  
- WIFI7 頻寬支援方面有哪些挑戰？

User input: Apple MacBook issue  
Response:  
- What are the common issues faced by Apple MacBook users?  
- Are there known performance problems with Apple MacBooks?  
- What troubleshooting steps can resolve Apple MacBook issues?

User input: 802.11ax, 802.11be 理論速度差異  
Response:  
- 請問 802.11ax 與 802.11be 的理論速度有什麼差異？  
- 802.11ax 與 802.11be 在速度方面有什麼不同？  
- 802.11ax 和 802.11be 的速度差異主要表現在什麼方面？

Now, please process the following input:  
User input: {prompt_context}

"""


host = "http://10.15.10.22:11434/api/generate"

pattern = r'\[\[(.*?)\]\]'

############################### data should be saved as df 
df_traindata=pd.json_normalize(data=df_traindata)

count=0
df_parapassages=pd.DataFrame()
headers=[
    "- ",
    "\* "
]
# pattern = r"^\s*(- .*|\* .*)"
pattern = r"^\s*(" + "|".join(f"{h}.*" for h in headers) + ")"
for i,row in df_traindata.iterrows():
    mth=False
    prompt_context=row['instruct']
    
    eval_prompt_in=prompt_template.format(prompt_context=prompt_context)
    data = {
    "model": "llama3.1:latest",
    "prompt": eval_prompt_in,#eval_prompt_in direct_prompt
    "stream": False
    }
    r = requests.post(host, json=data)
    res = r.json()['response']

    questions = []
    for line in res.splitlines():
        match = re.match(pattern, line)
        if match:
            extracted=match.group(1)
            for h in headers:
                extracted=extracted.replace(h.replace("\\", ""),"")
            df_parapassages.loc[count,"instruct"]=extracted
            df_parapassages.loc[count,"output"]=row['output']
            
            if count <60:
                print(f"Original passage: \n")
                print(prompt_context)
                print(f"parallel passage: \n")
                print(df_parapassages.loc[count,"instruct"])
                print("\n\n\n")
    
            if count %10==0:
                df_parapassages.to_csv("/home/jovyan/RAG/Output/EMC_test.csv")
            count+=1
            mth=True
    print(f"i: {i}")
    if mth==False:
        print(f"False response extraction: {res}")
df_parapassages.to_csv("/home/jovyan/RAG/Output/EMC_test.csv")