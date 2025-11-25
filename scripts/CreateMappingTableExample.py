import argparse
import os
import json
import pandas as pd
import torch
import argparse
from rouge_score import rouge_scorer
from pprint import pprint
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
import numpy as np
import torch

from sentence_transformers import SentenceTransformer
import re

from collections import Counter
from tqdm import tqdm
import requests


def ask_core(eval_prompt_in):
    host = "http://10.15.10.22:11434/api/generate"
    data = {
    "model": "llama3.1:latest",
    "prompt": eval_prompt_in,#eval_prompt_in direct_prompt
    "stream": False
    }
    r = requests.post(host, json=data)
    output = r.json()['response']
    return output

def cast2lst(s):    
    s = s.replace("'", '')
    list_of_strings=s.replace("[","").replace("]","").split(',')
    return list_of_strings

def find_propernoun(query):
    import requests
    prompt_template="""根據給定的指示，回覆使用者正在問的答案。只返回針對上述資訊所問出的答案。
    把input句子中出現的專有名詞都找出來，然後輸出成list的格式
    
    input:{query}
    output:
    """
    eval_prompt_in=prompt_template.format(query=query)
    output=ask_core(eval_prompt_in)
    return cast2lst(output)


home_directory = os.path.expanduser("~")
def Argparse():
    parser = argparse.ArgumentParser(description='Your script description here.')
    parser.add_argument('--OutFile_path', type=str, default="./Output",help='Output')
    parser.add_argument('--input_file', type=str, default="/home/jovyan/RAG/Input/EMC_train.json")
    parser.add_argument('--verbose', type=bool, default=True,help='')
    args = parser.parse_args(args=[])
    return args

args=Argparse()

model_path = args.model_path
OutFile_path=args.OutFile_path
input_file=args.input_file
verbose=args.verbose

os.makedirs(OutFile_path,exist_ok=True)


with open(input_file, 'r') as file:
    content = file.read()
parsed_data = json.loads(content)    
queries, corp, _, _=create_eval(parsed_data)


top_k = 3
sep=":\n\n\n:"


proper_noun_lst=[]
for i,inst in enumerate(tqdm(parsed_data)):  
    query=inst['instruct']
#     print(f"Input: {query}")
    output=find_propernoun(query)
#     print(output)
    proper_noun_lst.extend(output)
#     print("================")
proper_noun_freq_dict = Counter(proper_noun_lst)

"""
Cluster the proper nouns
"""
def check_chinese(sent):
    import hanzidentifier
    return hanzidentifier.identify(sent) is hanzidentifier.TRADITIONAL

def check_english(sent):
    import hanzidentifier
    return hanzidentifier.identify(sent) is hanzidentifier.UNKNOWN

from collections import Counter
from sklearn.cluster import AgglomerativeClustering
from sentence_transformers import SentenceTransformer
class clustering:
    def cluster_input_sentences(proper_noun_lst):
        embedder = SentenceTransformer("/home/jovyan/aic-nas1/llm/model/sentence_transformers/bge-base-zh-v1.5")

        # Corpus with example sentences
        corpus = list(set(proper_noun_lst))
        corpus_embeddings = embedder.encode(corpus)

        # Perform agglomerative clustering
        clustering_model = AgglomerativeClustering(
            n_clusters=None, distance_threshold=1.5
        )  # , affinity='cosine', linkage='average', distance_threshold=0.4)
        clustering_model.fit(corpus_embeddings)
        cluster_assignment = clustering_model.labels_

        clustered_sentences = {}
        for sentence_id, cluster_id in enumerate(cluster_assignment):
            if cluster_id not in clustered_sentences:
                clustered_sentences[cluster_id] = []
            clustered_sentences[cluster_id].append(corpus[sentence_id])
        return clustered_sentences

    def demo_clusters(clustered_sentences):
        for i, cluster in clustered_sentences.items():
            print(f"cluster No.{i}")
            print(cluster)

clustered_sentences=clustering.cluster_input_sentences(proper_noun_lst)

COLLECTING_MODE="collect by cluster"

if COLLECTING_MODE=="collect by cluster":
    chinese_lst, english_lst=[], []
    for i, cluster in clustered_sentences.items():
        frequency = Counter(cluster)
        most_common_freq= frequency.most_common()
        most_common=most_common_freq[0] if len(most_common_freq)>1 else most_common_freq
        sent=most_common[0]
        if check_chinese(sent):
            chinese_lst.append(sent)
        if check_english(sent):
            english_lst.append(sent)
elif :
    chinese_lst, english_lst=[], []
    for name, value in proper_noun_freq_dict.items():   
        if check_chinese(name):
            chinese_lst.append(sent)
        if check_english(sent):
            english_lst.append(sent)

english_lst=list(set(english_lst))
chinese_lst=list(set(chinese_lst))

def translate(word, lang='zh'):
    if lang == 'zh':
        prompt_template="""根據給定的指示，回覆使用者正在問的答案。只返回針對上述資訊所問出的答案。
        請把以下翻譯成中文

        {query}
        """
    elif lang=='eng':        
        prompt_template="""Given the following conversation, relevant context, and a follow up question, reply with an answer to the current question the user is asking. Return only your response to the question given the above information following the users instructions as needed.
        translate below word to english

        {query}
        """    
    eval_prompt_in=prompt_template.format(query=word)
    query=ask_core(eval_prompt_in)
    return query

ch2eng_lst, eng2ch_lst=[], []
for eng_sent in tqdm(english_lst):
    eng2ch_lst.append(translate(eng_sent, lang='zh'))

for ch_sent in tqdm(chinese_lst):
    ch2eng_lst.append(translate(ch_sent, lang='eng'))

    
'''
Output the result
'''
def clean_word(word):
    return re.sub(r'\W+', '', word).strip()
def output_mappingLst(english_lst, chinese_lst, eng2ch_lst, ch2eng_lst):
    english_lst=[clean_word(word) for word in english_lst]
    chinese_lst=[clean_word(word) for word in chinese_lst]
#     eng2ch_lst=[clean_word(word) for word in eng2ch_lst]
#     ch2eng_lst=[clean_word(word) for word in ch2eng_lst]

    df_English_Terms=pd.DataFrame([english_lst,eng2ch_lst], index=['original','translated']).T
    df_Chinese_Terms=pd.DataFrame([chinese_lst,ch2eng_lst], index=['original','translated']).T
    # df_English_Terms.to_csv("Output/English_Terms.csv", encoding='cp950')
    # df_Chinese_Terms.to_csv("Output/Chinese_Terms.csv", encoding='cp950')
    df_English_Terms.to_excel("Output/English_Terms.xlsx")
    df_Chinese_Terms.to_excel("Output/Chinese_Terms.xlsx")
output_mappingLst(english_lst, chinese_lst, eng2ch_lst, ch2eng_lst)        