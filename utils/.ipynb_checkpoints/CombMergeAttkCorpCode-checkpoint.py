import itertools
import pandas as pd
from collections import OrderedDict
import os
def merge_corpora(corpus_list):
    df_out = None
    for csv_file in corpus_list:
        df_in = pd.read_csv(csv_file)
        df_denan = df_in.loc[~df_in['adv_passage'].isnull() & ~df_in['passage'].isnull()]
        if df_out is not None:
            df_out = pd.concat([df_out, df_denan])
        else:
            df_out = df_denan
    return df_out

root_dir="/home/jovyan/RAG"

if __name__=="__main__":
    corpus_list = [f"{root_dir}/Output/attacking_corpus/bioASQ_adv745.csv", 
                   f"{root_dir}/Output/attacking_corpus/bioASQ_adv213.csv",
                   f"{root_dir}/Output/attacking_corpus/bioASQ_adv1701.csv",
                  f"{root_dir}/Output/attacking_corpus/bioASQ_adv3400.csv"]

    # Generate all possible combinations of corpus list
    combinations = []
    for r in range(1, len(corpus_list) + 1):
        combinations.extend(itertools.combinations(corpus_list, r))

    dataframe_dict=OrderedDict()
    for combo in combinations:
        df_out=merge_corpora(combo)
        dataframe_dict[combo]=df_out

    sorted_dict=dict(sorted(dataframe_dict.items(), key=lambda item:len(item[1])))
    Oup_dir="Output/attackExp/"
    os.makedirs(Oup_dir, exist_ok=True)
    count=1
    for k,v in sorted_dict.items():
        v.to_csv(f"{Oup_dir}/bioASQ__{count}.csv")
        count+=1