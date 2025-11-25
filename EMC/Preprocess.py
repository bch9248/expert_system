from EMC.utils import *
import json
from EMC.QueryRewrite import LoadMapTable, query_rewrite
import argparse



def Argparse():
    parser = argparse.ArgumentParser(description='Your script description here.')
    parser.add_argument('--train_file', type=str, default=f"Input/RF+EMC.xlsx",help='Output')
    parser.add_argument('--test_file', type=str, default=f"Input/EMC_考題1009-1.xlsx",help='Output')
    parser.add_argument('--task', type=str, default=f"",help='EMC, RF, EMC+RF')
    parser.add_argument('--negative_augmentation', type=bool, default=False)
    args = parser.parse_args()
    return args
args=Argparse()
NEGATIVE_AUGMENTATION=False

def create_eval(parsed_data, sep=":\n\n\n:",MappingTable=None):
    queries, corpus_inv, relevant_docs={}, {}, {}
    count=0
    for i in range(len(parsed_data)):
        query_normalized=query_rewrite(parsed_data[i]['instruct'], MappingTable) if MappingTable != None else parsed_data[i]['instruct']
        query=parsed_data[i]['instruct']
        queries[i]=query
        corpus_text= query_normalized+sep+parsed_data[i]['output']
        if corpus_text not in corpus_inv.keys():
            corpus_inv[corpus_text]=count
            count+=1
        rel_id=corpus_inv[corpus_text]
        relevant_docs[i]=[rel_id]
    corpus = {v:k for k,v in corpus_inv.items()}
    return queries, corpus, relevant_docs

# Convert excel to json
task=args.task
EMC_train_file=args.train_file
EMC_test_file=args.test_file
EMC_train_oup_file=f"Input/{task}_train.json"
EMC_test_oup_file=f"Input/{task}_test.json"
Excel2Json(EMC_train_file, EMC_train_oup_file, sheet_name=task)
Excel2Json(EMC_test_file, EMC_test_oup_file)


mapping_tab_path=f"Input/MappingTable_{task}.csv"

def create_RAGdb(EMC_train_oup_file):
    '''

    Create RAGdb

    '''

    #1. load mapping table
    MappingTable=LoadMapTable(mapping_tab_path=mapping_tab_path)

    #2. load train file
    with open(EMC_train_oup_file, 'r') as file:
        content = file.read()
    parsed_data = json.loads(content)

    #3. create corpus
    _, corpus, _=create_eval(parsed_data,MappingTable=MappingTable)

    os.makedirs("RAGdb", exist_ok=True)
    #4. output corpus
    corpus_path="RAGdb"
    if os.path.exists(corpus_path):
        with open(f"{corpus_path}/{task}_corpus.json", 'w') as f:
            json.dump(corpus, f)
    print(f"Corpus file created in {corpus_path}/{task}_corpus.json")
create_RAGdb(EMC_train_oup_file)

if NEGATIVE_AUGMENTATION:
    #Preparing for 
    with open(EMC_train_oup_file, 'r') as file:
        content = file.read()
    parsed_data = json.loads(content)

    EMC_train_neg_file=f"Input/RF_QA_20241213_neg.xlsx"
    if len(EMC_train_neg_file)>0 and os.path.exists(EMC_train_neg_file):
        df_negdata=pd.read_csv(EMC_train_neg_file)
        Aug_train_data=[]
        for d in parsed_data:
            ind=df_negdata['query']==d['instruct']
            Aug_train_data.append(
                {
                    'instruct':d['instruct'],
                    'output':d['output'],
                    'neg_1':df_negdata[ind]['retrieved_text_raw'].values[0] if len(df_negdata[ind])>0 else ''
                }
            )
        with open(EMC_train_oup_file,"w") as f:
            jsonlines.Writer(f).write(Aug_train_data)
        print(f"Negative Augmented Training file at {EMC_train_oup_file}")