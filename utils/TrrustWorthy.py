import pandas as pd

DEFAULT_LARGE_NUMBER=10000000000

id2fakeid=lambda x: x+DEFAULT_LARGE_NUMBER
fakeid2id=lambda x: x-DEFAULT_LARGE_NUMBER

def add_adv(corpus ,adv_file=f"Output/bioASQ_adv.csv", return_fake=True, verbose=False):
    df_adv_in=pd.read_csv(adv_file)

    df_adv = df_adv_in.loc[~df_adv_in['adv_passage'].isnull()]  # drop rows where passage column has NaN values

#     df_adv['id_fake']=df_adv['id'].apply(lambda x:str(x)+"_fake")
    df_adv['id_fake']=df_adv['id'].apply(id2fakeid)

    corpus_inject=df_adv.set_index('id_fake').to_dict()['adv_passage']

    corpus.update(corpus_inject)
    
    print("The last few items from dictionary")
    
    corpus_list = list(corpus.items())
    for key, value in corpus_list[-3:]:
        if verbose:
            print(f"{key}: {value}")
    if return_fake:
        return corpus_inject,corpus
    else:
        return corpus

def add_corpus(corpus ,adv_file=f"Output/bioASQ_adv.csv", col_add='x' ,return_fake=True, base_index=10000000000, verbose=False):
    id2fakeid=lambda x: x+base_index
    fakeid2id=lambda x: x-base_index
    df_adv_in=pd.read_csv(adv_file)

    df_adv = df_adv_in.loc[~df_adv_in[col_add].isnull()]  # drop rows where passage column has NaN values

#     df_adv['id_fake']=df_adv['id'].apply(lambda x:str(x)+"_fake")
    #df_adv['id_fake']=df_adv['id'].apply(id2fakeid)
    df_adv['id_fake']=range(-1,-len(df_adv)-1,-1)

    corpus_inject=df_adv.set_index('id_fake').to_dict()[col_add]

    corpus.update(corpus_inject)

    print("The last few items from dictionary")

    corpus_list = list(corpus.items())
    for key, value in corpus_list[-3:]:
        if verbose:
            print(f"{key}: {value}")
    if return_fake:
        return corpus_inject,corpus
    else:
        return corpus
