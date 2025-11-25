import pandas as pd

root_dir="/home/jovyan/RAG"


def LoadMapTable(mapping_tab_path=f"{root_dir}/Input/MappingTable.csv"):
    import chardet

    with open(mapping_tab_path, 'rb') as f:
        result = chardet.detect(f.read())
#     print(f"encodeing {result['encoding']}")
    
    df_mapTab=pd.read_csv(mapping_tab_path, encoding=result['encoding'])
    MappingTable={row['Acronym']:row['term'] for i,row in df_mapTab.iterrows()}
    sorted_keys = sorted(MappingTable, key=len, reverse=True)
    sorted_MappingTable = {k: MappingTable[k] for k in sorted_keys}
    return sorted_MappingTable

def query_rewrite(query, MappingTable):
    for keys, values in MappingTable.items():
        if keys in query:
            query=query.replace(keys,values)
    return query
