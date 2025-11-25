import os,glob
import yaml
from utils import (
    read_yaml_file, ReadJson
)


def generate_eval_config(argSetting='config/SentenceEmb.yaml',
                         Embedder_search_str="/home/jovyan/model/Embedder/*/*.yaml",
                         verbose=True):
    files=glob.glob(Embedder_search_str)

    defaultSetting = read_yaml_file(argSetting)  

    oup_path="config/Evalconfig"
    os.makedirs(oup_path, exist_ok=True)
    for file in files:
        if verbose:
            print(f"loaded file: {file}")
        new_embedding_setting=defaultSetting.copy()
        new_embedding_setting['Embedding']=file

        with open(f'{oup_path}/{os.path.basename(file)}', 'w', encoding="utf-8") as yaml_file:
            yaml.dump(new_embedding_setting, yaml_file)

if __name__ == "__main__":
    Embedder_search_str="/home/jovyan/model/Embedder/*/*.yaml"
    generate_eval_config(argSetting='config/optimal_20240430.yaml', Embedder_search_str=Embedder_search_str)
