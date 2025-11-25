# EMC 

Requirements:
- Docker
- ubuntu


## Description
User interface for EMC user

## Preprocess Process 
- Download add folders, containing models, DB, data from /nfs/AIC-NAS1/llm/project/Expert_system/data_and_model/backup_20250527/

## Code

This project contains two main scripts: RF_engine.py, and  RF_engine.py

- Activate the demo page for user

```
streamlit run RAG_engine.py
```

- Activate the dev page for administrator

```
streamlit run Managing_system.py
```


## Demo video
---
[Demo video](https://inventeccorp.sharepoint.com/:v:/r/sites/msteams_6ca282/Shared%20Documents/General/Projects/LLM%20RAG/EMC/%E6%BC%94%E7%A4%BAEMC%E5%B0%88%E5%AE%B6%E7%B3%BB%E7%B5%B1%E6%93%8D%E4%BD%9C.mp4?csf=1&web=1&e=XXZmUS)


## Docker run command
docker run -it --name ee_expert --gpus all -v ./jira_agent:/app -v /nfs/AIC-NAS1:/aic-nas1 -p 8604:8501   data-service.inventec.com:1443/pytorch-transformer-gpu-emc:latest
docker run -it --name RF_engine_test --gpus "device=1"  -v ./emc:/app -p 8604:8501   data-service.inventec.com:1443/pytorch-transformer-gpu-emc:latest
