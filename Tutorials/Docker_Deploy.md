---
title: Insall

---

### step0. Download the whold repository
```
git clone https://dc-gitlab.inventec.com/digital-center/emc.git
```
then you will get a directory named emc/

#### Put your model and corpus in emc/


Copy model to emc/ directory ( for example: [EMC model](https://inventeccorp.sharepoint.com/:f:/r/sites/IEC12024DCAICProjectManagement-PSGEMC/Shared%20Documents/%5BPSG%5D%20%20%E6%8A%80%E8%A1%93%E4%B8%AD%E5%BF%83%20EMC%E5%B0%88%E5%AE%B6%E7%B3%BB%E7%B5%B1/EMC%20tutorial%20material/EMC_model?csf=1&web=1&e=NrsSWV) )

Copy corpus to emc/ directory  ( for example: [EMC_corpus.json](https://inventeccorp.sharepoint.com/sites/IEC12024DCAICProjectManagement-PSGEMC/_layouts/15/download.aspx?UniqueId=354c3f2296bb465f9ed795756e31a2a2&e=FZrQ18))



### step1. Setup docker environment

if you have internet access
```
docker pull data-service.inventec.com:1443/pytorch-transformer-gpu-emc
```
if you don't have internet access, copy the docker image from [EMC tutorial material](https://inventeccorp.sharepoint.com/:f:/r/sites/IEC12024DCAICProjectManagement-PSGEMC/Shared%20Documents/%5BPSG%5D%20%20%E6%8A%80%E8%A1%93%E4%B8%AD%E5%BF%83%20EMC%E5%B0%88%E5%AE%B6%E7%B3%BB%E7%B5%B1/EMC%20tutorial%20material?csf=1&web=1&e=r6Hao5)) to current directory and load it with

```
docker load -i pytorch-transformer-gpu-emc.tar
```

Run docker

```
docker run -it -p 8501:8501 -v ./emc:/app data-service.inventec.com:1443/pytorch-transformer-gpu-emc
```

Then you will enter docker, and you will see your terminal be like this

![image](getInsideDocker.JPG)

This means you are in docker

Inside docker, move to /app folder

```
cd /app
```

Then create vector database from EMC_corpus.json 

```
python3 vector_gen.py
```

Alright this is the last step, start the web server

```
streamlit run rag_engine.py
```

After this, you can see the success screenshot

![image](SuccessLog.JPG)

This means the webservice is up. You can test it by typing the url:

```
<the-ip-address-of-the-computer>:8501

e.g. 10.15.1.149:8501
```
