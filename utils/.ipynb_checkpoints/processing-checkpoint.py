import json
import pandas as pd
import os
from .utils import ReadJson
# Pre processing
def getText(filename):
    doc = docx.Document(filename)
    fullText = []
    for para in doc.paragraphs:
        fullText.append(para.text)
    return '\n'.join(fullText)


# Post processing
def get_docxIndexing_info(docxfile_in:str)->pd.DataFrame:
    doc = docx.Document(docxfile_in)
    Indexing_tuple=pd.DataFrame()
    line_idx=0
    page_idx=int(1)
    for para in doc.paragraphs:
        Indexing_tuple.loc[line_idx,"text"]=para.text    
        Indexing_tuple.loc[line_idx,"page"]=page_idx
        for run in para.runs:
            if 'lastRenderedPageBreak' in run._element.xml:              
                page_idx+=1
        line_idx+=1    
    return Indexing_tuple

def Retreive_StartEnd_page(Prompt_context:str, docxfile_in:str)->tuple:
    start=Prompt_context.split("\n")[0]
    end=Prompt_context.split("\n")[-1]


    Indexing_tuple=get_docxIndexing_info(docxfile_in)
    for i, row in Indexing_tuple.iterrows():
        if row['text'].strip() == start.strip():
            startpage=row['page']
    #         print(f"row found in line: {i}, page: {row['page']}")
        if row['text'].strip() == end.strip():
            endpage=row['page']
    assert (startpage is not None) and (endpage is not None)
    return (startpage, endpage)



def Preprocess_chunk(docx_path: str)-> list:
    # example usage: Preprocess_chunk(docx_path)
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    
    doc=getText(docx_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=0,
        separators=["\n"]
    )
    # text_splitter = SpacyTextSplitter(chunk_size=chunksize)
    texts = text_splitter.split_text(doc)
    return texts

def Gen_TPMS_dataset(file="/home/jovyan/aic-nas2/datasets/RAG_testset/TPMS操作手冊Q&A.txt")->None:
    import re
    with open(file) as f:
        text=f.read()

    pattern = r"問：(.*?)答：(.*?)。"
    matches=re.findall(pattern, text, re.DOTALL)

    QA_dataset={}
    for i, match in enumerate(matches):
        question=match[0].strip()
        answer=match[1].strip()
        QA_dataset[i]={"question":question, "answer":answer}

    with open("Input/QA_TPMS.json",'w') as fp:
        json.dump(QA_dataset,fp)

One_started_transform=lambda  x: x+1
def retrieval(query: str, retriever) -> list:
    # Get relevant documents ordered by relevance score
    docs = retriever.get_relevant_documents(query)
    context_lst=[d.page_content for d in docs]
    page_lst=[One_started_transform(d.metadata['page']) for d in docs]
    full_contexts="\n\n\n".join(context_lst)
    return full_contexts, page_lst, docs

def Retreive_PDFpage(PDF_data, page: int)-> str:
    retreived_context=None
    for data in PDF_data:
        if One_started_transform(data.metadata['page']) == page:
            retreived_context=data.page_content
    return retreived_context

def check_exact(page_lst,answer):
    for n in page_lst:
        if n==answer:
            return True
    return False
def get_Coverage_score(page_lst: list, answer: int)->[float, float]:
    init_softscore=lambda  x:0
    #softscore=init_softscore(0)
    hardscore=1 if check_exact(set(page_lst), answer) else 0
    #softscore+=hardscore
    #for proxy_l in range(answer-1,answer+1 +1):
    #   if check_exact(set(page_lst), proxy_l):
    #        softscore+=sc
    return hardscore#, softscore

def process_QA_json_pdf(QA_json, PDF_data):
    QA_ds=ReadJson(QA_json) #QA_TPMS.json should be created in advance by utils.processing.Gen_TPMS_dataset
    corpus={i:Retreive_PDFpage(PDF_data,i) for i in range(len(PDF_data))}
    #Prepare training data
    queries, relevant_docs={}, {}
    for i,inst in QA_ds.items():
        queries[i]= inst['question']
        relevant_docs[i]= [inst['page_answer']]
    return queries, corpus, relevant_docs

def process_QA_json_docx(QA_json, docx_filein):
    QA_ds=ReadJson(QA_json)
    df_document=get_docxIndexing_info(docx_filein)
    corpus={}
    for i,df in df_document.groupby('page'):
        corpus[int(df.iloc[0]['page'])]='\n'.join(df['text'])

    #Prepare training data
    queries, relevant_docs={}, {}
    for i,inst in QA_ds.items():
        queries[i]= inst['question']
        relevant_docs[i]= [inst['page_answer']]
    return queries, corpus, relevant_docs

def query_LLM(eval_prompt_in,max_new_tokens=200,max_length=1000,inference_quick=False,model_kwargs=None):
    model_input = tokenizer(eval_prompt_in, return_tensors="pt").to("cuda")
    with torch.no_grad():
        ans_id=model.generate(**model_input,
                            **model_kwargs[0]
                            )
        answer=tokenizer.batch_decode(ans_id, skip_special_tokens=True)[0]
        answer=answer.replace(eval_prompt_in,"")
    return answer

if __name__=="__main__":
    pass
