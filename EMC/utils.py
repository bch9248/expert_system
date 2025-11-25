import re
import pandas as pd
import jsonlines, json
import os
def EMCTrainingData_Docx2jsonl(file_path):
#     file_path="Input/EMC 考題0927.docx"
    from utils import getText
    from jsonlines import jsonlines
#     context=getText(file_path).replace("KM : ","KM:")
    context=getText(file_path)
    # pattern = r"Q:.*?\nA:.*?\nKM:.*?\n"
    # pattern = r'Q:.*?\nA:.*?\n(?:KM:http[^\n]*\n)+'
    pattern_Q=r"Q:.*?\n"
    pattern_ans=r"A:.*?\n(?:KM:http[^\n]*\n)+(?:LM:http[^\n]*\n)?"
    pattern_all = pattern_Q+pattern_ans
    matches = re.findall(pattern, context, re.DOTALL)

    EMC_dicts=[]
    exception_lsts=[]
    exception_count=1
    for match in matches:
    #     print(match)
        match_Q = re.findall(pattern_Q, match, re.DOTALL)
        match_ans = re.findall(pattern_ans, match, re.DOTALL)
        if len(match_Q)==1 and len(match_ans)==1:
            EMC_dicts.append(
            {
                'instruct':match_Q[0],
                'output':match_ans[0]
            })
        else:
            exception_lsts.append(f"""{exception_count}.\n\n{match}\n============""")
            exception_count+=1


    with open("Input/EMC_test.jsonl","w") as f:
        jsonlines.Writer(f).write(EMC_dicts)

    with open("Output/exception.txt", "w") as f:
        f.write("\r\n".join(exception_lsts))    
        

def Excel2Json(excel_path="EMC_train.xlsx", output_path="", sheet_name=""):
    data=[]
    if len(sheet_name)>0:
        if sheet_name=="all":
            sheets_dict = pd.read_excel(excel_path, sheet_name=None)
            df_data = pd.concat(sheets_dict.values(), ignore_index=True)
        else:
            df_data=pd.read_excel(excel_path, sheet_name=sheet_name)
    else:
        df_data=pd.read_excel(excel_path)
    for i,row in df_data.iterrows():
        data.append(
        {
            'instruct':row['instruct'],
            'output':row['output']        
        }
        )
    print(f"Number of data in file: {len(df_data)}")
    with open(output_path,"w") as f:
        jsonlines.Writer(f).write(data)
    print(f"Preprocessed file created in {output_path}")

def ReadJson(inp_file):
    with open(inp_file) as f:
        data = json.load(f)
    return data