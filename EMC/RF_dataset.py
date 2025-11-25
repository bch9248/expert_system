import re
import pandas as pd
import random
import string

def Add_rand_KM(df_donthasKM):
    def random_string(length=8):
        return ''.join(random.choices(string.ascii_letters + string.digits, k=length))
    # Append "KM:http://<random str>" to each output
    df_donthasKM["output"] = df_donthasKM["output"] + " KM:http://-*4--k88" + df_donthasKM["output"].apply(lambda x: random_string())
    return df_donthasKM

def Split_hasKM_donthasKM(df_data):
    def ExtractHttp(text,LM_token="學習地圖"):
        if LM_token != None:
            text=text.replace(f"{LM_token}:","LM:")    
        url_pattern = r'[LK]M\s*\r*:\r*\s*http[s]?://[^\s]+'
        urls = re.findall(url_pattern, text)
        return urls
    
    df_donthasKM=pd.DataFrame()
    df_hasKM=pd.DataFrame()
    for i,row in df_data.iterrows():
        response=row['output']
        url_lst=ExtractHttp(response)
        if len(url_lst)<=0:
            df_donthasKM=pd.concat([df_donthasKM, row.to_frame().T])
        else:
            df_hasKM=pd.concat([df_hasKM, row.to_frame().T])
#     df_donthasKM.to_excel("dont_hasUrl.xlsx")
    return df_hasKM, df_donthasKM

def Split_KMAddedcolon__onlyurl_or_nourl(df_data):
    url_pattern = r'[LK]M\r*\s*http[s]?://[^\s]+'

    df_onlyurl_or_nourl=pd.DataFrame()
    df_KM_Addedcolon=pd.DataFrame()
    for i,row in df_data.iterrows():
        response=row['output']
        urls = re.findall(url_pattern, response)
        if len(urls)!=0:
            new_row=row.copy()

            pattern = r'([LK]M)\r*\s*(http[s]?)'
            replacement = r"\1:\2"
            result = re.sub(pattern, replacement, row['output'])
    #         print(result)
            new_row['output']=result
            df_KM_Addedcolon=pd.concat([df_KM_Addedcolon, new_row.to_frame().T])
        else:
            df_onlyurl_or_nourl=pd.concat([df_onlyurl_or_nourl, row.to_frame().T])
    return df_KM_Addedcolon, df_onlyurl_or_nourl

def Split_url_nourls(df_data):
    url_pattern = r'http[s]?://[^\s]+'

    df_AddedKM_urls=pd.DataFrame()
    df_nourls=pd.DataFrame()
    for i,row in df_data.iterrows():
        response=row['output']
        urls = re.findall(url_pattern, response)
        if len(urls)!=0:
    #         print(urls)
            for url in urls:
                new_response=response.replace(url,f"KM:{url}")
            new_row=row.copy()
            new_row['output']=new_response
            df_AddedKM_urls=pd.concat([df_AddedKM_urls, new_row.to_frame().T])
        else:
            df_nourls=pd.concat([df_nourls, row.to_frame().T])
    return df_AddedKM_urls, df_nourls