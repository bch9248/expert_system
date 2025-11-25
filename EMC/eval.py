import re
def ExtractHttp(text,LM_token="學習地圖"):
    if LM_token != None:
        text=text.replace(f"{LM_token}:","LM:")    
    url_pattern = r'[LK]M:\s*http[s]?://[^\s]+'
    urls = re.findall(url_pattern, text)
    return urls
def Lower_ESP(url):
    return url.replace("/ESP/","/esp/")
def extract_n_format_2_urlslstdict(input_urls,LM_token="學習地圖"):
    if LM_token != None:
        input_urls=[url.replace(f"{LM_token}:","LM:") for url in input_urls]
        
    urls_lst_dict={'KM':[],'LM':[]}
    #extract KM, LM
    Token_pattern = r'[LK]M:'
    for ss in input_urls:
        tok = re.findall(Token_pattern, ss)
        if len(tok)==1:
            token=tok[0]
        else:
            raise ValueError("Expected a single token, but got {}".format(len(tok)))

        url=ss.replace(token,'')
        url = re.sub('\.', '', url)  ## Erase this line If unknown error occurred
        
        
        if token in ['KM:']:
            urls_lst_dict['KM'].append(url)
        elif token in ['LM:']:
            urls_lst_dict['LM'].append(Lower_ESP(url))            
#             urls_lst_dict['LM'].append(url)
        else:
            raise ValueError("Expected token to be KM or LM, but got {}".format(len(token)))

    for key, values in urls_lst_dict.items():
        urls_lst_dict[key]=sorted(values)
    return urls_lst_dict

def compare_urlslstdict(retrieved_url,answer_url):
    def is_subset(listA, listB):
        setA = set(listA)
        setB = set(listB)

        return setA.issubset(setB)
    
    urls_ret = extract_n_format_2_urlslstdict(retrieved_url)
    urls_ans = extract_n_format_2_urlslstdict(answer_url)
    import urllib.parse

    true_bag=[]
    for key in urls_ans.keys():
#         print("urls_ans",urls_ans[key])
#         print("urls_ret",urls_ret[key])
#         print(is_subset(urls_ans[key], urls_ret[key]))
#         true_bag.append(is_subset(urls_ans[key], urls_ret[key]))
        url_answer=[n.strip() for n in urls_ans[key]]
        url_retrieve=[n.strip() for n in urls_ret[key]]        
#         print(f"{url_answer} == {url_retrieve}")
#         true_bag.append(url_answer == url_retrieve) 
        true_bag.append((url_answer == url_retrieve) and len(url_answer)>0 and len(url_retrieve)>0)  # updated 20250114 the "url_answer" and "url_retrieve" should not be empty

    return True if all(true_bag) else False

def get_url(corpus_id):
    retrieved_text=corpus[corpus_id.cpu().numpy().tolist()]
    retrieved_url=ExtractHttp(retrieved_text)
    return retrieved_url