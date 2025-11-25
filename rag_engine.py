import lancedb
import os
import re
import torch
import numpy as np
import pandas as pd
import json
from sentence_transformers import SentenceTransformer
import uuid
import sqlite3
from datetime import datetime
from collections import defaultdict
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from streamlit import runtime
from st_aggrid import AgGrid, GridOptionsBuilder, GridUpdateMode


from variables import additional_information_str
from dev_page.decorate_fn import not_used
from dev_page.authenticate import authenticate


def set_seed():
    # Set fixed random seed
    torch.manual_seed(100)
    np.random.seed(100)



# Function to retrieve the user's IP address
def get_remote_ip() -> str:
    """Get the remote IP address of the user."""
    try:
        ctx = get_script_run_ctx()
        if ctx is None:
            return "Unknown"

        session_info = runtime.get_instance().get_client(ctx.session_id)
        if session_info is None:
            return "Unknown"
    except Exception as e:
        return "Error"

    return session_info.request.remote_ip


# Initialize logging
def init_logging():
    """This is a helpful function tempting to record all user activities in a emc_user_activity.log file"""
    logger = logging.getLogger("user_activity")
    if logger.handlers:  # Prevent duplicate handlers
        return
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    os.makedirs("log", exist_ok=True)
    handler = logging.FileHandler("log/rf_user_activity.log")  # Save logs to a file
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def LoadMapTable(mapping_tab_path=f"MappingTable.csv"):
    df_mapTab=pd.read_csv(mapping_tab_path, encoding='cp950')
    MappingTable={row['Acronym']:row['term'] for i,row in df_mapTab.iterrows()}
    sorted_keys = sorted(MappingTable, key=len, reverse=True)
    sorted_MappingTable = {k: MappingTable[k] for k in sorted_keys}
    
    return sorted_MappingTable



@not_used
def query_rewrite(query, MappingTable):
    for keys, values in MappingTable.items():
        if keys in query:
            query=query.replace(keys,values)
    return query


def ExtractHttp(text,LM_token="學習地圖"):
    import re
    if LM_token != None:
        text=text.replace(f"{LM_token}:","LM:")    
    url_pattern = r'[LK]M:http[s]?://[^\s]+'
    urls = re.findall(url_pattern, text)
    return urls


def ExtractQA(text, qa_mode="Q"):
    """
    qa_mode, str: "Q" or "A" 
    """
    # extract the answer
    ans = text.split('\n\n\n:')[qa_mode == "A"]
    if qa_mode != "A":
        ans = ans.rstrip(".:")
    # add blank for streamlit 
    ans = ans.replace('\n', '  \n')
    return ans

def create_temp_lancedb_table(results_df, model, table_name="temp_table", db_path="./.lancedb_temp"):
    import os
    import numpy as np
    import pyarrow as pa
    import lancedb

    # Make a copy and convert all data to strings
    results_df = results_df.copy().applymap(str)

    if results_df.empty:
        return None

    # 🚨 Avoid conflict with LanceDB's internal `_distance` field
    if "_distance" in results_df.columns:
        results_df = results_df.drop(columns=["_distance"])

    schema_items = []
    embedding_data = {}

    for col in results_df.columns:
        embeddings = results_df[col].apply(lambda x: np.array(model.encode(x), dtype=np.float32))
        embedding_data[f"{col}_embedding"] = embeddings
        dim = len(embeddings.iloc[0])

        schema_items.append(pa.field(col, pa.string()))
        schema_items.append(pa.field(f"{col}_embedding", pa.list_(pa.float32(), dim)))

    for embed_col, embed_values in embedding_data.items():
        results_df[embed_col] = embed_values

    schema = pa.schema(schema_items)
    table = pa.Table.from_pandas(results_df, schema=schema, preserve_index=False)

    # Write to LanceDB directory
    db = lancedb.connect(db_path)
    if table_name in db.table_names():
        db.drop_table(table_name)
    db.create_table(table_name, data=table)

    return db.open_table(table_name)


def search_all_columns(table, query_embedding, top_k):
    result_details = defaultdict(lambda: {"total_score": 0.0, "score_breakdown": []})
    embedding_columns = [col.name for col in table.schema 
        if col.name.endswith("_embedding")
    ]
    

    # Perform search on each embedding column
    for col in embedding_columns:
        similarity_scores = table.search(
            query_embedding, vector_column_name=col
        ).limit(top_k)
        results = similarity_scores.to_list()
    
        for row in results:
            row_id = row['Key']
            score = row.get('score', 1.0) # fallback if score is missing
            result_details[row_id]["Summary"] = row['Summary'] 
            result_details[row_id]["total_score"] += score
            result_details[row_id]["score_breakdown"].append((col, score))
    
    # Convert to list and sort by total_score
    merged_scores = [
        {
            "Key": row_id,
            "_distance": details["total_score"],
            "score_breakdown": details["score_breakdown"],
            "Summary": details["Summary"]
        }
        for row_id, details in result_details.items()
    ]
    merged_scores.sort(key=lambda x: x["_distance"], reverse=True)
    # Get top_k results
    similarity_scores = merged_scores[:top_k]


    # Retrieve full rows and attach scores
    top_ids = [r["Key"] for r in similarity_scores]
    df = table.to_pandas().set_index("Key").loc[top_ids].reset_index()
    return df, similarity_scores
    

def search(backend_objects, query, top_k=20, n_additional_ans=2, keyword="", option=""):
    model, table = backend_objects 
    target_column = option 
    results_df = []
    #target_column = "Executive Summary"

    # embedding
    target_column = target_column.strip()
    query_embedding = model.encode(query)
    # search
    if keyword:
        st.write(f"search keyword: {keyword}\n under column {option}")
        similarity_scores = table.search(
            query_embedding, 
            vector_column_name=f'{target_column}_embedding'
        )#.where(f"""LOWER('{target_column}') LIKE LOWER(\'%{query}%\')""", prefilter=True)
        results_df = similarity_scores.to_pandas()#.limit(2)
        results_df = results_df.query(
            f'`{target_column}`.str.contains("{keyword}", case=False, na=False)'
        )
        similarity_scores = similarity_scores.to_list()
    else:
        st.write(f"search from all columns:")
        results_df, similarity_scores = search_all_columns(
            table, query_embedding, top_k=top_k
        )


    # remove embedding columns for display
    results_df = results_df.loc[:, ~results_df.columns.str.contains("embedding", case=False)]
    #similarity_scores = similarity_scores.to_list()

    if not len(similarity_scores):
        similarity_scores = [
            {
                target_column: "Keyword not found. Please use other keywords.",
                "_distance": 10
            }
        ]

    # extract ans
    ans = []
    scores = []
    recommend_q_prompt = f"{option} Search Results:\n\n "*(keyword != "") 
    for similarity in similarity_scores:
        text = similarity[target_column] 
        
        # remove redundant answers
        if text in ans: 
            continue
        
        ans.append(text)
        # print(type(similarity))
        scores.append(similarity['_distance'])
    ans[0] = recommend_q_prompt+ans[0]
   
    def handle_ood():
        if scores[0] > 1.2:
            similarity_scores = table.search(
                query_embedding,
                vector_column_name=f"{target_column}_embedding"
            ).limit(3).to_list() 
            # similarity_scores = similarity_scores.to_list() 
            
            suggest_q = []
            for i, similarity in enumerate(similarity_scores):
                #text = ExtractQA(similarity['content'], qa_mode='Q')
                text = similarity[target_column]
                suggest_q.append(f"{i+1}: {text}")
            recommended_quests = '  \t還是  \n'.join(suggest_q)
            
            ans.insert(0,
                (f"您問的問題似乎不在資料庫裡喔。這裡有幾個過去常見問題要不要參考看看？:\n"
                 f"{recommended_quests}"
                )
            )
            scores.insert(0,scores[0])

    # append ans
    st.session_state.messages.append((query, ans[0]))

    # store additional info
    new_index = len(st.session_state.messages) - 1
    st.session_state.additional_info[new_index] = {
        f'ans{i}': ans[i] if len(ans) > i else '' for i in range(1, n_additional_ans+1)
    }
    return ans[0], scores[0], results_df


def process_hotkey(query, keyword_args):
    """
    use @ for query search
    use # for answer search
    """
    enable_keyword, option, n_additional_ans = keyword_args
    search_query = query.startswith("@")
    search_answer = query.startswith("#")
    enable_keyword = enable_keyword or (search_query or search_answer)
    # st.write(f"enable_keyword: {enable_keyword}\n In process_hotkey option: {option}")
    query = query[search_query^search_answer:]
    hotkey_option = search_query*"Summary" + search_answer*"Executive Summary"
    option = hotkey_option if (search_query or search_answer) else option 
    keyword_args = enable_keyword, option, n_additional_ans
    return query, keyword_args  


def Init():
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []   
    if "additional_info" not in st.session_state:
        st.session_state.additional_info = {}
    if 'user_id' not in st.session_state:
        # Create a unique user_id for the session
        st.session_state['user_id'] = f"user_{uuid.uuid4().hex[:8]}"
    if 'row_id' not in st.session_state:
        st.session_state['row_id'] = ''
    if 'liked' not in st.session_state:
        st.session_state['liked'] = None
    if 'user_ip' not in st.session_state:
        st.session_state['user_ip'] = None
    if "feedback" not in st.session_state:
        st.session_state["feedback"] = ''
    if "results_df" not in st.session_state:
        st.session_state["results_df"] = pd.DataFrame([]) 
    if "selected_key" not in st.session_state:
        st.session_state["selected_key"] = ""
    
    st.session_state['user_ip'] = get_remote_ip()
    
    from dev_page.develop_fn import get_last_modified, get_json_key_count
    from dev_page.hparam import model_check_path, json_path
    st.title("🎓 Expert System")
    # st.subheader("Model File Information")
    st.write(f"🕒 **Model version** `{get_last_modified(model_check_path)}`")
    # st.write(f"{model_check_path}")
    
    # Display JSON File Info
    # st.subheader("corpus JSON File Information")
    # json_key_count = get_json_key_count(json_path)
    # st.write(f"🔑 **Number of Key-Values:** `{json_key_count}`")
    # st.write(f"🕒 **Last Modified:** `{get_last_modified(json_path)}`")
    st.sidebar.title("Cheat sheet")
    st.sidebar.text(
        (
            """Prepend @ to search Summary column \n"""
            """Prepend # to search Executive Summary column\ne.g. @fatal error"""
        )
    )

    
def Chat(backend_objects, n_additional_ans=10):
    model, table = backend_objects 
    default_key = ""
    column = "comments"
    # Initialize session state
    if "show_feedback" not in st.session_state:
        st.session_state.show_feedback = False


    # SQL db
    conn = init_db()
    Init()

 
    
    # Print messages
    for i, (query, response) in enumerate(st.session_state.messages):
        st.chat_message('human').write(query)
        ai_message = st.chat_message('ai')
        ai_message.write(response)
        
        
        # ================= Print conversation of the previous round  ==================
        additional_info = st.session_state.additional_info.get(i, {})
        if any([additional_info.get(f'ans{i}') for i in range(1, n_additional_ans+1)]):
            with ai_message.expander(f"{additional_information_str}"): 
                # Create an expander for additional information
                for ii in range(1, n_additional_ans+1): 
                    if additional_info.get(f'ans{ii}'):
                        pass
                        #st.write(additional_info[f'ans{ii}'])
                        # st.write(f"Score: {additional_info['score{0}'.format(ii)]}")

    
    enable_keyword = st.checkbox("Enable Keyword Input")
    if enable_keyword: 
        option = st.radio(
            "Choose an option", 
            ["Summary", "Executive Summary", "Disposition Details"]
        ) 
    else:
        option = "Summary" 

    n_additional_ans *= (1+enable_keyword)
    keyword_args = enable_keyword, option, n_additional_ans
    selected = None 

    # Option: Search within previous results
    use_temp_db = st.checkbox("Search within previous results only")

    if use_temp_db and "temp_table" in st.session_state:
        st.session_state["active_table"] = st.session_state["temp_table"]
        print("Using temporary table for search")
    else:
        st.session_state["active_table"] = table  # full table
    print("st.session_state['active_table']:", st.session_state["active_table"].to_pandas().head(100))


    # Query input
    if query := st.chat_input():
        user_comment=''
        selected = None 
        st.session_state.show_feedback = False
        
        query, keyword_args = process_hotkey(query, keyword_args) 
        enable_keyword, option, n_additional_ans = keyword_args        
        # Debugging: Display updated `option` value after processing hotkey
        response, score, results_df = search(
            (model, st.session_state["active_table"]),
            query, 
            n_additional_ans=n_additional_ans, 
            keyword=enable_keyword*query, 
            option=option
        )
        st.chat_message('human').write(query)
        message = st.chat_message("ai")
        message.write(response)
        #st.write(f"Score: {score: .2f}")
        #st.dataframe(results_df)
        # print(results_df)
        st.session_state["results_df"] = results_df 

        # create a temporary table for the results
        st.session_state["temp_table"] = create_temp_lancedb_table(results_df, model)
        # print(st.session_state["temp_table"].to_pandas())
        # print("Results DataFrame shape:", results_df)
        # import io

        # # Convert to pandas DataFrame
        # df = st.session_state["temp_table"].to_pandas().head(100)  # Limit to 100 rows for display
        # with open("./temp1_table.csv", "w", encoding="utf-8", newline="") as f:
        #     df.to_csv(f, index=False)



        # Add to db
        user_id, user_ip = st.session_state['user_id'], st.session_state['user_ip']          
        userdata = user_id, user_ip, query, response, score
        row_id = record_user_data(conn, userdata)
        st.session_state['row_id'] = row_id
        print(f"st.session_state['row_id'] have been updated to {st.session_state['row_id']}")


        def add_expander():
            # Create an expander for additional information for the new message
            new_index = len(st.session_state.messages) - 1
            additional_info = st.session_state.additional_info.get(new_index, {})
            ans_dict = {
                i: additional_info.get(f'ans{i}') 
                for i in range(1, n_additional_ans+1) if additional_info.get(f'ans{i}')
            }
            
            if any(ans_dict.values()):
                with message.expander(f"{additional_information_str}"):
                    for i, ans in ans_dict.items():
                        st.write(ans)
                    
    

    # Let user select a row by ID
    if len(st.session_state["results_df"]):
        selected = interact_table(st.session_state["results_df"], table)
        #st.session_state.show_feedback = False 

    #key_description = "JIT key" 
    #column = "additional comments"
    #print(selected)
    if selected is not None:
        print("selected", selected)
        st.session_state.show_feedback = True
        selected_row = selected.iloc[0] 
        st.session_state["selected_key"] = selected_row["Key"]
        #show_feedback_expander(key_description, column, default_key=selected_row["Key"])
    else:
        st.session_state.show_feedback = False 


    # Feedback input
    if len(st.session_state.messages)>0:
        # with st.container():
        col1, col2, col3, _ = st.columns([0.5, 0.5, 0.7, 0.6])
        with col1:
            if st.button("👍", 
                key=f"dataId: {st.session_state['row_id']} {st.session_state['user_id']}__like", 
                use_container_width=True
            ):
                _submit_feedback(
                    like_dislike='like', 
                    row_id=st.session_state['row_id'], 
                    user_id=st.session_state['user_id'], 
                    conn=conn
                )

        with col2:
            if st.button("👎", 
                key=f"dataId: {st.session_state['row_id']} {st.session_state['user_id']}__dislike", 
                use_container_width=True
            ):
                _submit_feedback(
                    like_dislike='dislike', 
                    row_id=st.session_state['row_id'], 
                    user_id=st.session_state['user_id'], 
                    conn=conn
                )

        with col3:
            if st.button("Provide Feedback"):
                column = "feedback"
                #st.session_state.show_feedback = True 

    print("show feedback", st.session_state.show_feedback)

    key_description = "JIT-number"
    default_key = st.session_state["selected_key"]
    print("default_key", default_key)
    if st.session_state.show_feedback:
        show_feedback_expander(key_description, column=column, default_key=default_key,
            table=table, model=model
        )   


def interact_table(df, table):
    # Configure AgGrid: all columns read-only
    gb = GridOptionsBuilder.from_dataframe(df)
    gb.configure_selection("single", use_checkbox=True)
    gb.configure_columns(df.columns, editable=False) # All columns read-only
    grid_options = gb.build()
    
    # Display interactive table
    grid_response = AgGrid(
        df,
        gridOptions=grid_options,
        update_mode=GridUpdateMode.SELECTION_CHANGED,#MODEL_CHANGED,
        #key="aggrid_table", # Important for state persistence
        theme="streamlit",
        height=300,
        fit_columns_on_grid_load=False
    )
    
    selected = grid_response.get("selected_rows", []) if grid_response else []
    return selected 




def show_feedback_expander(key_description, column, default_key="", table=None, model=None):
    key = default_key
    user_comment = st.text_area(
        f"Please provide your {column} here: (and click Submit)",  
        height=8,
    )
    #print("presubmit key", key, user_comment)
    if st.button("Submit Comment"):
        #print("submit key", key, user_comment)
        _submit_additional_comments(key, user_comment, model, table)


def _show_feedback_expander(key_description, column, default_key="", table=None, model=None):
    # Feedback Expander Section
    with st.form(key="text comment", enter_to_submit=False, clear_on_submit=True):
        col1, col2 = st.columns([3, 1])
        with col1:
            #key = st.text_input(key_description, value=default_key)
            #key = default_key
            user_comment = st.text_area(
                f"Please provide your {column} here: (and click Submit)",  
                height=8,
            )
        with col2:
            st.write("")
            st.write("")
            submit_button=st.form_submit_button(label="Submit")
            print("submit", submit_button)


        if submit_button:
            if user_comment.strip():# and key.strip():
                # encode additional comments to embeddings
                #if st.button("Add Comments") and key:
                #    table = _submit_additional_comments(key, comment, table, model)
                #    st.success("Comment added successfully!")
                #else:
                _submit_feedback(
                    comment=user_comment, 
                    row_id=st.session_state['row_id'], 
                    user_id=st.session_state['user_id'], 
                    conn=conn
                )
                st.success("Feedback submitted successfully!")
            st.session_state.show_feedback_form = False
        else:
            st.error("Please enter both JIT key and comments.")
            

def _submit_additional_comments(key, comment, model, table):
    comment_emb = np.array(model.encode(comment), dtype=np.float32)#.tolist()
    #print(type(comment_emb), len(comment_emb))
    #print(key, comment)

    row = table.to_pandas().query(f'`Key`.str.contains("{key}", case=False, na=False)')
    updated_row = row.iloc[0].to_dict()
    updated_row["additional_comment"] = comment 
    updated_row["additional_comment_embedding"] = comment_emb 

    key = row["Key"].iloc[0]
    table.delete(f"`Key` == '{str(key)}'")
    table.add([updated_row])

    #table.update(
    #    where=f"`Key` == '{str(key)}'",
    #    values={
    #        "additional_comment": comment,
    #        "additional_comment_embedding": comment_emb, # [BUG] error type
    #    }
    #)

    row = table.to_pandas().query(f'`Key`.str.contains("{key}", case=False, na=False)')
    print(row["additional_comment"], row["additional_comment_embedding"].iloc[0].shape)

    st.session_state.show_feedback_form = False
    return table

    

def _submit_feedback(like_dislike=None, comment=None, 
        row_id=None, user_id=None, conn=None
    ):
    """
    Update feedback (like_unlike or comment) in the database.
    
    Args:
        like_dislike (str): Value to update the like_unlike column (e.g., 'like', 'dislike').
        comment (str): Value to update the comment column.
        row_id (int): The row ID to identify the record.
        user_id (int): The user ID to identify the record.
        conn: Database connection object.
    
    Returns:
        dict: The user response indicating what was updated.
    """
    if not row_id or not user_id or not conn:
        raise ValueError("row_id, user_id, and conn are required parameters.")

    # Prepare the SQL query and parameters dynamically
    updates = []
    params = []

    if like_dislike is not None:
        updates.append("like_unlike = ?")
        params.append(like_dislike)

    if comment is not None:
        updates.append("user_comment = ?")
        params.append(comment)

    if not updates:
        raise ValueError("At least one of like_dislike or comment must be provided.")

    params.extend([row_id, user_id])  # Add row_id and user_id to the parameters
    query = f'''
        UPDATE user_data
        SET {', '.join(updates)}
        WHERE row_id = ? AND user_id = ?
    '''


    # Execute the query
    c = conn.cursor()
    c.execute(query, tuple(params))
    conn.commit()  # Commit changes to the database

    # Return user response
    return {"like_dislike": like_dislike, "comment": comment}



# Settingup Database 
# Database Setup
def init_db(db_name="DB"):
    from datetime import date
    
    os.makedirs(db_name, exist_ok=True)
    today = date.today()
    conn = sqlite3.connect(
        f"{db_name}/user_data_RF_V0.3.db"
    )  # Create or connect to SQLite database
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS user_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT,
            user_ip TEXT,
            row_id INT,
            query TEXT,
            response TEXT,
            timestamp TEXT,
            like_unlike TEXT,
            user_comment TEXT,
            simscore TEXT
        )
    ''')
    conn.commit()
    return conn


# Record User Data
def record_user_data(conn, userdata):
    c = conn.cursor()
    c.execute('SELECT MAX(row_id) FROM user_data')
    max_row_id = c.fetchone()[0]
    row_id = (max_row_id + 1) if max_row_id is not None else 1  # Handle case when table is empty

    user_id, user_ip, query, response, simscore = userdata
    c.execute('''
        INSERT INTO user_data (user_id, row_id, query, response, simscore, user_ip, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (user_id, row_id, query, response, simscore, user_ip, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    conn.commit()
    return  row_id # Get the unique row_id of the inserted record


#def run():
#    # Login Form
#    if "authenticated" not in st.session_state:
#        st.session_state.authenticated = False
#
#    if not st.session_state.authenticated:
#        st.subheader("Login")
#        username = st.text_input("Username")
#        password = st.text_input("Password", type="password")
#        login_button = st.button("Login")
#
#        if login_button:
#            if authenticate(username, password):
#                st.session_state.authenticated = True
#                st.success("You are successfully logged in!")
#            else:
#                st.error("Invalid username or password.")
#    else:
#        main()

def handle_login():
    if authenticate(st.session_state.username, st.session_state.password):
        st.session_state.authenticated = True
        st.session_state.login_error = False
    else:
        st.session_state.authenticated = False
        st.session_state.login_error = True


def run():
    # Initialize session state
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "login_error" not in st.session_state:
        st.session_state.login_error = False

    
    if not st.session_state.authenticated:
        st.subheader("Login")
        st.session_state.username = st.text_input("Username")
        st.session_state.password = st.text_input("Password", type="password")

        st.button("Login", on_click=handle_login)

        if st.session_state.login_error:
            st.error("Invalid username or password.")

    else:
        main()


def main():
    set_seed()

    # title
    st.set_page_config(page_title="🎓 Expert System")

    # model
    model_path = "/aic-nas1/llm/model/sentence_transformers/all-MiniLM-L6-v2"
    model = SentenceTransformer(model_path)#'models/model'
     
    # table
    db_path = "./DB/ee_jira_minilm"
    table_name = "ee_jira"
    table = lancedb.connect(db_path).open_table(table_name)
    backend_objects = (model, table)
    # chat
    Chat(backend_objects)


if __name__ == "__main__":
    run()
