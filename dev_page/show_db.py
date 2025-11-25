import streamlit as st
import sqlite3
import pandas as pd
from datetime import datetime, timedelta
from io import BytesIO
import streamlit as st
import dev_page.develop_fn  # Import the script manually
import matplotlib.pyplot as plt

def plot_query_len(data):
    # usage: plot_query_len(df_data['query'])
    query_lengths = [len(str(query)) for query in data]
    # Generate histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(query_lengths, bins=10, edgecolor='black', alpha=0.7)
    ax.set_xlabel("Query Length (Characters)")
    ax.set_ylabel("Frequency")
    ax.set_title("Histogram of User Query Lengths")
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Display the plot in Streamlit
    st.pyplot(fig)

# Calculate users in the last 30 minutes
def calculate_users_last_30_minutes(data):
    # Convert timestamp to datetime if it's not already
    data['timestamp'] = pd.to_datetime(data['timestamp'])
    # Get the current time
    now = datetime.now()
    # Filter for last 30 minutes
    last_30_min_data = data[data['timestamp'] >= now - timedelta(minutes=30)]
    # Count unique user IDs
    return last_30_min_data['user_id'].nunique()


def main():
    # Connect to the database
    conn = sqlite3.connect(f"DB/user_data_RF_V0.3.db")
    # conn = sqlite3.connect(f"DB/merged_user_data_RF.db")
    # conn = sqlite3.connect(f"DB/user_data_emc_2024-12-06.db")
    # user_data_emc
    # Query the data
    def fetch_user_data():
        query = "SELECT * FROM user_data"
        return pd.read_sql_query(query, conn)

    st.title("Inspect User Data")
    

    # Display data
    data = fetch_user_data()
    user_count=calculate_users_last_30_minutes(data)
    st.text(f"Current system time:\n {datetime.now()}")
    st.text(f"Users online: {user_count}")
    accumulated_Q_num=len(data)
    accumulated_user_num=len(set(data['user_ip']))
    # accumulated_user_likes=len(set(data['user_ip']))
    like_count = data['like_unlike'].str.lower().eq("like").sum()
    dislike_count = data['like_unlike'].str.lower().eq("dislike").sum()
    usercomment_count = data['user_comment'].str.lower().notna().sum()
    
    st.markdown("---")
    st.write("### All User Data", data)
    
    csv_buffer = BytesIO()
    data.to_csv(csv_buffer, encoding="cp950", index=False, errors='replace')
    csv_buffer.seek(0)

    
    # Optionally, download the data
    st.download_button(
        label="Download Data as CSV",
        data=csv_buffer,
        file_name="data_cp950.csv",
        mime="text/csv"
    )
    
    st.markdown(f"### User data statistics")
    st.text(f"Number of user questions: {accumulated_Q_num}\t liked: {like_count}\t disliked: {dislike_count}\t commented: {usercomment_count}")
    st.text(f"Number of users loggedin: {accumulated_user_num}")
    
    # plot_query_len(data['query'])