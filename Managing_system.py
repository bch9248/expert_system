import streamlit as st
import dev_page.develop_fn as develop_fn
import dev_page.show_db as show_db
import dev_page.upload_db as upload_db

# Set up the sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Develop Function", "Show Database","Upload Database"])

# Display the selected page
if page == "Develop Function":
    develop_fn.main()  # Call the main function inside develop_fn.py
elif page == "Show Database":
    show_db.main()  # Call the main function inside show_db.py
elif page == "Upload Database":
    upload_db.main()  # Call the main function inside show_db.py

