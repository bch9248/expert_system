import streamlit as st
import base64


def display_pdf(pdf_path):
    with open(pdf_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode("utf-8")
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="700" height="1000"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

st.title("Tutorial")
pdf_path = "Tutorials/how_to_start.pdf"  # Change this to your PDF file path
display_pdf(pdf_path)
