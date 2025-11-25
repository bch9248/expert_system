from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import SpacyTextSplitter, RecursiveCharacterTextSplitter
from utils import (
    read_yaml_file
    )
import argparse


class File_processor:
    def __init__(self):
        pass
    def read_file(self):
        pass
    def chunking(self):
        pass

class PDFFile_processor(File_processor):
    def __init__(self,ExpArgs):
        self.ExpArgs=ExpArgs
    def read_file(self,file_in):
        loader = PyPDFLoader(file_in)
        PDF_data = loader.load()
        return PDF_data
    def chunking(self, PDF_data):
        text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.ExpArgs['Splitter']['chunksize'],
                chunk_overlap=self.ExpArgs['Splitter']['chunk_overlap'],
                separators=["\n"]
                )
        # PDF_data=self.read_file(self.ExpArgs['DocxFile_in'])
        all_splits = text_splitter.split_documents(PDF_data)
        return all_splits

class DocxFile_processor(File_processor):    
    def __init__(self,ExpArgs):
        self.ExpArgs=ExpArgs
        self.docx_filein=ExpArgs['DocxFile_in']
    def read_file(self,file_in):
        loader = Docx2txtLoader(self.ExpArgs['DocxFile_in'])
        Docx_data = loader.load()
        return Docx_data
    def chunking(self, Docx_data):
        text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.ExpArgs['Splitter']['chunksize'],
                chunk_overlap=self.ExpArgs['Splitter']['chunk_overlap'],
                separators=["\n"]
                )
        all_splits = text_splitter.split_documents(Docx_data)
        return all_splits

if __name__=="__main__":
    def Argparse():
        parser = argparse.ArgumentParser(description='Your script description here.')
        parser.add_argument('--OutFile_path', type=str, default="/home/jovyan/model/Embedder",
                help='Output')
        parser.add_argument('--argSetting', type=str, default="/home/jovyan/aic-nas2/datasets/RAG_testset/config/SentenceEmb.yaml",help='')
        parser.add_argument('--verbose', type=bool, default=True,help='')
        args = parser.parse_args()
        return args

    args=Argparse()
    ExpArgs = read_yaml_file(args.argSetting)
#     pdf_processor=PDFFile_processor(ExpArgs)
#     PDF_data=pdf_processor.read_file(ExpArgs['DocxFile_in'])
#     all_splits=pdf_processor.chunking(PDF_data)
#     print(all_splits)
    
    processor=DocxFile_processor(ExpArgs)
    Docx_data=processor.read_file(ExpArgs['DocxFile_in'])
    all_splits=processor.chunking(Docx_data)
    print(all_splits)



