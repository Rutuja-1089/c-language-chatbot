import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS 
st.set_page_config(page_title="c++ rag chatbot") 
st.title("c++ rag chatbot")
st.write("ask any question related to c++ introduction")
@st.cache_resource
def load_vectorstore():
  loader = TextLoader(r"C:\Users\ASUS\Downloads\genai-2\C++_Introduction.txt", encoding="utf-8")     
  documents = loader.load()
  text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
  )
  finalDocuments = text_splitter.split_documents(documents)
  embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
  db= FAISS.from_documents(finalDocuments,embeddings)
  return db
db=load_vectorstore() 
query =st.text_input("enter the question about c++")
if query:
  docs= db.similarity_search(query,k=3)
  st.subheader("tretrived context:")
  for i,doc in enumerate(docs):
    st.markdown(f"**result{i+1}**")
    st.write(doc.page_content)
