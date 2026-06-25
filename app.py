import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

st.set_page_config(page_title="我的RAG知识库")
st.title("企业内部知识库问答系统")

prompt_template = """你是一个严格基于知识库的问答助手。请根据以下已知信息回答问题，如果无法从信息中找到答案，请说“根据现有文档无法回答”。

已知信息：
{context}

问题：{question}
回答："""

PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

PERSIST_DIR = "./chroma_db"


@st.cache_resource
def init_rag():
    loader = PyPDFLoader("操作手册：互普威盾AI工作空间-用户端.pdf")
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    all_splits = text_splitter.split_documents(docs)

    # 使用本地 Ollama 嵌入和模型
    embeddings = OllamaEmbeddings(model="bge-m3")
    vectordb = Chroma.from_documents(
        documents=all_splits, embedding=embeddings,
        persist_directory="./chroma_db"
    )
    vectordb.persist()

    llm = Ollama(model="qwen2.5:7b")
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectordb.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )
    return qa


qa = init_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("请输入你的问题"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.spinner("思考中..."):
        result = qa({"query": prompt})
        answer = result["result"]
        sources = result["source_documents"]

    st.chat_message("assistant").write(answer)
    with st.expander("查看参考来源"):
        for i, doc in enumerate(sources):
            st.write(f"**片段{i + 1}**（来自 {doc.metadata['source']}）:")
            st.write(doc.page_content[:200] + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})