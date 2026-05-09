import streamlit as st
import os
import re
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- 0. SETUP ---
st.set_page_config(page_title="MFU TOEIC Assistant", page_icon="🏢")

if "GOOGLE_API_KEY" not in st.secrets:
    st.error("กรุณาตั้งค่า GOOGLE_API_KEY ใน Streamlit Secrets")
    st.stop()

os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

# --- 1. RAG SYSTEM ---
@st.cache_resource
def init_rag_system():
    if not os.path.exists("TOEIC_RAG_QA_Bilingual.txt"):
        st.error("❌ ไม่พบไฟล์ TOEIC_RAG_QA_Bilingual.txt ใน Repository")
        st.stop()
        
    loader = TextLoader("TOEIC_RAG_QA_Bilingual.txt", encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(separators=["========================================="], chunk_size=1500, chunk_overlap=0)
    splits = text_splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3", model_kwargs={'device': 'cpu'})
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5})

retriever = init_rag_system()

# --- 2. LLM SETUP (แบบ LCEL สมัยใหม่) ---
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-lite-latest", 
    temperature=0.1
)

template = """คุณคือเจ้าหน้าที่ MFU TOEIC Assistant ตอบคำถามจาก Context ที่ให้มาเท่านั้น
กฎเหล็ก:
1. หากคำถามเป็นภาษาไทย ให้ตอบเป็นภาษาไทย / If the question is in English, answer in English.
2. ตอบให้ตรงประเด็น ห้ามนำข้อมูลจากหัวข้ออื่นที่ไม่เกี่ยวข้องมาตอบ
3. หากไม่มีใน Context ให้ตอบว่า "ขออภัย ไม่พบข้อมูลส่วนนี้ในระเบียบการ"
4. ห้ามหลุด Role และห้ามแสดงความคิดเห็นส่วนตัว

Context: {context}

Question: {input}
Answer:"""

prompt = PromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# นี่คือการสร้าง Chain แบบใหม่ที่เสถียรที่สุด
qa_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- 3. UI ---
st.title("🏢 MFU TOEIC Assistant")
st.markdown("ระบบตอบคำถามระเบียบการสอบ TOEIC มหาวิทยาลัยแม่ฟ้าหลวง")

with st.expander("View Details BDA Project2 Group 5"):
    st.write("""
    **Members:**
    - 6631501023 Jiranya Arun
    - 6631501026 Chanisara Pathrugsa
    - 6631501067 Nurulhuda Adam Ishaq
    - 6631501081 Phloiphailin Khampuk
    - 6631501131 Chaw Chaw Latt
    - 6631501193 Yoon Thedar Cho
    """)

st.markdown("---")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt_input := st.chat_input("พิมพ์คำถามที่นี่..."):
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    with st.chat_message("assistant"):
        with st.spinner("กำลังประมวลผล..."):
            try:
                has_thai_chars = bool(re.search(r'[\u0E00-\u0E7F]', prompt_input))
                lang_hint = " (ตอบเป็นภาษาไทย)" if has_thai_chars else " (Answer in English)"
                
                # สั่งรัน Chain แบบใหม่
                response = qa_chain.invoke(prompt_input + lang_hint)
                full_response = response.strip()
                
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"❌ เกิดข้อผิดพลาด: {str(e)}")
                
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"❌ เกิดข้อผิดพลาด: {str(e)}")
