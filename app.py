import streamlit as st
import pypdf
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.docstore.document import Document

# --- Page config ---
st.set_page_config(page_title="Indian Railways Assistant", page_icon="🚆", layout="wide")

# Sidebar with logo
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/en/4/45/IRCTC_Logo.svg", width=200)
    st.markdown("### 🚆 Indian Railways Assistant")
    st.markdown(
        """
        Ask me about:
        - Ticket cancellation rules  
        - Tatkal refunds  
        - Train cancelled & refund  
        - Waitlist rules  
        """
    )
    st.markdown("---")
    st.markdown("Built with ❤️ by Sridhar Jammalamadaka | Streamlit + LangChain + OpenAI")

# Header
st.title("🚆 Indian Railways Assistant")
st.markdown("Your assistant for IRCTC cancellation & refund rules. Just ask your question below.")

# Load secret
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]

# Initialize embeddings
print("[INIT] Initializing embeddings model...")
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY
)
print("[INIT] Embeddings ready.")

# Load and combine PDF documents
def load_docs():
    print("[DOCS] Loading PDF documents...")
    docs = []
    pdf_paths = [
        "data/CancellationRulesforIRCTCTrain.pdf",
        "data/ETicketCancellationRefund Rules.pdf"
    ]
    for path in pdf_paths:
        print(f"[DOCS] Reading {path} ...")
        reader = pypdf.PdfReader(path)
        pages = []
        for idx, page in enumerate(reader.pages):
            txt = page.extract_text()
            if txt:
                pages.append(txt)
        print(f"[DOCS] Extracted {len(pages)} pages from {path}")
        full_text = "\n".join(pages)
        docs.append(Document(page_content=full_text, metadata={"source": path}))
    print("[DOCS] All PDFs loaded successfully.")
    return docs

# Hybrid chunking
def chunk_docs(docs):
    print("[CHUNK] Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"[CHUNK] Created {len(chunks)} chunks in total.")
    return chunks

# Build vector DB in memory
docs = load_docs()
chunks = chunk_docs(docs)
print("[VECTOR] Building in-memory Chroma vectorstore...")
vectorstore = Chroma.from_documents(chunks, embeddings)
print("[VECTOR] Vectorstore ready.")

# --- Hybrid Retriever: BM25 + Embeddings ---
print("[RETRIEVER] Setting up BM25 + Embeddings hybrid retriever...")
bm25 = BM25Retriever.from_documents(chunks)
bm25.k = 3
embedding_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

retriever = EnsembleRetriever(
    retrievers=[bm25, embedding_retriever],
    weights=[0.5, 0.5]
)
print("[RETRIEVER] Hybrid retriever ready.")

# Short-term memory
print("[MEMORY] Initializing conversation memory...")
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"  # only store answers
)

# LLM
print("[LLM] Initializing ChatOpenAI model...")
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    openai_api_key=OPENAI_API_KEY
)
print("[LLM] LLM ready.")

# Conversational-retrieval chain
qa_chain = ConversationalRetrievalChain.from_llm(
    llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True,
    output_key="answer"
)
print("[CHAIN] Conversational retrieval chain created.")

# Chat UI
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.chat_message("user", avatar="🧑").markdown(f"**You:** {msg['content']}")
    else:
        st.chat_message("assistant", avatar="🤖").markdown(f"**Assistant:** {msg['content']}")

# Accept new question
if prompt := st.chat_input("Ask about cancellation, refund, Tatkal..."):
    print(f"[QUERY] User asked: {prompt}")
    st.chat_message("user", avatar="🧑").markdown(f"**You:** {prompt}")
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Debug: show retrieved chunks
    retrieved = retriever.get_relevant_documents(prompt)
    for r in retrieved:
        print("[RETRIEVED CHUNK]", r.page_content[:200].replace("\n", " "), "...")

    # Run chain
    resp = qa_chain({"question": prompt})
    answer = resp["answer"]
    sources = [doc.metadata["source"] for doc in resp["source_documents"]]

    print(f"[ANSWER] {answer[:120]}...")
    if sources:
        print(f"[SOURCES] Retrieved from: {', '.join(set(sources))}")

    st.chat_message("assistant", avatar="🤖").markdown(f"**Assistant:** {answer}")

    if sources:
        st.markdown(
            f"<span style='color:gray;font-size:12px'>Sources: {', '.join(set(sources))}</span>",
            unsafe_allow_html=True
        )

    st.session_state.messages.append({"role": "assistant", "content": answer})
