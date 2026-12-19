import os
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
UPLOAD_DIR='upload_docs'
def build_chunks(chunk_size=300,chunk_overlap=50):
    texts=[]
    for f in sorted(os.listdir(UPLOAD_DIR)):
        p=os.path.join(UPLOAD_DIR,f)
        if f.endswith('.txt'):
            docs=TextLoader(p,encoding="utf-8").load()
        elif f.endswith(".pdf"):
            docs=PyPDFLoader(p,mode="single").load()
        else:
            continue
        for d in docs:
            if d.page_content.strip():
                texts.append(d.page_content)
    splitters=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；"]
    )
    chunks=[]
    for t in texts:
        chunks.extend(splitters.split_text(t))
    return texts,chunks