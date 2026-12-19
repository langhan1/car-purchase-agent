import os
from langchain_community.document_loaders import TextLoader,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
UPLOAD_DIR='upload_docs'
def build_chunks(chunk_size=300,chunk_overlap=50):
    texts=[]
    for f in sorted(os.listdir(UPLOAD_DIR)):
        p=os.path.join(UPLOAD_DIR,f)
        if f.endswith('.txt'):
            docx=TextLoader(p,encoding='utf_8').load()
        elif f.endswith('.pdf'):
            docx=PyPDFLoader(p,mode='single').load()
        else:
            continue
        for d in docx:
            if d.page_content.strip():
                texts.append(d.page_content)
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；"]
    )
    chunks=[]
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return texts,chunks

if __name__=='__main__':
    texts,chunks=build_chunks()
    print("文档段数:", len(texts))
    print("总片段数:", len(chunks))
