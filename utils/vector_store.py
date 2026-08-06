from langchain_community.vectorstores import Chroma

def create_vector_store(chunks, embedding):
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory="vector_db"
    )
    return vector_db