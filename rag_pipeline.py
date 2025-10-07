from langchain_community.document_loaders import PyPDFLoader
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import CrossEncoder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate


def load_pdf(file_path: str):
    """Load PDF and return pages."""
    print(f"Loading PDF ...................: {file_path}")
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"Total pages loaded: {len(pages)}")
    return pages


def generate_embeddings(pages):
    """Generate embeddings for each page."""
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    embeddings_list = []
    print("Generating embedding work is in progress...")
    for page in pages:
        content = page.page_content
        # embedding = embedding_model.embed_query(content)
        embedding = embedding_model.embed_documents([content])[0] 
        embeddings_list.append({"content": content, "embedding": embedding})
        
    return embeddings_list, embedding_model


def store_in_pinecone(embeddings_list, index_name="amity-database"):
    print("Storing embeddings in Pinecone...")
    """Store embeddings in Pinecone and return index."""
    pc = Pinecone(api_key="pcsk_5qj9jc_6WPE7Jr4rsB6GKM6nTZXL4EBpgu4oV6j6jh29TTnuEK8ihdZkqwtL9gQnh92T3b")

    # Create index if not exists
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    index = pc.Index(index_name)
    records = [
        {
            "id": f"chunk-{i}",
            "values": item["embedding"],
            "metadata": {"text": item["content"]}
        }
        for i, item in enumerate(embeddings_list)
    ]

    index.upsert(vectors=records, namespace="amity")
    return index


def semantic_search(query, embedding_model, index, top_k=3):
    """Perform semantic search in Pinecone."""
    print("Performing semantic search...")
    query_vector = embedding_model.embed_query(query)
    search_results = index.query(
        vector=query_vector, namespace="amity", include_metadata=True, top_k=top_k
    )
    return search_results


def rerank_results(query, search_results, top_n=2):
    """Rerank results using CrossEncoder."""
    print("Reranking results...")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [(query, doc['metadata']['text']) for doc in search_results['matches']]
    scores = reranker.predict(pairs)
    reranked = sorted(
        zip(search_results['matches'], scores), key=lambda x: x[1], reverse=True
    )[:top_n]
    return reranked


def generate_answer(context, query):
    """Generate answer using Gemini model."""
    print("Generating answer...")
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key="AIzaSyDGcDBJjKJKfWRlkAzM_Gfk54MbC0fW3QM"
    )
    prompt = PromptTemplate.from_template("""
    You are a helpful assistant. Use the provided context to answer the query.
    If the answer is not in the context, say you don't know.

    Context:
    {context}

    Query : {query}

    Answer:
    """)
    chain = prompt | model
    result = chain.invoke({"context": context, "query": query})
    return result.content
