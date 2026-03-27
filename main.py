import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

print("initilazing components...")
embeddings = GoogleGenerativeAIEmbeddings(model = "models/gemini-embedding-001",google_api_key=os.getenv('GOOGLE_API_KEY'))

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

vectorstore = PineconeVectorStore(index_name=os.getenv('PINECONE_INDEX_NAME'),embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """ Answer the question based only on the following context:
    {context}

    Question:{question}
    Provide a detailed answer:"""
)

def format_docs(docs):
    """
    Format the retrievd documents into a single string"""
    return "\n\n".join(doc.page_content for doc in docs )

def retrieval_chain_without_lcel(query:str):
    docs = retriever.invoke(query)
    context= format_docs(docs)
    messages = prompt_template.format_messages(context = context,question = query)
    response = llm.invoke(messages)
    return response.content

if __name__ =="__main__":
    print("Retrieving...")

    #query
    query = "what is pinecone in machine learning?"
    print("\n" + "=" * 70)
    print("Implementation 0 : Raw LLM Invocation (No RAG)")
    response = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print( response.content)

    print("\n" + "=" * 70)
    print("Implementation 1 : Retrieval Augmented Generation (RAG) without LCE")
    response = retrieval_chain_without_lcel(query)
    print("\nAnswer:")
    print(response)

