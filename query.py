
from config import *

from embeddings.sentence_transformer import SentenceEmbedding
from vectorstores.pinecone_store import PineconeStore
from retrievers.retriever import Retriever
from llms.groq_llama import GroqLLM
from pipeline import RAGPipeline


NAMESPACE = "user-2"


def main():
    embedding = SentenceEmbedding(
        EMBEDDING_MODEL
    ).get_model()

    vectorstore = PineconeStore(
        PINECONE_INDEX_NAME,
        embedding
    ).connect(namespace=NAMESPACE)

    retriever = Retriever(vectorstore)
    llm = GroqLLM()

    rag = RAGPipeline(retriever, llm)

    print("DocuQuery RAG is ready.")
    print("Type 'exit' to stop.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            print("Please enter a question.")
            continue

        try:
            answer = rag.ask(question)
            print("\nAnswer:\n")
            print(answer)

        except Exception as error:
            print(f"Error generating answer: {error}")


if __name__ == "__main__":
    main()
