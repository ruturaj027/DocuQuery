# vectorstores/pinecone_store.py

class PineconeStore:

    def __init__(self, index_name, embedding):

        self.index_name = index_name
        self.embedding = embedding

    def create_store(self, docs, namespace=None):
        from langchain_pinecone import PineconeVectorStore

        return PineconeVectorStore.from_documents(
            docs,
            embedding=self.embedding,
            index_name=self.index_name,
            namespace=namespace,
        )

    def connect(self, namespace=None):
        from langchain_pinecone import PineconeVectorStore

        return PineconeVectorStore(
            index_name=self.index_name,
            embedding=self.embedding,
            namespace=namespace,
        )