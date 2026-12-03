import os

os.environ["HF_HOME"] = "/opt/hf-cache"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/opt/hf-cache"

import config
from embeddings.sentence_transformer import SentenceEmbedding
from vectorstores.pinecone_store import PineconeStore

embedding = SentenceEmbedding(config.EMBEDDING_MODEL).get_model()

for user_id in (2, 4, 6, 7):
    ns = "user-{}".format(user_id)
    vs = PineconeStore(config.PINECONE_INDEX_NAME, embedding).connect(namespace=ns)
    question = (
        "What distinguishes naive RAG from advanced RAG "
        "in terms of retrieval optimization?"
    )
    try:
        results = vs.similarity_search_with_score(question, k=3)
    except Exception as error:
        print("ns={} ERROR: {}".format(ns, error))
        continue
    print("ns={} returned {} results".format(ns, len(results)))
    for doc, score in results:
        meta = doc.metadata
        print(
            "  score={:.4f} doc_id={} page={} source={}".format(
                score,
                meta.get("document_id"),
                meta.get("page"),
                meta.get("source"),
            )
        )
        print("  content: {}".format(doc.page_content[:120]))
