import sys
import unittest
from types import ModuleType
from unittest.mock import patch

from vectorstores.pinecone_store import PineconeStore


class FakePineconeVectorStore:
    connected = []
    created = []

    def __init__(self, **kwargs):
        self.options = kwargs
        self.connected.append(kwargs)

    @classmethod
    def from_documents(cls, documents, **kwargs):
        cls.created.append((documents, kwargs))
        return "indexed"


class PineconeNamespaceTests(unittest.TestCase):
    def setUp(self):
        FakePineconeVectorStore.connected = []
        FakePineconeVectorStore.created = []
        fake_module = ModuleType("langchain_pinecone")
        fake_module.PineconeVectorStore = FakePineconeVectorStore
        self.module_patch = patch.dict(sys.modules, {"langchain_pinecone": fake_module})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def test_namespace_is_used_for_connections_and_document_ingest(self):
        store = PineconeStore("docuquery", "embedding")

        connected = store.connect(namespace="user-23")
        created = store.create_store(["chunk"], namespace="user-23")

        self.assertEqual(connected.options["namespace"], "user-23")
        self.assertEqual(FakePineconeVectorStore.connected[0]["index_name"], "docuquery")
        self.assertEqual(created, "indexed")
        self.assertEqual(FakePineconeVectorStore.created[0][1]["namespace"], "user-23")


if __name__ == "__main__":
    unittest.main()
