"""无需下载模型的检索回归测试：python -m unittest discover -s tests -p test_retriever.py"""

import unittest
from unittest.mock import patch
from uuid import uuid4

import chromadb

from rag import retriever


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.collection = chromadb.EphemeralClient().get_or_create_collection(
            "retriever_test_" + uuid4().hex[:12], embedding_function=None
        )
        retriever._bm25_index.cache_clear()
        self.collection_patch = patch.object(
            retriever, "get_collection", return_value=self.collection
        )
        self.embedding_patch = patch.object(
            retriever, "embed_question", return_value=[1.0, 0.0]
        )
        self.collection_patch.start()
        self.embedding_patch.start()

    def tearDown(self):
        self.embedding_patch.stop()
        self.collection_patch.stop()
        retriever._bm25_index.cache_clear()

    def add_samples(self):
        self.collection.upsert(
            ids=["a1", "a2", "b1"],
            embeddings=[[1, 0], [0.9, 0.1], [0, 1]],
            documents=[
                "MX-01 E1 water fault",
                "MX-01 filter cleaning",
                "BX-02 F03 cooling fault",
            ],
            metadatas=[
                {"brand_name": "A", "category_code": "WM", "model_code": "MX-01", "source_id": "a.pdf"},
                {"brand_name": "A", "category_code": "WM", "model_code": "MX-01", "source_id": "a.pdf"},
                {"brand_name": "B", "category_code": "RF", "model_code": "BX-02", "source_id": "b.pdf"},
            ],
        )

    def test_empty_and_no_match(self):
        self.assertEqual(retriever.dense_search("E1"), [])
        self.assertEqual(retriever.bm25_search("E1"), [])
        self.assertEqual(retriever.retrieve("E1"), [])
        self.add_samples()
        self.assertEqual(retriever.retrieve("  "), [])
        self.assertEqual(retriever.bm25_search("unknown_token"), [])
        self.assertEqual(retriever.dense_search("E1", filters={"model_code": "missing"}), [])

    def test_filters_dense_bm25_and_exact_code(self):
        self.add_samples()
        filters = {"brand_name": "A", "category_code": "WM", "model_code": "MX-01"}
        self.assertEqual(len(retriever.dense_search("E1", filters=filters)), 2)
        self.assertEqual(retriever.bm25_search("E1", filters=filters)[0]["id"], "a1")
        self.assertEqual(retriever.bm25_search("BX-02")[0]["id"], "b1")
        self.assertEqual(retriever.bm25_search("E1", filters={"brand_name": "B"}), [])
        self.assertEqual(retriever.bm25_search("E1", filters={"source_id": "a.pdf"})[0]["id"], "a1")

    def test_fusion_rerank_and_refresh(self):
        self.add_samples()
        fused = retriever.hybrid_search("E1", dense_k=3, bm25_k=3, candidate_k=3)
        self.assertEqual(len({item["id"] for item in fused}), len(fused))
        self.assertEqual(fused[0]["id"], "a1")
        self.assertIn("dense_distance", fused[0]["scores"])
        self.assertIn("bm25_score", fused[0]["scores"])

        class FakeReranker:
            def predict(self, pairs, **kwargs):
                return list(range(len(pairs)))

        with patch.object(retriever, "get_reranker", return_value=FakeReranker()):
            ranked = retriever.rerank("E1", fused, k=2)
            self.assertEqual(len(ranked), 2)
            self.assertGreaterEqual(
                ranked[0]["scores"]["rerank_score"], ranked[1]["scores"]["rerank_score"]
            )
            self.assertTrue(ranked[0]["id"])
            self.assertTrue(ranked[0]["metadata"]["source_id"])

        self.collection.delete(ids=["a1"])
        self.collection.upsert(
            ids=["a3"], embeddings=[[1, 0]],
            documents=["MX-01 E1 updated repair"],
            metadatas=[{"brand_name": "A", "model_code": "MX-01", "source_id": "a.pdf"}],
        )
        self.assertEqual(retriever.bm25_search("updated")[0]["id"], "a3")
        self.collection.delete(ids=["a2", "a3", "b1"])
        self.assertEqual(retriever.bm25_search("E1"), [])


if __name__ == "__main__":
    unittest.main()
