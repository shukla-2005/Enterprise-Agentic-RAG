import unittest
from unittest.mock import patch

import httpx

from app.services.retrieval import embedding, qdrant_service


class RetrievalFailureTests(unittest.TestCase):
    def test_embedding_failure_does_not_select_another_model(self):
        with patch.object(embedding, "_active_model", None), \
             patch.object(embedding, "_model_type", None), \
             patch.object(embedding, "GoogleGenerativeAIEmbeddings") as factory:
            factory.return_value.embed_query.side_effect = RuntimeError("API unavailable")
            with self.assertRaisesRegex(RuntimeError, "Gemini embeddings unavailable"):
                embedding.embed_query("Kubernetes")
            self.assertIsNone(embedding._active_model)

    def test_retrieval_failure_is_not_an_empty_success(self):
        with patch.object(qdrant_service, "embed_query", side_effect=RuntimeError("API unavailable")), \
             patch.object(qdrant_service, "client") as client:
            with self.assertRaisesRegex(RuntimeError, "Knowledge retrieval is unavailable"):
                qdrant_service.search_enterprise_knowledge("Kubernetes")
            client.query_points.assert_not_called()

    def test_qdrant_network_failure_uses_local_corpus(self):
        fallback_results = [{"content": "local context", "source": "local.txt", "score": 1.0}]
        try:
            raise httpx.ConnectError("reset")
        except httpx.ConnectError:
            try:
                raise RuntimeError("Qdrant response wrapper")
            except RuntimeError as error:
                wrapped_error = error

        with patch.object(qdrant_service, "embed_query", return_value=[0.1]), \
             patch.object(qdrant_service.client, "query_points", side_effect=wrapped_error), \
             patch.object(qdrant_service, "search_local_knowledge", return_value=fallback_results):
            results = qdrant_service.search_enterprise_knowledge("Kubernetes")

        self.assertEqual(results, fallback_results)

    def test_non_network_qdrant_failure_does_not_use_local_corpus(self):
        with patch.object(qdrant_service, "embed_query", return_value=[0.1]), \
             patch.object(qdrant_service.client, "query_points", side_effect=RuntimeError("bad request")), \
             patch.object(qdrant_service, "search_local_knowledge") as local_search:
            with self.assertRaisesRegex(RuntimeError, "Knowledge retrieval is unavailable"):
                qdrant_service.search_enterprise_knowledge("Kubernetes")

        local_search.assert_not_called()

    def test_geo_restricted_gemini_embeddings_uses_local_corpus(self):
        fallback_results = [{"content": "local context", "source": "local.txt", "score": 1.0}]
        try:
            raise RuntimeError("400 FAILED_PRECONDITION. User location is not supported for the API use.")
        except RuntimeError:
            try:
                raise RuntimeError("Gemini embeddings unavailable; cannot query the existing vector collection")
            except RuntimeError as wrapped_error:
                embedding_error = wrapped_error

        with patch.object(qdrant_service, "embed_query", side_effect=embedding_error), \
             patch.object(qdrant_service, "search_local_knowledge", return_value=fallback_results):
            results = qdrant_service.search_enterprise_knowledge("Kubernetes")

        self.assertEqual(results, fallback_results)
