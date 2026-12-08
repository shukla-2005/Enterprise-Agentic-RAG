import unittest
from unittest.mock import AsyncMock, patch

from nemoguardrails.embeddings.index import IndexItem
from app.guardrails.search import ApiEmbeddingsIndex


class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_cosine_order_threshold_and_metadata(self):
        with patch("app.guardrails.search.GoogleEmbeddingModel") as model:
            model.return_value.encode_async = AsyncMock(side_effect=[
                [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
                [[1.0, 0.0]], [[1.0, 0.0]],
            ])
            index = ApiEmbeddingsIndex()
            items = [IndexItem("same", {"intent": "hello"}), IndexItem("other"), IndexItem("opposite")]
            await index.add_items(items)
            await index.build()
            self.assertEqual(await index.search("query", max_results=2), items[:2])
            self.assertEqual(await index.search("query", threshold=0.9), items[:1])
            self.assertEqual(index.embedding_size, 2)

    async def test_failed_batch_does_not_modify_index(self):
        with patch("app.guardrails.search.GoogleEmbeddingModel") as model:
            model.return_value.encode_async = AsyncMock(return_value=[[0.0, 0.0]])
            index = ApiEmbeddingsIndex()
            with self.assertRaises(ValueError):
                await index.add_items([IndexItem("bad")])
            self.assertEqual(await index.search("query"), [])

    async def test_geo_restricted_api_falls_back_to_local_hash_embeddings(self):
        with patch("app.guardrails.search.GoogleEmbeddingModel") as model:
            model.return_value.encode_async = AsyncMock(
                side_effect=RuntimeError("400 FAILED_PRECONDITION: User location is not supported for the API use.")
            )
            index = ApiEmbeddingsIndex()
            items = [IndexItem("hello there", {"intent": "greeting"}), IndexItem("kubernetes deployment")]
            await index.add_items(items)
            await index.build()
            results = await index.search("hello", max_results=1)
            self.assertEqual(results, [items[0]])
            self.assertEqual(index.embedding_size, 256)
