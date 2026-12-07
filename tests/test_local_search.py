import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services.retrieval import local_search


class LocalSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.corpus_root = Path(self.temp_dir.name)
        (self.corpus_root / "true").mkdir()
        (self.corpus_root / "true" / "kubernetes.json").write_text(
            json.dumps({
                "filename": "kubernetes.txt",
                "chunks": [
                    "Kubernetes deployments keep the requested number of replicas running.",
                    "A VLAN separates traffic into logical network segments.",
                ],
            }),
            encoding="utf-8",
        )
        local_search._load_local_corpus.cache_clear()

    def tearDown(self):
        local_search._load_local_corpus.cache_clear()
        self.temp_dir.cleanup()

    def test_ranks_relevant_chunks_and_returns_source_metadata(self):
        with patch.object(local_search, "CORPUS_ROOT", self.corpus_root):
            results = local_search.search_local_knowledge(
                "Kubernetes deployment replicas", limit=1
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "kubernetes.txt")
        self.assertIn("replicas", results[0]["content"])
        self.assertEqual(results[0]["retrieval_source"], "local_processed_data")

    def test_no_matching_local_context_is_an_error(self):
        with patch.object(local_search, "CORPUS_ROOT", self.corpus_root):
            with self.assertRaisesRegex(RuntimeError, "No local knowledge matched"):
                local_search.search_local_knowledge("volcanic activity")
