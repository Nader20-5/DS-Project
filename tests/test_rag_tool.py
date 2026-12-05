import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.build_chroma import POLICIES_DIR, build_chroma_index, chunk_text
import tools.rag_tool as rag_tool
from tools.rag_tool import search_lending_policies


class Member2ChromaTests(unittest.TestCase):
    def test_policy_files_count_and_non_empty(self) -> None:
        txt_files = [
            f for f in os.listdir(POLICIES_DIR)
            if f.endswith(".txt") and os.path.isfile(os.path.join(POLICIES_DIR, f))
        ]
        self.assertGreaterEqual(len(txt_files), 6)
        self.assertLessEqual(len(txt_files), 8)
        for fname in txt_files:
            path = os.path.join(POLICIES_DIR, fname)
            with open(path, "r", encoding="utf-8") as f:
                self.assertTrue(f.read().strip(), f"Policy file is empty: {fname}")

    def test_chunk_text_respects_size_and_content(self) -> None:
        sample = "Sample Policy\n\n" + ("word " * 140).strip()
        chunks = chunk_text(sample, chunk_size=300, overlap=40)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.startswith("Sample Policy"))

    def test_input_validation_never_raises(self) -> None:
        invalid_cases = [
            ("", 3),
            ("   ", 3),
            (None, 3),
            (123, 3),
            ("a" * 501, 3),
            ("what is DTI", 0),
            ("what is DTI", 6),
            ("what is DTI", True),
            ("what is DTI", "3"),
        ]
        for query, k in invalid_cases:
            res = search_lending_policies(query, k=k)  # type: ignore[arg-type]
            self.assertIsInstance(res, dict)
            self.assertEqual(res.get("status"), "error")
            self.assertTrue(res.get("message"))

    def test_missing_chroma_dir_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = os.path.join(tmp, "does_not_exist")
            with (
                patch.object(rag_tool, "CHROMA_DIR", missing_dir),
                patch.object(rag_tool, "_client", None),
                patch.object(rag_tool, "_collection", None),
            ):
                res = search_lending_policies("how to reduce debt to income ratio", k=3)
                self.assertEqual(res["status"], "error")
                self.assertIn("message", res)

    def test_real_chroma_search_contract_and_idempotency(self) -> None:
        # Ensure built index returns accurate, sorted, contract-compliant results
        res = search_lending_policies("how to reduce debt to income ratio", k=3)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["query"], "how to reduce debt to income ratio")
        results = res["results"]
        self.assertGreater(len(results), 0)
        self.assertLessEqual(len(results), 3)

        scores = [item["score"] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for item in results:
            self.assertIn("text", item)
            self.assertIn("source", item)
            self.assertIn("score", item)
            self.assertTrue(item["source"].endswith(".txt"))
            self.assertGreaterEqual(item["score"], 0.0)
            self.assertLessEqual(item["score"], 1.0)

        sources = [item["source"] for item in results]
        self.assertIn("dti_explained.txt", sources)

    def test_idempotent_rebuild_in_temp_dir(self) -> None:
        import chromadb

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            first = build_chroma_index(chroma_dir=tmp)
            second = build_chroma_index(chroma_dir=tmp)
            self.assertEqual(first["files_indexed"], second["files_indexed"])
            self.assertEqual(first["chunks_indexed"], second["chunks_indexed"])
            self.assertGreater(second["chunks_indexed"], second["files_indexed"])

            client = chromadb.PersistentClient(path=tmp)
            collection = client.get_collection(name=second["collection_name"])
            self.assertEqual(collection.count(), second["chunks_indexed"])


if __name__ == "__main__":
    unittest.main()
