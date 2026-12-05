"""Member 2: Simple tests for ChromaDB index builder and search_lending_policies."""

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
    def test_policy_files_exist(self) -> None:
        files = [f for f in os.listdir(POLICIES_DIR) if f.endswith(".txt")]
        self.assertTrue(6 <= len(files) <= 8)
        for name in files:
            with open(os.path.join(POLICIES_DIR, name), encoding="utf-8") as f:
                self.assertTrue(f.read().strip(), f"Empty policy file: {name}")

    def test_chunk_text_keeps_title(self) -> None:
        chunks = chunk_text("Sample Policy\n\n" + ("word " * 140).strip(), chunk_size=300, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.startswith("Sample Policy") for c in chunks))

    def test_validation_and_missing_db(self) -> None:
        for q, k in [("", 3), ("   ", 3), (None, 3), ("a" * 501, 3), ("DTI", 0), ("DTI", 6), ("DTI", True)]:
            res = search_lending_policies(q, k=k)  # type: ignore[arg-type]
            self.assertEqual(res["status"], "error")

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(rag_tool, "CHROMA_DIR", os.path.join(tmp, "missing")), patch.object(rag_tool, "_collection", None):
                res = search_lending_policies("how to reduce debt to income ratio", k=3)
                self.assertEqual(res["status"], "error")

    def test_real_search_and_idempotent_rebuild(self) -> None:
        res = search_lending_policies("how to reduce debt to income ratio", k=3)
        self.assertEqual(res["status"], "ok")
        self.assertTrue(1 <= len(res["results"]) <= 3)
        scores = [r["score"] for r in res["results"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertIn("dti_explained.txt", [r["source"] for r in res["results"]])

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            first = build_chroma_index(chroma_dir=tmp)
            second = build_chroma_index(chroma_dir=tmp)
            self.assertEqual(first["chunks_indexed"], second["chunks_indexed"])


if __name__ == "__main__":
    unittest.main()
