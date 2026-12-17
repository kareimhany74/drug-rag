import unittest

from ingestion.chunking import chunk_documents, split_text
from ingestion.documents import Document


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_text("Title\nline one\nline two", 200, 20), ["Title\nline one\nline two"])

    def test_long_text_split_on_lines_with_header_and_overlap(self):
        lines = [f"Line {i}: " + "x" * 60 for i in range(30)]
        text = "Header line\n" + "\n".join(lines)
        chunks = split_text(text, 400, 100)
        self.assertGreater(len(chunks), 1)
        for i, chunk in enumerate(chunks):
            self.assertLessEqual(len(chunk), 400)
            self.assertTrue(chunk.startswith("Header line"))
            if i:
                self.assertIn(f"part {i + 1} of {len(chunks)}", chunk.splitlines()[0])
        # Every original line survives intact somewhere.
        joined = "\n".join(chunks)
        for line in lines:
            self.assertIn(line, joined)
        # Overlap: the last line of chunk 1 is repeated at the start of chunk 2.
        self.assertEqual(chunks[0].splitlines()[-1], chunks[1].splitlines()[1])

    def test_very_long_single_line_is_split(self):
        text = "H\n" + "; ".join(f"item {i} value {i * 3}" for i in range(200))
        chunks = split_text(text, 300, 30)
        self.assertTrue(all(len(c) <= 300 for c in chunks))
        self.assertGreater(len(chunks), 3)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            split_text("abc", 30, 0)
        with self.assertRaises(ValueError):
            split_text("abc", 300, 300)

    def test_chunk_metadata_and_ids(self):
        docs = [
            Document("record:1", "record", "Respondent 1\nshort", {"respondent_id": 1}),
            Document("summary:x", "drug_summary", "Summary\n" + "\n".join("y" * 80 for _ in range(10)), {}),
        ]
        chunks = chunk_documents(docs, 300, 50)
        self.assertEqual(chunks[0].chunk_id, "record:1")
        self.assertEqual(chunks[0].metadata["respondent_id"], 1)
        multi = [c for c in chunks if c.doc_id == "summary:x"]
        self.assertGreater(len(multi), 1)
        self.assertEqual([c.chunk_id for c in multi], [f"summary:x#{i}" for i in range(len(multi))])
        self.assertTrue(all(c.metadata["chunk_count"] == len(multi) for c in multi))
        self.assertTrue(all(len(c.content_hash) == 64 for c in chunks))


if __name__ == "__main__":
    unittest.main()
