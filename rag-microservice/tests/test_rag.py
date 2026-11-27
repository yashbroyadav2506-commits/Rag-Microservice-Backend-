import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.core import rag


class DocumentIngestionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.vector_store = Mock()
        self.vector_store_patch = patch(
            "app.core.rag.get_vector_store", return_value=self.vector_store
        )
        self.vector_store_patch.start()

    def tearDown(self):
        self.vector_store_patch.stop()
        self.temporary_directory.cleanup()

    def test_txt_and_csv_are_chunked_and_tagged_with_owner(self):
        cases = (
            (".txt", "notes.txt", "Personal notes for indexing."),
            (".csv", "rows.csv", "name,value\nAda,analytical engine\n"),
        )
        for extension, filename, content in cases:
            with self.subTest(filename=filename):
                path = Path(self.temporary_directory.name) / f"upload{extension}"
                path.write_text(content, encoding="utf-8")
                count = rag.process_document(str(path), "user-123", filename)
                self.assertGreater(count, 0)
                chunks = self.vector_store.add_documents.call_args.args[0]
                self.assertTrue(chunks)
                self.assertTrue(all(chunk.metadata["user_id"] == "user-123" for chunk in chunks))
                self.assertTrue(all(chunk.metadata["source"] == filename for chunk in chunks))
        self.assertEqual(self.vector_store.add_documents.call_count, 2)

    def test_docx_loader_is_supported_and_empty_documents_are_rejected(self):
        path = Path(self.temporary_directory.name) / "upload.docx"
        path.write_bytes(b"test")
        loader = Mock()
        loader.load.return_value = [Document(page_content="Word document contents.")]
        with patch("app.core.rag.Docx2txtLoader", return_value=loader):
            self.assertEqual(rag.process_document(str(path), "user-123", "report.docx"), 1)

        loader.load.return_value = []
        with patch("app.core.rag.Docx2txtLoader", return_value=loader):
            with self.assertRaisesRegex(ValueError, "does not contain any text"):
                rag.process_document(str(path), "user-123", "report.docx")

    def test_query_retrieval_is_filtered_to_the_requested_owner(self):
        retriever = Mock()
        self.vector_store.as_retriever.return_value = retriever
        chain = Mock()
        chain.invoke.return_value = {
            "result": "Answer",
            "source_documents": [
                Document(
                    page_content="Source",
                    metadata={"source": "notes.txt", "user_id": "user-123"},
                )
            ],
        }
        with (
            patch("app.core.rag.ChatGroq"),
            patch("app.core.rag.RetrievalQA.from_chain_type", return_value=chain),
        ):
            result = rag.get_answer("Question", "user-123")

        self.vector_store.as_retriever.assert_called_once_with(
            search_kwargs={"k": 3, "filter": {"user_id": "user-123"}}
        )
        self.assertEqual(result, {"answer": "Answer", "sources": ["notes.txt"]})

    def test_verify_claim_uses_five_scoped_chunks_and_returns_page_metadata(self):
        source_text = "The archive opened in 1998."
        retriever = self.vector_store.as_retriever.return_value
        retriever.invoke.return_value = [
            Document(
                page_content=source_text,
                metadata={"source": "archive.pdf", "page": 2, "user_id": "user-123"},
            )
        ]
        prompt_seen = {}

        def fake_llm(prompt_value):
            prompt_seen["text"] = prompt_value.to_string()
            return json.dumps(
                {
                    "status": "Supported",
                    "reasoning": "The source gives the opening year.",
                    "quotes": ["The archive opened in\n1998."],
                }
            )

        with (
            patch("app.core.rag.get_user_filter", return_value={"user_id": "user-123"}),
            patch("app.core.rag.ChatGroq", return_value=RunnableLambda(fake_llm)),
        ):
            result = rag.verify_claim("The archive opened in 1998.", "user-123")

        self.vector_store.as_retriever.assert_called_once_with(
            search_kwargs={"k": 5, "filter": {"user_id": "user-123"}}
        )
        retriever.invoke.assert_called_once_with("The archive opened in 1998.")
        self.assertIn("The archive opened in 1998.", prompt_seen["text"])
        self.assertIn(source_text, prompt_seen["text"])
        self.assertEqual(
            result,
            {
                "status": "Supported",
                "reasoning": "The source gives the opening year.",
                "quotes": [source_text],
                "sources": [{"source": "archive.pdf", "page": 3}],
            },
        )

    def test_verify_claim_rejects_nonverbatim_quotes(self):
        self.vector_store.as_retriever.return_value.invoke.return_value = [
            Document(page_content="The archive opened in 1998.")
        ]
        with (
            patch("app.core.rag.get_user_filter", return_value={"user_id": "user-123"}),
            patch(
                "app.core.rag.ChatGroq",
                return_value=RunnableLambda(
                    lambda _: json.dumps(
                        {
                            "status": "Supported",
                            "reasoning": "The source gives the opening year.",
                            "quotes": ["This quote does not appear in the evidence."],
                        }
                    )
                ),
            ),
        ):
            result = rag.verify_claim("The archive opened in 1998.", "user-123")

        self.assertEqual(result["status"], "Not Enough Info")
        self.assertIn("could not be matched exactly", result["reasoning"])
        self.assertEqual(result["quotes"], [])

    def test_followup_uses_conversation_buffer_memory(self):
        observed_messages = []
        chat_history = [
            {"role": "user", "content": "Verify the archive opening year."},
            {
                "role": "assistant",
                "content": (
                    'Status: Supported. Evidence quote: "The archive opened in 1998."'
                ),
            },
        ]

        def fake_llm(prompt_value):
            observed_messages.extend(prompt_value.to_messages())
            return "The evidence says it opened in 1998."

        with patch(
            "app.core.rag.ChatGroq",
            return_value=RunnableLambda(fake_llm),
        ):
            result = rag.answer_followup("What year?", chat_history)

        self.assertEqual(result, {"answer": "The evidence says it opened in 1998."})
        self.assertEqual(
            [message.type for message in observed_messages],
            ["system", "human", "ai", "human"],
        )
        self.assertIn("The archive opened in 1998.", observed_messages[2].content)
        self.assertEqual(observed_messages[3].content, "What year?")


if __name__ == "__main__":
    unittest.main()
