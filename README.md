# Document Q&A with Citations — Dense RAG

A basic Retrieval-Augmented Generation (RAG) system that answers questions from a collection of research papers and provides citations to the source passages.

## Overview

The project implements a dense-retrieval RAG pipeline:

1. Download and extract text from research-paper PDFs.
2. Split the extracted text into overlapping chunks while retaining document and page metadata.
3. Convert chunks into embeddings using `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`.
4. Store the embeddings in a FAISS index and retrieve the most relevant passages for a question.
5. Send the retrieved context to Gemini to generate an answer with source citations.

The system is instructed to answer using the retrieved context and to say when the provided documents do not contain the answer.

## Dataset

The notebook downloads five research papers from arXiv:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [Sentence-BERT](https://arxiv.org/abs/1908.10084)
- [FAISS](https://arxiv.org/abs/1702.08734)

The evaluation uses a 20-question test set with an expected answer and a gold source-document ID for each question.

## Tech Stack

- Python and Google Colab
- PyMuPDF for PDF text extraction
- Sentence Transformers for embeddings
- FAISS for dense vector search
- Gemini API (`google-genai`) for answer generation
- Pandas and NumPy for evaluation and result handling

## Run the Notebook

1. Open `Document_QA_with_Citations.ipynb` in Google Colab.
2. Install the required packages in the first notebook cell.
3. Add your Gemini API key as the `GEMINI_API_KEY` Colab secret (or provide it through the notebook's configured secure input method).
4. Run the notebook cells in order to download the papers, process the documents, build the index, and query the system.
5. Run the evaluation cells to generate the retrieval and generation evaluation files.

Do not commit API keys or other credentials to GitHub. The PDFs are downloaded by the notebook and do not need to be committed.

## Evaluation

Retrieval is evaluated on the 20-question test set using:

- **Hit@5:** whether the expected source document appears among the top five retrieved chunks.
- **MRR@5:** the reciprocal rank of the first retrieved chunk from the expected source document, averaged across questions.
- **Retrieval latency:** time taken to retrieve results for a question.

Answer quality can also be assessed using **Faithfulness** and **Answer Relevance**, scored manually on a 1–5 scale. The document-level relevance labels are a proxy: a chunk from the correct paper is counted as relevant even if it does not contain the exact answer.

## Outputs

Depending on which evaluation cells are run, the notebook produces files such as:

- `retrieval_evaluation.csv` — per-question retrieval results and metrics.
- `generation_evaluation.csv` — generated answers, retrieved context, and manual answer-quality scores.
- `chunk_size_comparison.csv` — comparison of retrieval results across tested chunk sizes.

## Limitations

- The corpus contains only five research papers, so results may not generalize to other document collections.
- Relevance is labelled at document level rather than exact passage level.
- Answer generation depends on Gemini API availability, model limits, and network access.
- Faithfulness and answer relevance scores are subjective when assigned manually.
