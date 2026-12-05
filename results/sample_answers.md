# Sample answers from the included study PDF

These are extractive answers generated from retrieved sentences. Page numbers refer to `data/sample_study_notes.pdf`.

## Q01. What is a text embedding?

A text embedding is a numerical vector that represents information from text.

**Source page(s):** 1
**Expected document support:** Yes | **System decision:** Answer

## Q02. How does cosine similarity compare two embeddings?

Cosine similarity compares the angle between two vectors.

**Source page(s):** 1
**Expected document support:** Yes | **System decision:** Answer

## Q03. Which Python library can extract text from a text-based PDF?

The Python library pypdf can read a PDF and extract text page by page.

**Source page(s):** 2
**Expected document support:** Yes | **System decision:** Answer

## Q04. Why can ordinary PDF extraction fail on a scanned PDF?

Ordinary PDF text extraction cannot read words that exist only as pixels in a scanned PDF, because the page is an image rather than selectable text.

**Source page(s):** 2
**Expected document support:** Yes | **System decision:** Answer

## Q05. Why are long documents divided into chunks?

Chunking divides a long document into smaller passages before indexing so retrieval can focus on the part of a document that is most relevant to a question.

**Source page(s):** 3
**Expected document support:** Yes | **System decision:** Answer

## Q06. What is the purpose of overlap between adjacent chunks?

The top-k setting controls how many of the highest-scoring chunks are returned for inspection or as context for an answer.

**Source page(s):** 4
**Expected document support:** Yes | **System decision:** Answer

## Q07. What does the top-k setting control in retrieval?

The top-k setting controls how many of the highest-scoring chunks are returned for inspection or as context for an answer.

**Source page(s):** 4
**Expected document support:** Yes | **System decision:** Answer

## Q08. What are the main steps in retrieval-augmented generation?

The three main steps in retrieval-augmented generation (RAG) are retrieving relevant chunks, providing those chunks as context to an answer generator, and generating an answer grounded in that context.

**Source page(s):** 5
**Expected document support:** Yes | **System decision:** Answer

## Q09. What is the population of Tokyo?

I could not find this in the document.

**Source page(s):** None
**Expected document support:** No | **System decision:** Abstain

## Q10. Which GPU model was used to train the embedding model?

I could not find this in the document.

**Source page(s):** None
**Expected document support:** No | **System decision:** Abstain
