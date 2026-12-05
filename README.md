# Skill Nexis - Week 3: Embeddings, Semantic Search & RAG

A self-contained document question-answering mini project. It extracts text from a PDF, preserves page references, creates text-vector embeddings, retrieves relevant chunks, and answers questions only when the retrieved evidence is sufficient.

## Repository contents

```text
skill-nexis-week3-submission/
├── mini_project.py
├── README.md
├── Assignment_Answers.docx
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   ├── sample_study_notes.pdf
│   ├── sample_study_notes.txt
│   └── LICENSE-CC0.txt
├── artifacts/
│   └── retrieval_index.joblib
└── results/
    ├── chunk_size_comparison.csv
    ├── retrieval_comparison.png
    ├── retrieval_evaluation.csv
    ├── retrieval_evaluation.json
    └── sample_answers.md
```

## Assignment 3: Document Retrieval Evaluation

The included `data/sample_study_notes.pdf` is an original, five-page, text-based sample document about text embeddings, PDF extraction, chunking, similarity-based retrieval, and RAG. It is included because no separate study PDF was supplied with the assignment. The text file beside it is a readable copy of the sample content.

The evaluation pipeline:

1. Extracts selectable text from each PDF page using `pypdf` and preserves the 1-based page number.
2. Splits pages into word-based chunks without crossing page boundaries. Each chunk stores its page number and word offsets.
3. Compares **80-word** and **160-word** chunks, both with **15 words of overlap**.
4. Creates TF-IDF sparse vector embeddings using word unigrams and bigrams.
5. Ranks chunks with cosine similarity and retrieves the top 3 for each question.
6. Checks whether the expected evidence appears in the retrieved passages and whether an answer or abstention is appropriate.

### Recorded evaluation

| Chunk size | Chunks created | Retrieval decision accuracy | Answerable evidence recall@3 |
|---:|---:|---:|---:|
| 80 words | 10 | 100% (10/10) | 100% (8/8) |
| 160 words | 5 | 100% (10/10) | 100% (8/8) |

The test set has eight questions answerable from the sample PDF and two questions that are intentionally outside the document. Both unsupported questions should be refused rather than guessed. Full per-question retrieval details are in `results/retrieval_evaluation.csv` and `results/retrieval_evaluation.json`.

## Mini Project 3: Chat with Your Notes

The command-line tool accepts a question about a text-based PDF. It returns the best answer sentences from the retrieved pages and prints source page numbers plus the retrieved passages and similarity scores.

Example using the included sample PDF:

```bash
python mini_project.py --question "What is RAG?"
```

Use a different PDF:

```bash
python mini_project.py --pdf path/to/your_notes.pdf --question "What is chunk overlap?"
```

Rebuild and save the sample index:

```bash
python mini_project.py --build-index
```

Run the ten-question evaluation and compare both chunk sizes again:

```bash
python mini_project.py --evaluate
```

The program also runs the included evaluation when started without arguments.

## Embedding and answer-generation notes

- **Embedding method:** The project uses scikit-learn TF-IDF vectors (word unigrams and bigrams) as sparse text embeddings. They are generated locally from the extracted document chunks and questions. They do not require a hosted embedding API or model download.
- **Similarity:** TF-IDF vectors are L2-normalized, so their dot product is cosine similarity. The score ranks candidate passages; it is not treated as proof by itself.
- **Answer generation:** The answer step is deliberately extractive. It selects the most relevant complete sentence from the original page(s) associated with the top retrieved chunks. This grounds every answer in the source PDF and avoids relying on a separate generative model that could hallucinate.
- **Insufficient evidence:** The tool returns exactly `I could not find this in the document.` when the best similarity is too low, the query-term coverage check fails, or no suitable evidence sentence is found.
- **Page references:** Each chunk retains its original PDF page number, and answers report the page(s) from which the selected sentence came.

TF-IDF is a lightweight, lexical embedding baseline rather than a neural dense sentence-embedding model. It is suitable for a small, self-contained assignment demonstration, but it can miss paraphrases that share few words. A production semantic-search system could replace the vectorizer with a dense embedding model and retain the same page-aware chunk and retrieval interface.

## Limitations

- The reader supports text-based PDFs. Image-only scanned PDFs need OCR before this tool can extract text.
- Answers are extractive sentences, not free-form responses from a generative LLM.
- The evidence threshold and query-term coverage check are simple safeguards and should be calibrated for a larger, more varied document set.
- The sample test results apply to the included five-page sample PDF, not to every possible PDF.

## Setup

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

No API key is required. The saved index and evaluation results are already included in this repository, so they do not need to be regenerated just to inspect or submit the project.
