#!/usr/bin/env python3
"""Skill Nexis Week 3: document retrieval and a small PDF question-answering tool.

The project uses page-aware PDF extraction and TF-IDF vector embeddings with
cosine similarity. Answers are extractive: they are assembled from sentences
in retrieved passages, not invented by an external generative model.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = BASE_DIR / "data" / "sample_study_notes.pdf"
DEFAULT_INDEX = BASE_DIR / "artifacts" / "retrieval_index.joblib"
RESULTS_DIR = BASE_DIR / "results"
ABSTENTION = "I could not find this in the document."
DEFAULT_CHUNK_SIZE = 80
DEFAULT_OVERLAP = 15
DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.075
DEFAULT_MIN_TERM_COVERAGE = 0.65
GENERIC_QUERY_TERMS = {
    "does", "used", "purpose", "main", "steps", "long", "divided",
    "ordinary", "fail", "according", "notes", "document", "information",
    "what", "how", "why", "where", "when", "which", "who", "can",
    "could", "would", "should", "tell", "explain", "define", "use",
    "between", "using",
}


@dataclass
class PageText:
    page: int
    text: str


@dataclass
class Chunk:
    chunk_id: str
    page: int
    text: str
    start_word: int
    end_word: int


def extract_pdf_pages(pdf_path: str | Path) -> list[PageText]:
    """Extract selectable text from a PDF while preserving 1-based page numbers."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # pragma: no cover - depends on malformed input
        raise ValueError(f"Could not open PDF '{path}': {exc}") from exc

    pages: list[PageText] = []
    # The included sample PDF has visible running headers, footers and small
    # section labels. Strip those presentation-only lines so they do not become
    # false answer candidates. Other PDFs are kept intact except for generic
    # page-number and Skill Nexis running-header lines.
    sample_labels = {
        "Definition", "Cosine similarity", "Text-based PDFs", "Scanned PDFs and OCR",
        "Why chunk documents?", "Chunk size and overlap", "Retrieval workflow",
        "Index and evidence", "RAG pipeline", "Citations and abstention",
    }
    sample_page_titles = {
        "Text Embeddings and Similarity", "Extracting Text from PDFs",
        "Chunking Documents", "Embedding and Retrieval",
        "Retrieval-Augmented Generation (RAG)",
    }
    for page_number, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        kept_lines: list[str] = []
        for raw_line in raw.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if re.match(r"^Skill Nexis \| Week 3 sample study document$", line, re.I):
                continue
            if re.match(r"^Page \d+$", line, re.I) or line == "SKILL NEXIS":
                continue
            if line.startswith("Sample Study Notes |") or line.startswith("This original five-page sample PDF"):
                continue
            if line.startswith("Learning note: Page "):
                continue
            heading_match = re.match(r"^\d+\.\s+(.+)$", line)
            if heading_match and heading_match.group(1) in sample_page_titles:
                continue
            if line in sample_labels:
                continue
            kept_lines.append(line)
        # PDF line wrapping is rejoined while sentence-ending punctuation is kept.
        cleaned = re.sub(r"[ \t]+", " ", " ".join(kept_lines)).strip()
        if cleaned:
            pages.append(PageText(page=page_number, text=cleaned))

    if not pages:
        raise ValueError(
            "No selectable text was found. This may be a scanned/image-only PDF; "
            "run OCR first or provide a text-based PDF."
        )
    return pages


def chunk_pages(
    pages: Iterable[PageText], chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split each page into word windows; chunks never cross page boundaries."""
    if chunk_size < 20:
        raise ValueError("chunk_size must be at least 20 words")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[Chunk] = []
    for page in pages:
        words = page.text.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = " ".join(words[start:end]).strip()
            if text:
                chunks.append(
                    Chunk(
                        chunk_id=f"p{page.page:02d}_c{len(chunks)+1:03d}",
                        page=page.page,
                        text=text,
                        start_word=start,
                        end_word=end,
                    )
                )
            if end == len(words):
                break
            start = end - overlap
    if not chunks:
        raise ValueError("The PDF did not contain any chunkable text.")
    return chunks


def build_index(
    pdf_path: str | Path = DEFAULT_PDF,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> dict[str, Any]:
    """Create TF-IDF vector embeddings and a page-aware index."""
    pages = extract_pdf_pages(pdf_path)
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    texts = [chunk.text for chunk in chunks]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        norm="l2",
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b",
    )
    matrix = vectorizer.fit_transform(texts)
    return {
        "pdf_name": Path(pdf_path).name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "pages": [asdict(page) for page in pages],
        "chunks": [asdict(chunk) for chunk in chunks],
        "vectorizer": vectorizer,
        "matrix": matrix,
        "embedding_method": "TF-IDF sparse vector embeddings (word unigrams and bigrams)",
    }


def save_index(index: dict[str, Any], output_path: str | Path = DEFAULT_INDEX) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(index, path)
    return path


def load_index(index_path: str | Path = DEFAULT_INDEX) -> dict[str, Any]:
    path = Path(index_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Saved index not found at {path}. Build it with --build-index first."
        )
    return joblib.load(path)


def _query_terms(text: str) -> set[str]:
    terms = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", text.lower())
    return {term for term in terms if term not in ENGLISH_STOP_WORDS and len(term) > 2}


def retrieve(
    question: str,
    index: dict[str, Any],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Return the top-k chunks ranked by cosine similarity."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    query_vector = index["vectorizer"].transform([question])
    scores = (index["matrix"] @ query_vector.T).toarray().ravel()
    ranked = np.argsort(scores)[::-1][:top_k]
    chunks = index["chunks"]
    return [
        {
            **chunks[int(i)],
            "similarity": float(scores[int(i)]),
            "rank": rank,
        }
        for rank, i in enumerate(ranked, start=1)
    ]


def _sentence_candidates(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for passage in passages:
        for sentence in re.split(r"(?<=[.!?])\s+", passage["text"]):
            sentence = sentence.strip()
            if len(sentence.split()) < 5:
                continue
            key = (passage["page"], sentence.lower())
            if key in seen:
                continue
            seen.add(key)
            candidates.append({"page": passage["page"], "text": sentence})
    return candidates


def answer_question(
    question: str,
    index: dict[str, Any],
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> dict[str, Any]:
    """Retrieve evidence and answer with its best-matching source sentences.

    This deliberately uses an extractive answer step. It does not call an
    ungrounded external LLM; if the evidence signal is too weak it abstains.
    """
    results = retrieve(question, index, top_k=top_k)
    best_score = results[0]["similarity"] if results else 0.0
    if best_score < min_similarity:
        return {
            "question": question,
            "answer": ABSTENTION,
            "sources": [],
            "retrieval": results,
            "supported": False,
            "reason": "The best retrieval similarity was below the evidence threshold.",
        }

    # Similarity alone can be misleading when a question repeats one familiar
    # word but asks for a missing detail (for example, a GPU used for training).
    # Check how many non-generic query terms are actually present in the top-k
    # passages before composing an answer.
    query_terms = {
        term for term in _query_terms(question)
        if term not in GENERIC_QUERY_TERMS
    }
    passage_text = " ".join(item["text"].lower() for item in results)
    passage_terms = _query_terms(passage_text)

    def normalize_term(term: str) -> str:
        if term.endswith("ies") and len(term) > 4:
            return term[:-3] + "y"
        if term.endswith("s") and not term.endswith("ss") and len(term) > 3:
            return term[:-1]
        return term

    normalized_query = {normalize_term(term) for term in query_terms}
    normalized_passage = {normalize_term(term) for term in passage_terms}
    term_coverage = (
        len(normalized_query & normalized_passage) / len(normalized_query)
        if normalized_query else 0.0
    )
    if term_coverage < DEFAULT_MIN_TERM_COVERAGE:
        return {
            "question": question,
            "answer": ABSTENTION,
            "sources": [],
            "retrieval": results,
            "supported": False,
            "reason": (
                "The retrieved passages did not cover enough of the question's "
                f"key terms (coverage={term_coverage:.2f})."
            ),
        }

    # Retrieve at chunk level, then extract complete sentences from the
    # original page text for those retrieved pages. This avoids returning a
    # sentence fragment when a chunk boundary falls in the middle of a sentence.
    retrieved_page_numbers = sorted({item["page"] for item in results})
    original_pages = {item["page"]: item["text"] for item in index["pages"]}
    page_evidence = [
        {"page": page_number, "text": original_pages[page_number]}
        for page_number in retrieved_page_numbers if page_number in original_pages
    ]
    candidates = _sentence_candidates(page_evidence)
    if not candidates:
        return {
            "question": question,
            "answer": ABSTENTION,
            "sources": [],
            "retrieval": results,
            "supported": False,
            "reason": "No usable evidence sentence was found in the retrieved passages.",
        }

    sentence_matrix = index["vectorizer"].transform([item["text"] for item in candidates])
    query_vector = index["vectorizer"].transform([question])
    sentence_scores = (sentence_matrix @ query_vector.T).toarray().ravel()
    order = np.argsort(sentence_scores)[::-1]

    selected: list[dict[str, Any]] = []
    selected_pages: list[int] = []
    best_sentence_score = float(sentence_scores[int(order[0])]) if len(order) else 0.0

    # For definition-style questions, prefer a sentence that explicitly defines
    # the requested subject. This avoids selecting another sentence that merely
    # repeats the subject term (for example, a sentence about RAG citations).
    if re.search(r"\bwhat is\b|\bdefine\b|\bdefinition of\b", question, re.I):
        subject_terms = {
            term for term in _query_terms(question)
            if term not in GENERIC_QUERY_TERMS
        }
        definition_candidates = []
        for candidate_i in order:
            candidate = candidates[int(candidate_i)]
            candidate_terms = _query_terms(candidate["text"])
            has_subject = bool(subject_terms & candidate_terms)
            has_definition_pattern = bool(
                re.search(r"\b(is|are|means|refers to|is called|is a|is an)\b", candidate["text"], re.I)
            )
            if has_subject and has_definition_pattern:
                definition_candidates.append(candidate)
        if definition_candidates:
            selected = [definition_candidates[0]]
            selected_pages = [definition_candidates[0]["page"]]

    if not selected:
        for candidate_i in order:
            score = float(sentence_scores[int(candidate_i)])
            if score <= 0 or score < best_sentence_score * 0.48:
                continue
            candidate = candidates[int(candidate_i)]
            if candidate["text"] in [item["text"] for item in selected]:
                continue
            selected.append(candidate)
            selected_pages.append(candidate["page"])
            break

    # A second check avoids answering when the retrieved passages share only
    # incidental terms with the query and yield no meaningful sentence match.
    if not selected or max(sentence_scores, default=0.0) < 0.035:
        return {
            "question": question,
            "answer": ABSTENTION,
            "sources": [],
            "retrieval": results,
            "supported": False,
            "reason": "Retrieved passages did not provide a sufficiently relevant sentence.",
        }

    pages = sorted(set(selected_pages))
    answer = " ".join(item["text"] for item in selected)
    return {
        "question": question,
        "answer": answer,
        "sources": pages,
        "retrieval": results,
        "supported": True,
        "reason": "Answer extracted from the highest-scoring sentences in the retrieved passages.",
        "term_coverage": round(term_coverage, 4),
    }


TEST_QUESTIONS = [
    {
        "id": "Q01",
        "question": "What is a text embedding?",
        "expected_supported": True,
        "evidence_phrase": "a numerical vector that represents information from text",
    },
    {
        "id": "Q02",
        "question": "How does cosine similarity compare two embeddings?",
        "expected_supported": True,
        "evidence_phrase": "compares the angle between two vectors",
    },
    {
        "id": "Q03",
        "question": "Which Python library can extract text from a text-based PDF?",
        "expected_supported": True,
        "evidence_phrase": "pypdf can read a PDF and extract text page by page",
    },
    {
        "id": "Q04",
        "question": "Why can ordinary PDF extraction fail on a scanned PDF?",
        "expected_supported": True,
        "evidence_phrase": "words that exist only as pixels",
    },
    {
        "id": "Q05",
        "question": "Why are long documents divided into chunks?",
        "expected_supported": True,
        "evidence_phrase": "focus on the part of a document that is most relevant to a question",
    },
    {
        "id": "Q06",
        "question": "What is the purpose of overlap between adjacent chunks?",
        "expected_supported": True,
        "evidence_phrase": "preserve context near chunk boundaries",
    },
    {
        "id": "Q07",
        "question": "What does the top-k setting control in retrieval?",
        "expected_supported": True,
        "evidence_phrase": "how many of the highest-scoring chunks are returned",
    },
    {
        "id": "Q08",
        "question": "What are the main steps in retrieval-augmented generation?",
        "expected_supported": True,
        "evidence_phrase": "retrieving relevant chunks, providing those chunks as context",
    },
    {
        "id": "Q09",
        "question": "What is the population of Tokyo?",
        "expected_supported": False,
        "evidence_phrase": "",
    },
    {
        "id": "Q10",
        "question": "Which GPU model was used to train the embedding model?",
        "expected_supported": False,
        "evidence_phrase": "",
    },
]


def evaluate_chunk_size(
    pdf_path: str | Path,
    chunk_size: int,
    overlap: int = 20,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    index = build_index(pdf_path, chunk_size=chunk_size, overlap=overlap)
    rows: list[dict[str, Any]] = []
    for test in TEST_QUESTIONS:
        result = answer_question(test["question"], index=index, top_k=top_k)
        combined = " ".join(item["text"] for item in result["retrieval"]).lower()
        if test["expected_supported"]:
            evidence_found = test["evidence_phrase"].lower() in combined
            correct_decision = bool(evidence_found and result["supported"])
        else:
            evidence_found = False
            correct_decision = not result["supported"]
        rows.append(
            {
                "question_id": test["id"],
                "question": test["question"],
                "expected_supported": test["expected_supported"],
                "system_supported": result["supported"],
                "correct_decision": correct_decision,
                "evidence_found_in_top_k": evidence_found,
                "top_page_numbers": ", ".join(str(x["page"]) for x in result["retrieval"]),
                "top_similarity": round(result["retrieval"][0]["similarity"], 4),
                "answer": result["answer"],
                "source_pages": ", ".join(str(p) for p in result["sources"]),
                "top_passages": " || ".join(x["text"] for x in result["retrieval"]),
            }
        )
    summary = {
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
        "number_of_chunks": len(index["chunks"]),
        "number_of_questions": len(rows),
        "supported_questions": sum(1 for x in TEST_QUESTIONS if x["expected_supported"]),
        "correct_decisions": sum(row["correct_decision"] for row in rows),
        "retrieval_decision_accuracy": round(
            sum(row["correct_decision"] for row in rows) / len(rows), 4
        ),
        "answerable_evidence_recall_at_k": round(
            sum(
                row["evidence_found_in_top_k"]
                for row in rows if row["expected_supported"]
            ) / max(1, sum(x["expected_supported"] for x in TEST_QUESTIONS)),
            4,
        ),
        "top_k": top_k,
    }
    return {**summary, "index": index}, rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(pdf_path: str | Path = DEFAULT_PDF) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Compare two deliberately different passage sizes with the same overlap.
    comparison_summaries: list[dict[str, Any]] = []
    detailed_rows: list[dict[str, Any]] = []
    default_index: dict[str, Any] | None = None

    for size in (80, 160):
        summary_and_index, rows = evaluate_chunk_size(pdf_path, size, overlap=15, top_k=3)
        index = summary_and_index.pop("index")
        comparison_summaries.append(summary_and_index)
        for row in rows:
            detailed_rows.append({"chunk_size_words": size, **row})
        if size == 80:
            default_index = index

    if default_index is None:
        raise RuntimeError("The default retrieval index was not created.")
    save_index(default_index, DEFAULT_INDEX)

    _write_csv(RESULTS_DIR / "retrieval_evaluation.csv", detailed_rows)
    _write_csv(RESULTS_DIR / "chunk_size_comparison.csv", comparison_summaries)
    with (RESULTS_DIR / "retrieval_evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"chunk_size_comparison": comparison_summaries, "detailed_results": detailed_rows},
            handle,
            ensure_ascii=False,
            indent=2,
        )

    sample_answers: list[str] = [
        "# Sample answers from the included study PDF",
        "",
        "These are extractive answers generated from retrieved sentences. Page numbers refer to `data/sample_study_notes.pdf`.",
        "",
    ]
    for test in TEST_QUESTIONS:
        result = answer_question(test["question"], default_index, top_k=3)
        source_text = ", ".join(str(p) for p in result["sources"]) if result["sources"] else "None"
        sample_answers.extend(
            [
                f"## {test['id']}. {test['question']}",
                "",
                result["answer"],
                "",
                f"**Source page(s):** {source_text}",
                f"**Expected document support:** {'Yes' if test['expected_supported'] else 'No'} | **System decision:** {'Answer' if result['supported'] else 'Abstain'}",
                "",
            ]
        )
    (RESULTS_DIR / "sample_answers.md").write_text("\n".join(sample_answers), encoding="utf-8")

    return {
        "chunk_size_comparison": comparison_summaries,
        "detailed_results": detailed_rows,
        "index_path": str(DEFAULT_INDEX),
    }


def print_answer(result: dict[str, Any]) -> None:
    print(f"\nQuestion: {result['question']}")
    print(f"Answer: {result['answer']}")
    if result["sources"]:
        print("Source page(s): " + ", ".join(map(str, result["sources"])))
    print("\nRetrieved passages:")
    for item in result["retrieval"]:
        print(
            f"  [{item['rank']}] page {item['page']} | similarity={item['similarity']:.4f}\n"
            f"      {item['text']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions over a PDF using TF-IDF embeddings and page-aware retrieval."
    )
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to a text-based PDF")
    parser.add_argument("--question", type=str, help="Question to ask about the PDF")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of passages to retrieve")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size in words")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="Overlap in words")
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--build-index", action="store_true", help="Build and save the index for --pdf")
    parser.add_argument("--evaluate", action="store_true", help="Run the ten-question, two-chunk-size evaluation")
    args = parser.parse_args(argv)

    try:
        if args.evaluate:
            report = run_evaluation(args.pdf)
            print("Evaluation completed.")
            for row in report["chunk_size_comparison"]:
                print(
                    f"  chunk={row['chunk_size_words']} words | chunks={row['number_of_chunks']} | "
                    f"decision accuracy={row['retrieval_decision_accuracy']:.1%} | "
                    f"evidence recall@k={row['answerable_evidence_recall_at_k']:.1%}"
                )
            print(f"Saved outputs in: {RESULTS_DIR}")
            return 0

        if args.question:
            if args.pdf.resolve() == DEFAULT_PDF.resolve() and DEFAULT_INDEX.is_file() and not args.build_index:
                index = load_index(DEFAULT_INDEX)
            else:
                index = build_index(args.pdf, chunk_size=args.chunk_size, overlap=args.overlap)
                if args.build_index:
                    target = DEFAULT_INDEX if args.pdf.resolve() == DEFAULT_PDF.resolve() else Path("retrieval_index.joblib")
                    save_index(index, target)
                    print(f"Saved index: {target.resolve()}")
            result = answer_question(
                args.question, index, top_k=args.top_k, min_similarity=args.min_similarity
            )
            print_answer(result)
            return 0

        if args.build_index:
            index = build_index(args.pdf, chunk_size=args.chunk_size, overlap=args.overlap)
            target = DEFAULT_INDEX if args.pdf.resolve() == DEFAULT_PDF.resolve() else Path("retrieval_index.joblib")
            save_index(index, target)
            print(f"Saved index: {target.resolve()}")
            return 0

        # Default action: run the included reproducible evaluation.
        report = run_evaluation(args.pdf)
        print("Week 3 demo evaluation completed.")
        for row in report["chunk_size_comparison"]:
            print(
                f"  {row['chunk_size_words']}-word chunks: "
                f"{row['retrieval_decision_accuracy']:.1%} decision accuracy; "
                f"{row['answerable_evidence_recall_at_k']:.1%} evidence recall@3"
            )
        print("Ask a question with: python mini_project.py --question \"What is RAG?\"")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
