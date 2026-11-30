"""Dependency-free data validation, prompts, and QA metrics for the case study."""

import collections
import hashlib
import json
from pathlib import Path
import re
import string


def normalize_answer(text):
    """Standard English QA normalization (lowercase, punctuation, articles, spaces)."""
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score_answer(prediction, answers):
    """Return exact match and multiset token F1, maximizing over accepted aliases."""
    prediction = normalize_answer(prediction)
    scores = []
    for answer in answers:
        answer = normalize_answer(answer)
        p, a = prediction.split(), answer.split()
        overlap = sum((collections.Counter(p) & collections.Counter(a)).values())
        f1 = 2 * overlap / (len(p) + len(a)) if p and a else float(p == a)
        scores.append((float(prediction == answer), f1))
    if not scores:
        raise ValueError("At least one reference answer is required")
    return {"em": max(x[0] for x in scores), "f1": max(x[1] for x in scores)}


def qa_prompt(question, context=None):
    """Article appears only in training and the explicitly labeled context baseline."""
    prompt = "Answer the question with only a short answer.\n\n"
    if context is not None:
        prompt += f"Article:\n{context}\n\n"
    return prompt + f"Question: {question}\nAnswer:"


def training_rows(documents):
    """One rewrite plus three original-document QA sequences per fixture document."""
    rows = []
    for document in documents:
        rows.append(
            {
                "doc_id": document["id"],
                "kind": "rewrite",
                "text": f"Article:\n{document['rewrite']}",
            }
        )
        for qa in document["train_qa"]:
            rows.append(
                {
                    "doc_id": document["id"],
                    "kind": "qa",
                    "text": qa_prompt(qa["question"], document["text"])
                    + " "
                    + qa["answer"],
                    "messages": [
                        {
                            "role": "user",
                            "content": qa_prompt(
                                qa["question"], document["text"]
                            ).removesuffix("\nAnswer:"),
                        },
                        {"role": "assistant", "content": qa["answer"]},
                    ],
                }
            )
    return rows


def _nonempty(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def load_case_data(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    documents = data.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents must be a nonempty list")
    ids, eval_ids = set(), set()
    all_train_questions = set()
    for document in documents:
        doc_id = document.get("id")
        _nonempty(doc_id, "document.id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", doc_id):
            raise ValueError("Document IDs must contain only letters, digits, _ or -")
        if doc_id in ids:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        ids.add(doc_id)
        for key in ("title", "text", "rewrite"):
            _nonempty(document.get(key), f"{doc_id}.{key}")
        train = document.get("train_qa")
        if not isinstance(train, list) or len(train) != 3:
            raise ValueError(f"{doc_id}: expected exactly three training QA pairs")
        train_questions = set()
        for qa in train:
            for key in ("question", "answer"):
                _nonempty(qa.get(key), f"{doc_id}.train_qa.{key}")
            question = normalize_answer(qa["question"])
            if question in train_questions:
                raise ValueError(f"{doc_id}: duplicate training question")
            train_questions.add(question)
            all_train_questions.add(question)
        evaluation = document.get("eval_qa")
        if not isinstance(evaluation, list) or not evaluation:
            raise ValueError(f"{doc_id}: eval_qa must be a nonempty list")
        questions = set()
        for qa in evaluation:
            for key in ("id", "question", "kind"):
                _nonempty(qa.get(key), f"{doc_id}.eval_qa.{key}")
            key = (doc_id, qa["id"])
            if key in eval_ids:
                raise ValueError(f"Duplicate evaluation ID in {doc_id}: {qa['id']}")
            eval_ids.add(key)
            answers = qa.get("answers")
            if not isinstance(answers, list) or not answers:
                raise ValueError(f"{qa['id']}: answers must be a nonempty list")
            for answer in answers:
                _nonempty(answer, f"{qa['id']}.answers")
            question = normalize_answer(qa["question"])
            if question in train_questions:
                raise ValueError(f"{doc_id}: evaluation question appears in training")
            if question in questions:
                raise ValueError(f"{doc_id}: duplicate evaluation question")
            questions.add(question)
    # An evaluation question can leak through another document's training rows.
    # Check only after collecting the entire corpus so document order cannot hide it.
    for document in documents:
        for qa in document["eval_qa"]:
            if normalize_answer(qa["question"]) in all_train_questions:
                raise ValueError(
                    f"{document['id']}: evaluation question appears in training corpus"
                )
    return data


def dataset_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_predictions(rows):
    def aggregate(group):
        n = len(group)
        return {
            "n": n,
            "em": sum(x["em"] for x in group) / n if n else None,
            "f1": sum(x["f1"] for x in group) / n if n else None,
        }

    return {
        "overall": aggregate(rows),
        **{
            label: {
                key: aggregate([row for row in rows if row[field] == key])
                for key in sorted({row[field] for row in rows})
            }
            for label, field in (("by_document", "doc_id"), ("by_kind", "kind"))
        },
    }
