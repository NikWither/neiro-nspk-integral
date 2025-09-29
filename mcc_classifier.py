from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_FILE = Path(__file__).with_name("mcc_extended_categories.csv")
MIN_ABSOLUTE_SCORE = 0.02
MIN_BEST_SCORE = 0.12
RELATIVE_KEEP_THRESHOLD = 0.5
TOKEN_OVERLAP_WEIGHT = 0.05
TAIL_SCORE_TOLERANCE = 0.015
NOTHING_FOUND_MESSAGE = "ничего не найдено"


STOPWORDS: Set[str] = {
    'и',
    'в',
    'во',
    'не',
    'что',
    'он',
    'на',
    'я',
    'с',
    'со',
    'как',
    'а',
    'то',
    'все',
    'она',
    'так',
    'его',
    'но',
    'да',
    'ты',
    'к',
    'у',
    'же',
    'вы',
    'за',
    'бы',
    'по',
    'ее',
    'ему',
    'мне',
    'оно',
    'ли',
    'если',
    'или',
    'ни',
    'мы',
    'о',
    'под',
    'этот',
    'эта',
    'эти',
    'этой',
    'это',
    'для',
    'до',
    'из',
    'при',
    'после',
    'без',
    'про',
    'над',
    'об',
    'через',
}


# Ensure consistent stdout encoding on Windows terminals that default to cp1251/cp866.
try:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def _find_python_with_module(module: str) -> Path | None:
    candidates: List[Path] = []

    try:
        output = subprocess.check_output(["py", "-0p"], text=True)
    except Exception:
        output = ""
    for line in output.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        raw_path = parts[-1].strip('"')
        candidates.append(Path(raw_path))

    candidates.append(Path(r"C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe"))

    current = Path(sys.executable).resolve()
    seen: List[Path] = []
    unique_candidates: List[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.exists():
            continue
        seen.append(resolved)
        unique_candidates.append(resolved)

    for candidate in unique_candidates:
        if candidate == current:
            continue
        try:
            subprocess.check_call(
                [str(candidate), "-c", f"import {module}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, OSError):
            continue
        return candidate

    return None


def _ensure_module_available(module: str) -> None:
    try:
        __import__(module)
    except ModuleNotFoundError:
        fallback = _find_python_with_module(module)
        if fallback is not None:
            if fallback.resolve() == Path(sys.executable).resolve():
                raise
            print(
                f"{module} не найден в текущем интерпретаторе; перезапуск через {fallback}",
                flush=True,
            )
            os.execv(
                str(fallback),
                [str(fallback), str(Path(__file__).resolve()), *sys.argv[1:]],
            )
        raise


_ensure_module_available("sklearn")

try:
    import pymorphy3
except ModuleNotFoundError:
    pymorphy3 = None


def _make_lemmatizer():
    if pymorphy3 is None:
        return None
    try:
        return pymorphy3.MorphAnalyzer()
    except Exception:
        return None


_LEMMATIZER = _make_lemmatizer()
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def _lemmatize(token: str) -> str:
    if _LEMMATIZER is None or not token or token.isdigit():
        return token
    try:
        parsed = _LEMMATIZER.parse(token)
    except Exception:
        return token
    if not parsed:
        return token
    return parsed[0].normal_form


def _preprocess(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    tokens = _TOKEN_RE.findall(lowered)
    if not tokens:
        return ""
    normalized = (_lemmatize(token) for token in tokens)
    filtered = [
        token
        for token in normalized
        if token and token not in STOPWORDS and len(token) > 1 and not token.isdigit()
    ]
    if not filtered:
        return ""
    return " ".join(filtered)


@dataclass
class MCCResult:
    mcc: str
    category: str
    score: float
    examples: List[str]


class MCCClassifier:
    def __init__(self, data_path: Path | str = DATA_FILE) -> None:
        self.data_path = Path(data_path)
        self.vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            lowercase=False,
        )
        self._matrix = None
        self._mcc_codes: List[str] = []
        self._categories: List[str] = []
        self._goods_examples: List[List[str]] = []
        self._token_sets: List[Set[str]] = []

    def fit(self) -> "MCCClassifier":
        texts: List[str] = []
        mcc_codes: List[str] = []
        categories: List[str] = []
        goods_examples: List[List[str]] = []
        token_sets: List[Set[str]] = []

        with self.data_path.open(encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if not row:
                    continue

                mcc_cell = row[0].strip()
                if not mcc_cell or not mcc_cell[0].isdigit():
                    continue

                mcc = mcc_cell
                category = row[1].strip() if len(row) > 1 else ""

                raw_goods: List[str] = []
                seen_goods: Set[str] = set()
                for part in row[2:]:
                    cleaned = part.strip()
                    if not cleaned or cleaned in seen_goods:
                        continue
                    raw_goods.append(cleaned)
                    seen_goods.add(cleaned)

                goods_text = " ".join(raw_goods)
                combined = f"{category} {goods_text}".strip()
                processed = _preprocess(combined)
                if not processed:
                    continue

                texts.append(processed)
                mcc_codes.append(mcc)
                categories.append(category)
                goods_examples.append(raw_goods)
                token_sets.append(set(processed.split()))

        if not texts:
            raise ValueError("No usable data found in the MCC dataset.")

        self._matrix = self.vectorizer.fit_transform(texts)
        self._mcc_codes = mcc_codes
        self._categories = categories
        self._goods_examples = goods_examples
        self._token_sets = token_sets
        return self

    def predict(self, query: str, top_k: int = 1) -> List[MCCResult]:
        if self._matrix is None:
            raise RuntimeError("The classifier is not fitted. Call fit() first.")

        top_k = max(1, top_k)
        processed = _preprocess(query)
        if not processed:
            raise ValueError("Query is empty after preprocessing.")

        query_vector = self.vectorizer.transform([processed])
        base_scores = cosine_similarity(query_vector, self._matrix)[0]

        query_tokens = set(processed.split())
        scored = []
        for idx, base in enumerate(base_scores):
            overlap = len(query_tokens & self._token_sets[idx])
            adjusted = float(base)
            if overlap:
                adjusted += TOKEN_OVERLAP_WEIGHT * overlap
            scored.append((idx, adjusted, float(base), overlap))

        scored.sort(key=lambda item: item[1], reverse=True)
        if not scored:
            return []

        best_idx, best_adjusted, best_base, best_overlap = scored[0]
        if best_adjusted < MIN_BEST_SCORE or (best_base <= 0.0 and best_overlap == 0):
            return []

        qualified: List[tuple[int, float]] = []
        for idx, adjusted, base, overlap in scored:
            if adjusted < MIN_ABSOLUTE_SCORE:
                continue
            if idx != best_idx:
                if overlap == 0:
                    continue
                if adjusted < best_adjusted * RELATIVE_KEEP_THRESHOLD:
                    continue
            qualified.append((idx, adjusted))

        if not qualified:
            return []

        qualified.sort(key=lambda item: item[1], reverse=True)

        limit = max(1, top_k)
        selected_entries: List[tuple[int, float]] = qualified[:limit]

        if len(qualified) > limit:
            tail_score = selected_entries[-1][1]
            threshold = max(tail_score - TAIL_SCORE_TOLERANCE, MIN_ABSOLUTE_SCORE)
            for idx, score in qualified[limit:]:
                if score < threshold:
                    break
                selected_entries.append((idx, score))

        return [
            MCCResult(
                mcc=self._mcc_codes[idx],
                category=self._categories[idx],
                score=score,
                examples=self._goods_examples[idx],
            )
            for idx, score in selected_entries
        ]


def _format_results(results: Iterable[MCCResult]) -> str:
    materialized = list(results)
    if not materialized:
        return NOTHING_FOUND_MESSAGE
    lines = []
    for result in materialized:
        examples = ", ".join(result.examples[:5]) if result.examples else ""
        if examples:
            lines.append(
                f"MCC {result.mcc} | {result.category} | score={result.score:.3f} | примеры: {examples}"
            )
        else:
            lines.append(
                f"MCC {result.mcc} | {result.category} | score={result.score:.3f}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classify free-text into MCC categories.")
    parser.add_argument("text", nargs="*", help="Query to classify. If omitted, runs interactive mode.")
    parser.add_argument("--top-k", type=int, default=5, help="How many top matches to show (default: 5).")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_FILE,
        help="Path to MCC CSV file (default: alongside this script).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    classifier = MCCClassifier(data_path=args.data)
    classifier.fit()

    if args.text:
        query = " ".join(args.text)
        results = classifier.predict(query, top_k=max(1, args.top_k))
        print(_format_results(results))
        return

    print("Interactive mode. Type text to classify, or 'exit' to quit.")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query or query.lower() in {"exit", "quit"}:
            break
        try:
            results = classifier.predict(query, top_k=max(1, args.top_k))
        except ValueError as exc:
            print(f"Error: {exc}")
            continue
        print(_format_results(results))


if __name__ == "__main__":
    main()
