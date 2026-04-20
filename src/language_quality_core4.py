#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")

# Small built-in stopword list so the script stays dependency-free.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while", "of", "to", "in",
    "on", "at", "for", "from", "with", "without", "by", "as", "is", "are", "was", "were", "be",
    "been", "being", "do", "does", "did", "have", "has", "had", "can", "could", "may", "might",
    "must", "should", "would", "will", "this", "that", "these", "those", "it", "its", "they", "them",
    "their", "there", "here", "he", "she", "his", "her", "we", "our", "you", "your", "i", "me",
    "my", "mine", "ours", "yours", "so", "thus", "therefore", "however", "moreover", "additionally",
    "also", "because", "than", "into", "about", "over", "under", "between", "through", "during",
    "after", "before", "again", "further", "once", "such", "no", "nor", "not", "only", "own", "same",
    "too", "very", "just", "any", "all", "both", "each", "few", "more", "most", "other", "some",
    "what", "which", "who", "whom", "why", "how", "up", "down", "out", "off", "above", "below"
}

DISCOURSE_STARTERS = {
    "however", "therefore", "thus", "moreover", "furthermore", "meanwhile", "instead", "additionally",
    "consequently", "nevertheless", "overall", "finally", "first", "second", "third", "next", "then",
    "for example", "for instance", "on the other hand", "in addition"
}


# -----------------------------
# Basic text helpers
# -----------------------------

def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def tokenize_words(text: str) -> List[str]:
    return WORD_RE.findall(text)


def tokenize_lower(text: str) -> List[str]:
    return [w.lower() for w in tokenize_words(text)]


def content_tokens(tokens: Sequence[str]) -> List[str]:
    return [t for t in (x.lower() for x in tokens) if t not in STOPWORDS and len(t) > 1]


def split_sentence_texts(text: str) -> List[str]:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks = re.split(r"(?<=[.!?])\s+|\n+", t)
    out: List[str] = []
    for c in chunks:
        c = normalize_ws(c)
        if c:
            out.append(c)
    return out


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


# -----------------------------
# Four core metrics
# -----------------------------

def rep3_ratio(text: str) -> float:
    toks = tokenize_lower(text)
    if len(toks) < 3:
        return 0.0
    ngrams = [tuple(toks[i:i+3]) for i in range(len(toks) - 2)]
    total = len(ngrams)
    counts: Dict[Tuple[str, str, str], int] = {}
    for g in ngrams:
        counts[g] = counts.get(g, 0) + 1
    repeated = {g for g, c in counts.items() if c > 1}
    repeated_positions = sum(counts[g] for g in repeated)
    return safe_div(float(repeated_positions), float(total))


def content_unique_ratio(text: str) -> float:
    toks = content_tokens(tokenize_words(text))
    if not toks:
        return 1.0
    return safe_div(float(len(set(toks))), float(len(toks)))


def words_per_sentence(text: str) -> float:
    words = tokenize_words(text)
    sentences = split_sentence_texts(text)
    if not words:
        return 0.0
    scount = max(1, len(sentences))
    return float(len(words)) / float(scount)


def _sentence_has_discourse_starter(sentence: str) -> bool:
    s = normalize_ws(sentence).lower()
    return any(s.startswith(marker) for marker in DISCOURSE_STARTERS)


def _sentence_overlap(a: str, b: str) -> float:
    a_set = set(content_tokens(tokenize_words(a)))
    b_set = set(content_tokens(tokenize_words(b)))
    if not a_set and not b_set:
        return 1.0
    if not a_set or not b_set:
        return 0.0
    inter = len(a_set & b_set)
    union = len(a_set | b_set)
    return safe_div(float(inter), float(union))


def coherence_break_ratio(text: str, threshold: float = 0.05) -> float:
    sentences = split_sentence_texts(text)
    if len(sentences) <= 1:
        return 0.0

    breaks = 0
    pairs = 0
    for prev_sent, next_sent in zip(sentences[:-1], sentences[1:]):
        pairs += 1
        overlap = _sentence_overlap(prev_sent, next_sent)
        # If the next sentence starts with a discourse marker, we slightly relax the break judgment.
        effective_threshold = threshold * 0.6 if _sentence_has_discourse_starter(next_sent) else threshold
        if overlap < effective_threshold:
            breaks += 1
    return safe_div(float(breaks), float(pairs))


def core_metrics(text: str, coherence_threshold: float) -> Dict[str, float]:
    return {
        "rep3_ratio": float(rep3_ratio(text)),
        "content_unique_ratio": float(content_unique_ratio(text)),
        "words_per_sentence": float(words_per_sentence(text)),
        "coherence_break_ratio": float(coherence_break_ratio(text, threshold=coherence_threshold)),
    }


# -----------------------------
# Input readers
# -----------------------------

def detect_format(path: Path, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    if suffix == ".tsv":
        return "tsv"

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("{") and s.endswith("}"):
                try:
                    json.loads(s)
                    return "jsonl"
                except Exception:
                    return "plain"
            if "\t" in s:
                return "tsv"
            if "," in s:
                return "csv"
            return "plain"
    return "plain"


def iter_jsonl_texts(path: Path, text_field: str, id_field: Optional[str], index_field: Optional[str]) -> Iterable[Tuple[Dict[str, Any], str]]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            text = obj.get(text_field, "")
            if not isinstance(text, str):
                text = str(text)
            meta: Dict[str, Any] = {"line": line_no}
            if id_field:
                meta[id_field] = obj.get(id_field, "")
            if index_field:
                meta[index_field] = obj.get(index_field, None)
            yield meta, text


def iter_delimited_texts(
    path: Path,
    delimiter: str,
    text_field: str,
    id_field: Optional[str],
    index_field: Optional[str],
) -> Iterable[Tuple[Dict[str, Any], str]]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is None:
            raise SystemExit(f"No header found in {path}")
        if text_field not in reader.fieldnames:
            raise SystemExit(f"Field '{text_field}' not found in {path}. Available fields: {reader.fieldnames}")
        for row_no, row in enumerate(reader, start=2):
            text = row.get(text_field, "")
            if text is None:
                text = ""
            meta: Dict[str, Any] = {"line": row_no}
            if id_field:
                meta[id_field] = row.get(id_field, "")
            if index_field:
                meta[index_field] = row.get(index_field, "")
            yield meta, str(text)


def iter_plain_lines(path: Path) -> Iterable[Tuple[Dict[str, Any], str]]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.rstrip("\n")
            if not text.strip():
                continue
            yield {"line": line_no}, text


# -----------------------------
# Output helpers
# -----------------------------

def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - k) + sorted_vals[hi] * (k - lo)


def summarize_numeric(rows: List[Dict[str, Any]], key: str) -> Optional[Dict[str, float]]:
    vals: List[float] = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, (int, float)) and not math.isnan(float(v)):
            vals.append(float(v))
    if not vals:
        return None
    vals.sort()
    return {
        "n": float(len(vals)),
        "mean": float(statistics.fmean(vals)),
        "median": float(statistics.median(vals)),
        "p10": float(percentile(vals, 0.10)),
        "p25": float(percentile(vals, 0.25)),
        "p75": float(percentile(vals, 0.75)),
        "p90": float(percentile(vals, 0.90)),
        "min": float(vals[0]),
        "max": float(vals[-1]),
    }


def write_csv(out_path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, None) for k in fieldnames})


def write_summary(
    out_path: Path,
    input_path: Path,
    rows: List[Dict[str, Any]],
    fmt: str,
    text_field: str,
    coherence_threshold: float,
) -> None:
    keys = [
        "rep3_ratio",
        "content_unique_ratio",
        "words_per_sentence",
        "coherence_break_ratio",
    ]
    with out_path.open("w", encoding="utf-8") as f:
        f.write("Language quality summary\n")
        f.write(f"file: {input_path}\n")
        f.write(f"rows: {len(rows)}\n")
        f.write(f"format: {fmt}\n")
        f.write(f"text_field: {text_field}\n")
        f.write(f"coherence_threshold: {coherence_threshold}\n")
        f.write("metrics: rep3_ratio, content_unique_ratio, words_per_sentence, coherence_break_ratio\n")
        for key in keys:
            summary = summarize_numeric(rows, key)
            if not summary:
                continue
            f.write(f"\n{key}:\n")
            for sk, sv in summary.items():
                if sk == "n":
                    f.write(f"  {sk}: {int(sv)}\n")
                else:
                    f.write(f"  {sk}: {sv:.6f}\n")


# -----------------------------
# Main
# -----------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compute four core language-quality metrics: rep3_ratio, content_unique_ratio, words_per_sentence, coherence_break_ratio."
    )
    ap.add_argument("input", help="Path to input file. Supports jsonl, csv, tsv, or plain text.")
    ap.add_argument("--format", choices=["jsonl", "csv", "tsv", "plain"], default=None, help="Force input format.")
    ap.add_argument("--text-field", default="prediction", help="Field/column name containing the text to score. Default: prediction")
    ap.add_argument("--id-field", default="qid", help="Field/column to carry into CSV. Use '' to disable. Default: qid")
    ap.add_argument("--index-field", default="original_index", help="Field/column to carry into CSV. Use '' to disable. Default: original_index")
    ap.add_argument("--coherence-threshold", type=float, default=0.05, help="Lower overlap threshold means fewer sentence-pair breaks. Default: 0.05")
    ap.add_argument("--out-csv", default=None, help="Output CSV path. Default: <input_dir>/language_quality_core4.csv")
    ap.add_argument("--out-summary", default=None, help="Output summary path. Default: <input_dir>/language_quality_core4_summary.txt")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Input not found: {in_path}")

    fmt = detect_format(in_path, args.format)
    out_csv = Path(args.out_csv) if args.out_csv else in_path.with_name("language_quality_core4.csv")
    out_summary = Path(args.out_summary) if args.out_summary else in_path.with_name("language_quality_core4_summary.txt")

    id_field = args.id_field if args.id_field != "" else None
    index_field = args.index_field if args.index_field != "" else None

    rows: List[Dict[str, Any]] = []
    if fmt == "jsonl":
        iterator = iter_jsonl_texts(in_path, args.text_field, id_field, index_field)
    elif fmt == "csv":
        iterator = iter_delimited_texts(in_path, ",", args.text_field, id_field, index_field)
    elif fmt == "tsv":
        iterator = iter_delimited_texts(in_path, "\t", args.text_field, id_field, index_field)
    else:
        iterator = iter_plain_lines(in_path)

    for meta, text in iterator:
        metrics = core_metrics(text, coherence_threshold=args.coherence_threshold)
        rows.append({**meta, **metrics})

    fieldnames = ["line"]
    if fmt in {"jsonl", "csv", "tsv"}:
        if id_field:
            fieldnames.append(id_field)
        if index_field:
            fieldnames.append(index_field)
    fieldnames += [
        "rep3_ratio",
        "content_unique_ratio",
        "words_per_sentence",
        "coherence_break_ratio",
    ]

    write_csv(out_csv, rows, fieldnames)
    write_summary(out_summary, in_path, rows, fmt, args.text_field, args.coherence_threshold)

    print(f"Wrote {out_csv}")
    print(f"Wrote {out_summary}")
    print(f"rows {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
