import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Sequence, Tuple


CODE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[A-Za-z][A-Za-z0-9Xx×＊*□\-\s_/+.]{1,}[A-Za-z0-9＊*□]"
    r"(?![A-Za-z0-9])"
)

# A looser scanner is used only at query time. Candidates from this pattern
# must still match a series learned from document context, so normal English
# words are not automatically treated as product codes.
QUERY_CODE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[A-Za-z][A-Za-z0-9Xx×＊*□\-_/+.]{1,63}"
    r"(?![A-Za-z0-9])"
)

# Pure-letter series such as SAI/SAIJ cannot pass the normal full-code filter.
# Learn them only from explicit document contexts instead of relaxing the
# filter globally and indexing arbitrary English words.
SERIES_CONTEXT_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9])`?([A-Za-z][A-Za-z0-9-]{1,15})`?\s*系列", re.IGNORECASE),
    re.compile(
        r"(?:系列|型号|机种|类型|代号)\s*[：:=]\s*[`'\"“]?([A-Za-z][A-Za-z0-9-]{1,15})",
        re.IGNORECASE,
    ),
)

SERIES_SECTION_PATTERN = re.compile(
    r"(?:产品系列|型号系列|系列代号|规格代号|规格代码|产品型号|机种代号|product\s+series|model\s+series)"
    r"[^\n]*\n(?P<body>.*?)(?=\n#{1,6}\s|\Z)",
    re.IGNORECASE | re.DOTALL,
)

SERIES_SECTION_ENTRY_PATTERN = re.compile(
    r"^\s*[-*]\s+`?([A-Za-z][A-Za-z0-9-]{1,15})`?\s*[：:]",
    re.IGNORECASE | re.MULTILINE,
)

SERIES_METADATA_FIELDS = (
    "title",
    "section",
    "series",
    "product_name",
    "product_type",
)


class StructuredCodeIndex:
    """
    Lightweight structured-code recall index for industrial product codes.

    It does not enumerate possible codes. It indexes only code-like strings and
    series fragments already present in the page texts.
    """

    def __init__(self, docs: Sequence[Any]):
        self.docs = list(docs)
        self.exact_index: Dict[str, List[int]] = defaultdict(list)
        self.series_index: Dict[str, List[int]] = defaultdict(list)
        self.token_index: Dict[str, List[int]] = defaultdict(list)
        self.known_series = set()
        self.series_parents: Dict[str, set] = defaultdict(set)
        self._known_series_lengths: List[int] = []
        self._build()

    @staticmethod
    def normalize_code(text: str) -> str:
        value = str(text).upper()
        value = value.replace("×", "X").replace("＊", "*")
        return re.sub(r"[^A-Z0-9*□]", "", value)

    @staticmethod
    def extract_code_candidates(text: str) -> List[str]:
        candidates = []
        seen = set()
        for match in CODE_PATTERN.finditer(str(text)):
            raw = match.group(0).strip(" -_/+.\n\t")
            if len(raw) > 80:
                continue
            normalized = StructuredCodeIndex.normalize_code(raw)
            if len(normalized) < 4 or len(normalized) > 64:
                continue
            if not re.search(r"[A-Z]", normalized) or not re.search(r"\d", normalized):
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            candidates.append(raw)
        return candidates

    @staticmethod
    def extract_series_candidates(text: str) -> List[str]:
        """Extract series only from explicit labels/headings in documents."""
        candidates = []
        seen = set()
        for pattern in SERIES_CONTEXT_PATTERNS:
            for match in pattern.finditer(str(text)):
                normalized = StructuredCodeIndex.normalize_code(match.group(1))
                if len(normalized) < 2 or len(normalized) > 16:
                    continue
                if not re.search(r"[A-Z]", normalized):
                    continue
                if normalized in seen:
                    continue
                seen.add(normalized)
                candidates.append(normalized)

        # Generated rule pages often list child series as options under a
        # dedicated “产品系列” field. Limit option extraction to that section;
        # otherwise cylinder diameters, seal codes and mounting options would
        # all be mistaken for series.
        for section in SERIES_SECTION_PATTERN.finditer(str(text)):
            for match in SERIES_SECTION_ENTRY_PATTERN.finditer(section.group("body")):
                normalized = StructuredCodeIndex.normalize_code(match.group(1))
                if len(normalized) < 2 or len(normalized) > 16:
                    continue
                if normalized in seen:
                    continue
                seen.add(normalized)
                candidates.append(normalized)
        return candidates

    @staticmethod
    def series_keys(normalized_code: str) -> List[str]:
        keys = []
        match = re.match(r"^([A-Z]+)(\d*)([A-Z]?)", normalized_code)
        if not match:
            return keys

        prefix, digits, suffix = match.groups()
        if len(prefix) >= 2:
            keys.append(prefix)

        # Short prefixes commonly encode the product family with the first
        # numeric block, e.g. ETH22, GTH8S, S250Y. Long prefixes such as FFPS
        # usually should not absorb later option numbers like 17/21.
        if digits and len(prefix) <= 3:
            prefix_digits = f"{prefix}{digits[:3]}"
            if prefix_digits not in keys:
                keys.append(prefix_digits)
            if suffix:
                prefix_digits_suffix = f"{prefix_digits}{suffix}"
                if prefix_digits_suffix not in keys:
                    keys.append(prefix_digits_suffix)
        return keys

    @staticmethod
    def token_keys(normalized_code: str) -> List[str]:
        tokens = re.findall(r"[A-Z]+\d+[A-Z]*|\d+[A-Z]+|[A-Z]{2,}\d*", normalized_code)
        result = []
        for token in tokens:
            if len(token) < 3:
                continue
            if token.isdigit():
                continue
            if token not in result:
                result.append(token)
        return result

    @staticmethod
    def numeric_keys(normalized_code: str) -> List[str]:
        result = []
        for token in re.findall(r"\d+", normalized_code):
            if len(token) < 2:
                continue
            if token not in result:
                result.append(token)
        return result

    def matching_known_series(self, normalized_code: str) -> List[str]:
        """Return the most specific learned series followed by known parents."""
        value = self.normalize_code(normalized_code)
        most_specific = ""
        for length in self._known_series_lengths:
            if length > len(value):
                continue
            candidate = value[:length]
            if candidate in self.known_series:
                most_specific = candidate
                break
        if not most_specific:
            return []

        parents = set()
        pending = list(self.series_parents.get(most_specific, set()))
        while pending:
            parent = pending.pop()
            if parent in parents:
                continue
            parents.add(parent)
            pending.extend(self.series_parents.get(parent, set()))
        return [most_specific] + sorted(parents, key=lambda item: (-len(item), item))

    def extract_query_candidates(self, query: str) -> List[str]:
        """Accept normal codes plus learned pure-letter/placeholder series queries."""
        candidates = self.extract_code_candidates(query)
        seen = {self.normalize_code(candidate) for candidate in candidates}

        for match in QUERY_CODE_PATTERN.finditer(str(query)):
            raw = match.group(0).strip("-_/+.\n\t")
            normalized = self.normalize_code(raw)
            if normalized in seen or len(normalized) < 2:
                continue
            series_matches = self.matching_known_series(normalized)
            if not series_matches:
                continue

            longest_series = series_matches[0]
            remainder = normalized[len(longest_series):]
            is_exact_series = normalized == longest_series
            has_code_suffix = bool(re.search(r"\d|[X*□]", remainder))
            if not is_exact_series and not has_code_suffix:
                continue

            seen.add(normalized)
            candidates.append(raw)
        return candidates

    @staticmethod
    def doc_key(doc: Any) -> Tuple[str, str]:
        metadata = getattr(doc, "metadata", {}) or {}
        source = str(metadata.get("source", ""))
        file_index = str(metadata.get("file_index", ""))
        if source or file_index:
            return source, file_index
        return str(id(doc)), ""

    @staticmethod
    def pdf_name(doc: Any) -> str:
        metadata = getattr(doc, "metadata", {}) or {}
        source = str(metadata.get("source", ""))
        if source:
            parts = source.replace("\\", "/").split("/")
            if len(parts) >= 2:
                return parts[-2]
        for key in ("pdf_name", "file_name", "filename", "document_name", "doc_name"):
            value = metadata.get(key)
            if value:
                name = str(value).replace("\\", "/").split("/")[-1]
                return name[:-4] if name.lower().endswith(".pdf") else name
        return ""

    @staticmethod
    def clone_doc(doc: Any, extra_metadata: Dict[str, Any]) -> Any:
        metadata = dict(getattr(doc, "metadata", {}) or {})
        metadata.update(extra_metadata)
        try:
            return doc.__class__(page_content=getattr(doc, "page_content", ""), metadata=metadata)
        except Exception:
            cloned = doc
            cloned.metadata = metadata
            return cloned

    @staticmethod
    def clone_without_code_metadata(doc: Any) -> Any:
        metadata = dict(getattr(doc, "metadata", {}) or {})
        for key in ("code_index_score", "code_index_reason", "code_index_match_level"):
            metadata.pop(key, None)
        try:
            return doc.__class__(page_content=getattr(doc, "page_content", ""), metadata=metadata)
        except Exception:
            cloned = doc
            cloned.metadata = metadata
            return cloned

    def _append_unique(self, index: Dict[str, List[int]], key: str, doc_idx: int) -> None:
        values = index[key]
        if doc_idx not in values:
            values.append(doc_idx)

    @staticmethod
    def _document_series_text(doc: Any) -> str:
        metadata = getattr(doc, "metadata", {}) or {}
        values = [str(getattr(doc, "page_content", ""))]
        values.extend(str(metadata.get(field, "")) for field in SERIES_METADATA_FIELDS)
        return "\n".join(value for value in values if value)

    def _build(self) -> None:
        # Pass 1: learn series from explicit contexts. This safely captures
        # pure-letter families such as SAI/SAIJ without accepting every word.
        for doc_idx, doc in enumerate(self.docs):
            content = getattr(doc, "page_content", "")
            contextual_series = self.extract_series_candidates(self._document_series_text(doc))
            code_series = []
            for raw_code in self.extract_code_candidates(content):
                if "\n" in raw_code or "\r" in raw_code or len(raw_code) > 48:
                    continue
                code_series.extend(self.series_keys(self.normalize_code(raw_code)))
            series_values = list(dict.fromkeys(contextual_series + code_series))

            for series in series_values:
                self.known_series.add(series)
                self._append_unique(self.series_index, series, doc_idx)

            # A prefix is treated as a parent only when both series occur in
            # the same document. This learns SAIJ -> SAI and SEJ -> SE while
            # avoiding unrelated global prefix collisions.
            for child in series_values:
                for parent in series_values:
                    if child != parent and child.startswith(parent):
                        self.series_parents[child].add(parent)

        self._known_series_lengths = sorted(
            {len(series) for series in self.known_series},
            reverse=True,
        )

        # For families of at least three characters, a short extension found
        # elsewhere in the corpus is a useful child-series signal (SAI ->
        # SAIJ, BSE -> BSEJ). Two-character parents remain context-only to
        # avoid broad collisions such as arbitrary SA*/MS* prefixes.
        for child in self.known_series:
            for parent_length in (len(child) - 1, len(child) - 2):
                if parent_length < 3:
                    continue
                parent = child[:parent_length]
                if parent in self.known_series:
                    self.series_parents[child].add(parent)

        # Pass 2: preserve the existing full-code index and additionally link
        # each code to all learned series prefixes (specific series first,
        # then known parents such as SAIJ -> SAI).
        for doc_idx, doc in enumerate(self.docs):
            content = getattr(doc, "page_content", "")
            for raw_code in self.extract_code_candidates(content):
                normalized = self.normalize_code(raw_code)
                self._append_unique(self.exact_index, normalized, doc_idx)
                series_values = self.series_keys(normalized)
                series_values.extend(self.matching_known_series(normalized))
                for series in dict.fromkeys(series_values):
                    self._append_unique(self.series_index, series, doc_idx)
                for token in self.token_keys(normalized):
                    self._append_unique(self.token_index, token, doc_idx)

    def search(self, query: str, top_k: int = 20) -> List[Any]:
        query_codes = self.extract_query_candidates(query)
        if not query_codes:
            return []

        scores: Dict[int, float] = defaultdict(float)
        reasons: Dict[int, List[str]] = defaultdict(list)

        for raw_code in query_codes:
            normalized = self.normalize_code(raw_code)
            numeric_keys = self.numeric_keys(normalized)
            for doc_idx in self.exact_index.get(normalized, []):
                scores[doc_idx] += 100.0
                reasons[doc_idx].append(f"exact:{normalized}")

            known_matches = self.matching_known_series(normalized)
            if known_matches:
                most_specific = known_matches[0]
                for doc_idx in self.series_index.get(most_specific, [])[:80]:
                    scores[doc_idx] += 40.0 + self._query_overlap_boost(
                        self.docs[doc_idx],
                        most_specific,
                        numeric_keys,
                    )
                    reasons[doc_idx].append(f"series_exact:{most_specific}")
                for parent_series in known_matches[1:]:
                    for doc_idx in self.series_index.get(parent_series, [])[:80]:
                        scores[doc_idx] += 12.0 + self._query_overlap_boost(
                            self.docs[doc_idx],
                            parent_series,
                            numeric_keys,
                        )
                        reasons[doc_idx].append(f"series_parent:{parent_series}")

            legacy_series = [
                series for series in self.series_keys(normalized)
                if series not in known_matches
            ]
            for series in legacy_series:
                for doc_idx in self.series_index.get(series, [])[:80]:
                    scores[doc_idx] += 12.0 + self._query_overlap_boost(
                        self.docs[doc_idx],
                        series,
                        numeric_keys,
                    )
                    reasons[doc_idx].append(f"series:{series}")

            for token in self.token_keys(normalized):
                for doc_idx in self.token_index.get(token, [])[:40]:
                    scores[doc_idx] += 2.0
                    reasons[doc_idx].append(f"token:{token}")

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results = []
        for doc_idx, score in ranked:
            doc = self.docs[doc_idx]
            match_reasons = reasons[doc_idx][:5]
            results.append(
                self.clone_doc(
                    doc,
                    {
                        "code_index_score": score,
                        "code_index_reason": ",".join(match_reasons),
                        "code_index_match_level": (
                            "exact" if any(reason.startswith("exact:") for reason in match_reasons) else "partial"
                        ),
                    },
                )
            )
        return results

    def _query_overlap_boost(self, doc: Any, series: str, numeric_keys: Sequence[str]) -> float:
        text = self.normalize_code(self._document_series_text(doc))
        boost = 0.0
        if series and f"{series}系列" in str(self._document_series_text(doc)).upper():
            boost += 12.0
        for token in numeric_keys:
            if token in text:
                boost += 4.0
        return boost


def merge_ranked_docs(*ranked_doc_lists: Iterable[Any], top_k: int = 20) -> List[Any]:
    merged = []
    seen = set()
    for docs in ranked_doc_lists:
        for doc in docs:
            key = StructuredCodeIndex.doc_key(doc)
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
            if len(merged) >= top_k:
                return merged
    return merged
