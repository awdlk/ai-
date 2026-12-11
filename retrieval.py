"""Small lexical retriever for the local policy corpus."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


_DOMAIN = re.compile(r"北辰(?:差旅|公司)?(?![区镇站])|\bbeichen\b", re.IGNORECASE)
_TERM = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
_STOPWORDS = {
    "and", "are", "can", "for", "how", "the", "what", "when", "which",
    "是多少", "可以", "怎么", "报销", "差旅", "政策", "补贴", "上限", "费用",
}


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _features(text: str) -> set[str]:
    terms = set()
    for token in _TERM.findall(text):
        if token.isascii():
            if len(token) >= 3:
                terms.add(token)
            continue
        for size in (2, 3):
            terms.update(token[start:start + size] for start in range(len(token) - size + 1))
    return terms - _STOPWORDS


@dataclass(frozen=True)
class _Document:
    id: str
    title: str
    content: str
    aliases: tuple[str, ...]
    cities: tuple[str, ...]

    def covers(self, query: str, words: set[str]) -> bool:
        return not self.cities or any(city in words if city.isascii() else city in query for city in self.cities)

    def score(self, query: str, terms: set[str], words: set[str]) -> int:
        best = 0
        for alias in self.aliases:
            alias_terms = _features(alias)
            common = terms & alias_terms
            if alias.isascii():
                alias_words = set(_TERM.findall(alias)) - _STOPWORDS
                if alias_words and alias_words <= words:
                    best = max(best, 8 + 3 * len(alias_words))
            elif alias in query:
                best = max(best, 8 + len(alias))

            if len(common) >= 2 and len(common) * 2 >= len(alias_terms):
                best = max(best, len(common))
        return best


class KnowledgeBase:
    def __init__(self, documents: list[_Document]):
        self.documents = documents

    @classmethod
    def from_file(cls, path: Path) -> "KnowledgeBase":
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError("知识库文件应包含文档列表。")

        documents = []
        seen = set()
        for record in records:
            doc_id = record["id"]
            if not isinstance(doc_id, str) or not re.fullmatch(r"[A-Z0-9-]{1,40}", doc_id) or doc_id in seen:
                raise ValueError("知识库文档 ID 应唯一，由英文字母、数字和连字符组成。")
            seen.add(doc_id)
            if not record.get("active", True):
                continue
            title = record["title"].strip()
            content = record["content"].strip()
            aliases = record.get("aliases", [])
            if not title or not content or not isinstance(aliases, list) or not all(
                isinstance(alias, str) for alias in aliases
            ):
                raise ValueError(f"知识库文档 {doc_id} 缺少有效标题、内容或检索词。")
            cities = record.get("cities", [])
            if not isinstance(cities, list) or not all(isinstance(city, str) and city.strip() for city in cities):
                raise ValueError(f"知识库文档 {doc_id} 的适用城市需填写城市名称列表。")
            terms = tuple(dict.fromkeys(_normalize(term.strip()) for term in [title, *aliases] if term.strip()))
            documents.append(_Document(doc_id, title, content, terms, tuple(_normalize(city.strip()) for city in cities)))
        return cls(documents)

    def in_domain(self, query: str) -> bool:
        return bool(_DOMAIN.search(_normalize(query)))

    def search(self, query: str, limit: int = 3) -> list[dict]:
        normalized = _DOMAIN.sub(" ", _normalize(query))
        terms = _features(normalized)
        words = {word for word in _TERM.findall(normalized) if word.isascii()}
        ranked = [(document.score(normalized, terms, words), document)
                  for document in self.documents if document.covers(normalized, words)]
        ranked.sort(key=lambda item: (-item[0], item[1].id))
        return [
            {"id": document.id, "title": document.title, "content": document.content, "score": score}
            for score, document in ranked[:max(0, limit)] if score > 0
        ]
