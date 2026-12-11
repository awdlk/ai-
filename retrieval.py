"""Small lexical retriever for the local policy corpus."""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


# 显式域名触发政策检索。排除常见地名后缀，减少把普通地理问题误送进知识库的概率。
_DOMAIN = re.compile(r"北辰(?:差旅|公司)?(?![区镇站])|\bbeichen\b", re.IGNORECASE)
_TERM = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
_STOPWORDS = {
    "and", "are", "can", "for", "how", "the", "what", "when", "which",
    "是多少", "可以", "怎么", "报销", "差旅", "政策", "补贴", "上限", "费用",
}


def _normalize(text: str) -> str:
    # 兼容全角字符和英文大小写，词表与用户问题使用同一表示。
    return unicodedata.normalize("NFKC", text).casefold()


def _features(text: str) -> set[str]:
    terms = set()
    # 中文缺少显式词界，取相邻二字、三字。英文保留长度至少为三的字母数字串。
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
        # 城市限制是先决条件。通用条款直接参与排序，城市专用条款需要查询明确提到适用城市。
        return not self.cities or any(city in words if city.isascii() else city in query for city in self.cities)

    def score(self, query: str, terms: set[str], words: set[str]) -> int:
        # 比较最匹配的检索词，避免别名写得多的条款在重复命中时被过度加分。
        best = 0
        for alias in self.aliases:
            alias_terms = _features(alias)
            common = terms & alias_terms
            if alias.isascii():
                # 英文别名按词集合匹配，允许词序变化。中文则可用整短语直接命中。
                alias_words = set(_TERM.findall(alias)) - _STOPWORDS
                if alias_words and alias_words <= words:
                    best = max(best, 8 + 3 * len(alias_words))
            elif alias in query:
                best = max(best, 8 + len(alias))

            # 词项重叠是改写问题的补充路径，至少要重合两项并覆盖该检索词一半的特征。
            if len(common) >= 2 and len(common) * 2 >= len(alias_terms):
                best = max(best, len(common))
        return best


class KnowledgeBase:
    def __init__(self, documents: list[_Document]):
        self.documents = documents

    @classmethod
    def from_file(cls, path: Path) -> "KnowledgeBase":
        # 启动时一次读入语料。清洗检索词，并校验 ID 的唯一性，使引用始终能指回具体记录。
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
            # 归档的旧制度仍占用 ID，但不会向模型提供已失效的金额或条件。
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
            # 标题也能参与检索。去重后保留原顺序，方便复现实验中的候选条款。
            terms = tuple(dict.fromkeys(_normalize(term.strip()) for term in [title, *aliases] if term.strip()))
            documents.append(_Document(doc_id, title, content, terms, tuple(_normalize(city.strip()) for city in cities)))
        return cls(documents)

    def in_domain(self, query: str) -> bool:
        return bool(_DOMAIN.search(_normalize(query)))

    def search(self, query: str, limit: int = 3) -> list[dict]:
        # 所有政策题都可能带域名，把它从查询移除，防止因此提高无关条款的匹配分。
        normalized = _DOMAIN.sub(" ", _normalize(query))
        terms = _features(normalized)
        words = {word for word in _TERM.findall(normalized) if word.isascii()}
        ranked = [(document.score(normalized, terms, words), document)
                  for document in self.documents if document.covers(normalized, words)]
        # 同分时按 ID 排序，保证重复运行候选顺序一致。零分不进入模型上下文。
        ranked.sort(key=lambda item: (-item[0], item[1].id))
        return [
            {"id": document.id, "title": document.title, "content": document.content, "score": score}
            for score, document in ranked[:max(0, limit)] if score > 0
        ]
