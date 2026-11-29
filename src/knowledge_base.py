# SPDX-License-Identifier: MIT
"""Agno Knowledge + LanceDB vector/Tantivy hybrid retrieval, fail-closed evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.chunking.fixed import FixedSizeChunking
from agno.knowledge.document import Document
from agno.knowledge.embedder.base import Embedder
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.knowledge.reader.markdown_reader import MarkdownReader
from agno.vectordb.lancedb import LanceDb, SearchType

ROOT = Path(__file__).resolve().parents[1]
MANUAL_DIR = ROOT / 'docs' / 'manuals'
load_dotenv(ROOT / '.env')
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
CODE_RE = re.compile(r'(?<![A-Za-z0-9])Err[-－–— ]?([0-9]{2,})(?![A-Za-z0-9])', re.I)
REFUSAL = '手册未收录该故障码或未检索到可靠证据，无法提供可靠维修步骤，请联系厂商售后。'


class ManualChunking(FixedSizeChunking):
    """Explicit public chunk_overlap name; Agno calls the same argument `overlap`."""
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80):
        super().__init__(chunk_size=chunk_size, overlap=chunk_overlap)
        self.chunk_overlap = chunk_overlap

    def clean_text(self, text: str) -> str:
        # Agno's default collapses all newlines, destroying Markdown table rows.
        return re.sub(r'[ \t]+', ' ', text.replace('\r\n', '\n')).strip()


@dataclass
class DiagnosticHashEmbedder(Embedder):
    """Offline deterministic lexical vectors. NOT a semantic embedding model.

    Exercises the real LanceDB vector+Tantivy code path without paid APIs/downloads.
    Results must not be presented as production semantic-retrieval performance.
    """
    dimensions: int = 384

    def get_embedding(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r'[a-z0-9]+|[一-鿿]', text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], 'little') % self.dimensions
            vector[index] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def get_embedding_and_usage(self, text: str):
        return self.get_embedding(text), None

    async def async_get_embedding(self, text: str):
        return self.get_embedding(text)

    async def async_get_embedding_and_usage(self, text: str):
        return self.get_embedding_and_usage(text)


def error_codes(query: str) -> list[str]:
    return list(dict.fromkeys('Err-' + match for match in CODE_RE.findall(query)))


def build_knowledge(*, offline: bool = False, uri: str | Path | None = None,
                    search_type: SearchType = SearchType.hybrid,
                    chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> Knowledge:
    if offline:
        embedder = DiagnosticHashEmbedder()
        profile = 'diagnostic-hash-384'
    else:
        if os.getenv('EMBEDDING_PROVIDER', 'openai') != 'openai':
            raise ValueError('当前语义嵌入实现支持 OpenAI-compatible API；离线诊断请用 --offline')
        key = os.getenv('EMBEDDING_API_KEY')
        if not key:
            raise ValueError('请配置独立的 EMBEDDING_API_KEY；DeepSeek chat key 不能代替 embedding key')
        model = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')
        dimensions = int(os.getenv('EMBEDDING_DIMENSIONS', '1536'))
        embedder = OpenAIEmbedder(id=model, dimensions=dimensions, api_key=key,
                                  base_url=os.getenv('EMBEDDING_BASE_URL', 'https://api.openai.com/v1'))
        profile = f'{model}:{dimensions}:{os.getenv("EMBEDDING_BASE_URL", "https://api.openai.com/v1")}'
    db_uri = Path(uri or os.getenv('LANCEDB_URI', './tmp/lancedb'))
    if not db_uri.is_absolute():
        db_uri = ROOT / db_uri
    # Version the index by model, chunk config AND corpus hash; never reuse stale/mixed vectors.
    digest = hashlib.sha256(f'markdown-newlines-v1:{profile}:{chunk_size}:{chunk_overlap}'.encode())
    paths = sorted(MANUAL_DIR.glob('*.md'))
    if not paths:
        raise FileNotFoundError(f'No Markdown manuals in {MANUAL_DIR}')
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    db = LanceDb(uri=str(db_uri), table_name='manuals_' + digest.hexdigest()[:16],
                 search_type=search_type, embedder=embedder, use_tantivy=True)
    knowledge = Knowledge(name='智能家居设备手册', vector_db=db, max_results=5)
    reader = MarkdownReader(chunking_strategy=ManualChunking(chunk_size=chunk_size,
                                                            chunk_overlap=chunk_overlap))
    documents = []
    for path in paths:
        chunks = reader.read(path)
        if not chunks:
            raise RuntimeError(f'Unable to read {path}')
        for index, doc in enumerate(chunks):
            doc.id = hashlib.sha256(f'{path.name}:{index}:{doc.content}'.encode()).hexdigest()
            doc.meta_data.update({'source': path.name, 'chunk_size_config': chunk_size,
                                  'chunk_overlap_config': chunk_overlap})
        documents.extend(chunks)
    # Direct insert preserves deterministic chunk ids and makes ingestion failures visible.
    if db.table.count_rows() == 0:
        db.insert(content_hash=digest.hexdigest(), documents=documents)
    if db.table.count_rows() != len(documents):
        raise RuntimeError('索引条目不完整，请删除对应 tmp 索引后重建')
    return knowledge


def retrieve(knowledge: Knowledge, query: str, limit: int = 5) -> list[Document]:
    # Call vector_db directly: Knowledge.search in Agno 2.2 catches backend errors as [].
    # Evaluation must report backend failures instead of accidentally treating them as refusals.
    return knowledge.vector_db.search(query=query, limit=limit)


def fault_evidence(knowledge: Knowledge, query: str) -> dict:
    """Exact code + exact model + complete retrieved table row, or refuse."""
    codes = error_codes(query)
    if not codes:
        return {'refused': True, 'answer': '请提供明确的故障码与设备型号。', 'evidence': []}
    if any(name in query.lower() for name in ['环境传感器', '多合一', 'sensor pro', 'env_sensor', 'fresh_air_system', '新风']):
        return {'refused': True, 'answer': REFUSAL, 'evidence': []}
    if not any(name in query.lower() for name in ['x200', '空调', 'living_room_ac', 'bedroom_ac']):
        return {'refused': True, 'answer': '请先确认设备型号；未确认型号，不能套用 X200 的故障步骤。', 'evidence': []}
    evidence = []
    for code in codes:
        hits = retrieve(knowledge, f'X200 {code}', limit=5)
        matched = None
        for doc in hits:
            if doc.meta_data.get('source') != 'ac_x200_manual.md':
                continue
            # Require a full Markdown row: a truncated chunk cannot authorize advice.
            pattern = rf'^\|\s*{re.escape(code)}\s*\|\s*([^|\n]+)\|\s*([^|\n]+)\|\s*$'
            row = re.search(pattern, doc.content or '', re.M)
            if row:
                matched = {'code': code, 'meaning': row.group(1).strip(), 'steps': row.group(2).strip(),
                           'source': doc.meta_data['source'], 'chunk': doc.meta_data.get('chunk')}
                break
        if matched is None:
            return {'refused': True, 'answer': REFUSAL, 'evidence': []}
        evidence.append(matched)
    return {'refused': False, 'evidence': evidence,
            'answer': '\n'.join(f"{e['code']}：{e['meaning']}。{e['steps']} [来源：{e['source']}，切片 {e['chunk']}]"
                                 for e in evidence)}


def main():
    parser = argparse.ArgumentParser(description='Build/inspect the hybrid manual index')
    parser.add_argument('--offline', action='store_true', help='诊断哈希向量，无语义模型/API')
    parser.add_argument('--query')
    args = parser.parse_args()
    knowledge = build_knowledge(offline=args.offline)
    print('Indexed rows:', knowledge.vector_db.table.count_rows())
    if args.query:
        result = [{'source': d.meta_data, 'content': d.content} for d in retrieve(knowledge, args.query)]
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
