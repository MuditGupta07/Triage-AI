from pathlib import Path
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

class SupportRetriever:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.indexes: Dict[str, Optional[BM25Okapi]] = {}
        self.corpora: Dict[str, List[Dict[str, Any]]] = {}
        
        # Valid namespaces (must match directory names in data/)
        self.valid_companies = ["visa", "hackerrank", "claude"]
        
        self._build_indexes()

    def _build_indexes(self) -> None:
        """
        Crawls the data directory and builds isolated BM25 indexes for each company.
        This enforces strict Namespace Isolation.
        """
        for company in self.valid_companies:
            company_dir = self.data_dir / company
            if not company_dir.exists() or not company_dir.is_dir():
                self.corpora[company] = []
                self.indexes[company] = None
                continue
                
            corpus_docs = []
            tokenized_corpus = []
            
            for filepath in company_dir.rglob("*"):
                if filepath.is_file():
                    try:
                        content = filepath.read_text(encoding="utf-8")
                        # Basic tokenization by splitting on whitespace.
                        tokens = content.lower().split()
                        
                        corpus_docs.append({
                            "filepath": str(filepath),
                            "content": content
                        })
                        tokenized_corpus.append(tokens)
                    except UnicodeDecodeError:
                        # Skip files that aren't valid utf-8 text
                        continue
            
            if corpus_docs:
                self.corpora[company] = corpus_docs
                self.indexes[company] = BM25Okapi(tokenized_corpus)
            else:
                self.corpora[company] = []
                self.indexes[company] = None

    def retrieve(self, query: str, company: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves the top k most relevant document dicts for a given query and company.
        Strictly selects the index based on the company argument.
        If company is None or unrecognized, returns an empty list (triggering escalation).
        """
        if not company:
            return []
            
        company_lower = company.lower()
        if company_lower not in self.valid_companies:
            return []
            
        bm25_index = self.indexes.get(company_lower)
        corpus = self.corpora.get(company_lower)
        
        if not bm25_index or not corpus:
            return []
            
        tokenized_query = query.lower().split()
        
        # Get top k document dictionaries
        top_docs = bm25_index.get_top_n(tokenized_query, corpus, n=k)
        
        # Return dicts with content and filename metadata
        return [{"text": doc["content"], "metadata": {"filename": Path(doc["filepath"]).name}} for doc in top_docs]
