from __future__ import annotations

import pytest

from code_lens_agent.indexer.bm25_indexer import BM25Index
from code_lens_agent.models.schemas import ChunkType, CodeChunk


def _make_chunk(
    file_path: str,
    name: str,
    content: str,
    start: int = 1,
    end: int = 10,
) -> CodeChunk:
    from code_lens_agent.indexer.chunker import content_hash, count_tokens

    return CodeChunk(
        id=f"{file_path}:{start}:{end}",
        file_path=file_path,
        language="python",
        start_line=start,
        end_line=end,
        content=content,
        chunk_type=ChunkType.FUNCTION,
        name=name,
        token_count=count_tokens(content),
        content_hash=content_hash(content),
    )


@pytest.fixture
def bm25_index():
    chunks = [
        _make_chunk(
            "auth.py",
            "authenticate",
            "def authenticate(username, password):\n    # Check user credentials\n    return verify_password(password)",
        ),
        _make_chunk(
            "payment.py",
            "process_payment",
            "def process_payment(amount, card):\n    # Charge the card\n    return stripe.charge(amount)",
        ),
        _make_chunk(
            "cart.py",
            "add_to_cart",
            "def add_to_cart(user_id, product_id, quantity):\n    # Add item to shopping cart\n    cart.append(product_id)",
        ),
        _make_chunk(
            "user.py",
            "get_user_profile",
            "def get_user_profile(user_id):\n    # Retrieve user profile from database\n    return db.query(User, user_id)",
        ),
    ]
    idx = BM25Index()
    idx.build(chunks)
    return idx


def test_bm25_exact_name_search(bm25_index):
    """Searching for exact function name should return it as top result."""
    results = bm25_index.search("authenticate", top_k=4)
    assert len(results) > 0
    top_id, top_score = results[0]
    assert "auth.py" in top_id
    assert top_score > 0


def test_bm25_keyword_search(bm25_index):
    """Searching for 'payment' should return the payment chunk."""
    results = bm25_index.search("payment processing stripe", top_k=4)
    assert len(results) > 0
    top_id = results[0][0]
    assert "payment.py" in top_id


def test_bm25_no_results_for_unrelated(bm25_index):
    """Searching for something completely unrelated should return no/low results."""
    results = bm25_index.search("quantum physics electromagnetic", top_k=4)
    # All scores should be 0 or results should be empty
    for _, score in results:
        assert score == 0.0


def test_bm25_snake_case_split(bm25_index):
    """snake_case identifiers should be split for tokenization."""
    # 'get_user_profile' should match a search for 'user profile'
    results = bm25_index.search("user profile", top_k=4)
    assert len(results) > 0


def test_bm25_requires_build():
    """Searching before building should raise RuntimeError."""
    idx = BM25Index()
    with pytest.raises(RuntimeError):
        idx.search("test")
