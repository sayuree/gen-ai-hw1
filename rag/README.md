# RAG — IMDB 1000 Movie Retriever

Project README for the `rag` package used by the IMDB RAG demo application.

## Main Idea

- Provide a lightweight Retrieval-Augmented-Generation (RAG) demo that indexes a local IMDB-style CSV of movies into a Weaviate collection, supports vector retrieval, and presents results in a Streamlit UI.
- The UI focuses on retrieval and presentation (posters, metadata, descriptions). Optional LLM-powered query expansion or answer generation is integrated but can be disabled.

## Concepts & Design

- Data Preparation: CSV rows are converted to document objects containing a `content` text (overview + metadata) and structured properties (title, year, genre, poster, rating, etc.).
- Embeddings: Document content is converted into dense vectors using a sentence-transformer model (local HF or serverless alternative).
- Vector Store: Vectors and properties are ingested into a Weaviate collection using self-provided vectors (HNSW index with cosine distance).
- Retrieval: User queries are optionally expanded (with a local or remote LLM) and embedded; the query vector is used to perform `near_vector` search in Weaviate.
- UI: Streamlit app shows retrieved movie cards (poster, title, single star indicator, rating, metadata, truncated description), with sidebar filters for rating and results-to-show.

## Dataset

- The demo expects a CSV similar to `imdb_top_1000.csv` containing columns like: `Series_Title`, `Released_Year`, `Poster_Link`, `Genre`, `Director`, `Overview`, `IMDB_Rating`, `Meta_score`, `Star1`...`Star4`, `Runtime`, `No_of_Votes`, `Gross`.
- The ingestion pipeline concatenates overview, genre, runtime, directors, and stars into a single `content` field for embedding.

## System Technical Details

- Python 3.10+ recommended.
- Key libraries: `weaviate-client`, `transformers`, `sentence-transformers`, `langchain-community`, `streamlit`, `pandas`, `torch`.
- Weaviate is expected to run locally (default `localhost:8080`) or be reachable via environment configuration.
- Embeddings: default `sentence-transformers/all-MiniLM-L6-v2` for speed; can be replaced with serverless HF or cloud embeddings.
- LLM (optional): local HuggingFace model wrapper or cloud chat model for query expansion and answer generation. Use `max_new_tokens` to avoid truncation warnings.
- The `fill_weaviate_from_csv` function performs batched embedding generation and batched ingestion to handle ~1000 rows efficiently.

## Requirements

- Minimum packages:
  - weaviate-client
  - transformers
  - sentence-transformers
  - langchain-community
  - streamlit
  - pandas
  - torch

## Running locally

1. Start Weaviate locally (Docker Compose or other): ensure it's reachable at `localhost:8080`.
2. Provide a CSV like `imdb_top_1000.csv` in the project root.
3. Run the Streamlit UI:

```
streamlit run rag/app.py
```

## Limitations & Known Issues

- The demo expects a local Weaviate instance; if unavailable the UI will show a no-data message.
- Embedding and model loading can be memory/CPU intensive — adjust `batch_size` and consider running on a GPU for large datasets.
- Query expansion quality depends on the chosen LLM. Expansion is optional and can be disabled if it reduces quality.
- The project uses self-provided vectors and HNSW indexing; re-creating the collection frequently may be slow.
- There are basic resource management safeguards, but long-running sessions may require reconnecting or clearing cached clients.

## Next Improvements (ideas)

- Add caching of embeddings to disk to avoid recomputation across restarts.
- Add pagination, sorting, and similarity score display in the UI.
- Add automatic poster lookup via TMDB/OMDB when poster URLs are missing.
- Add unit tests and CI for the ingestion pipeline.
