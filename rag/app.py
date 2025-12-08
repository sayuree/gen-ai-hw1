import os
from configuration import AZURE_API_KEY, AZURE_API_VERSION, AZURE_CHAT_DEPLOYMENT, AZURE_EMBEDDING_DEPLOYMENT, AZURE_ENDPOINT, EMBEDDING_SOURCE, GITHUB_CHAT_MODEL, GITHUB_EMBEDDING_MODEL, GITHUB_ENDPOINT, GITHUB_TOKEN, GROQ_API_KEY, GROQ_CHAT_MODEL, GROQ_ENDPOINT, HF_API_TOKEN, HF_CHAT_MODEL, HF_EMBEDDING_MODEL, HF_ENDPOINT, LLM_SOURCE, LOCAL_EMBEDDING_MODEL, LOCAL_LLM_MODEL, Provider
from embeddings import LocalHuggingFaceEmbeddings, HFServerlessEmbeddings, RateLimitedRunnable, LocalHuggingFaceChatModel
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI, ChatOpenAI, OpenAIEmbeddings
import streamlit as st
import torch
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from configuration import WEAVIATE_HTTP_PORT, WEAVIATE_GRPC_PORT, COLLECTION_NAME
import weaviate

st.set_page_config(page_title="IMDB RAG Demo", layout="wide")

st.title("IMDB 100 — Query & Chat")

# Sidebar filters (rating and results to show)
with st.sidebar:
    st.header("Filters")
    min_rating, max_rating = st.slider("Rating (IMDB)", 0.0, 10.0, (0.0, 10.0), step=0.1)
    results_to_show = st.slider("Results to show", 1, 10, 6, step=1)
    st.markdown("---")
    st.markdown("Database / Connection")
    weav_host = st.text_input("Weaviate host", value=os.getenv('WEAVIATE_HOST','localhost'))
    weav_port = st.text_input("Weaviate http port", value=os.getenv('WEAVIATE_HTTP_PORT','8080'))


# Basic model loading (safe defaults)
# @st.cache_resource
# def load_chat_model():

#     try:
#         pipe = pipeline(
#             "text-generation",
#             model=os.getenv("LOCAL_LLM_MODEL", "microsoft/DialoGPT-small"),
#             max_new_tokens=200,
#             torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#             device_map="auto"
#         )
#         # set pad token to eos if missing
#         try:
#             if pipe.tokenizer.pad_token_id is None and hasattr(pipe.model.config, 'eos_token_id'):
#                 pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
#         except Exception:
#             pass
#         return HuggingFacePipeline(pipeline=pipe)
#     except Exception as e:
#         st.warning(f"Could not load local chat model: {e}")
#         class Dummy:
#             def invoke(self, input_value):
#                 # Accept either a prompt string or a dict with question/context
#                 if isinstance(input_value, dict):
#                     q = input_value.get('question') or input_value.get('prompt') or ''
#                     return f"Dummy response to: {q}"
#                 return f"Dummy response to: {str(input_value)[:200]}"
#         return Dummy()

def setupAiClients():
    print("--- 1. Setting up AI clients ---")
    try:
    # --- EMBEDDING MODEL SETUP ---
        if EMBEDDING_SOURCE == Provider.LOCAL:
            embeddings_model = LocalHuggingFaceEmbeddings(LOCAL_EMBEDDING_MODEL)
            print(f"📥 Loaded local embeddings model: {LOCAL_EMBEDDING_MODEL}")
        elif EMBEDDING_SOURCE == Provider.HF_API:
            print(f"🌐 Connecting to HF Serverless Embeddings: {HF_EMBEDDING_MODEL}")
            embeddings_model = HFServerlessEmbeddings(
                model_name=HF_EMBEDDING_MODEL,
                api_key=HF_API_TOKEN
            )
        else:  # Azure (DIAL)
            embeddings_model = AzureOpenAIEmbeddings(
                azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
                openai_api_version=AZURE_API_VERSION,
                azure_endpoint=AZURE_ENDPOINT,
                api_key=AZURE_API_KEY,
                dimensions=256  # size of embedding vectors, default is 1536
            )

    # --- CHAT MODEL SETUP ---
        print(LLM_SOURCE)
        if LLM_SOURCE == Provider.LOCAL:
            chat_model = LocalHuggingFaceChatModel(LOCAL_LLM_MODEL)
        elif LLM_SOURCE == Provider.HF_API:
            print(f"🌐 Connecting to HF Serverless Chat: {HF_CHAT_MODEL}")
            # Using standard OpenAI client but pointing to HF URL
            chat_model = ChatOpenAI(
                model=HF_CHAT_MODEL,
                openai_api_key=HF_API_TOKEN,
                openai_api_base=HF_ENDPOINT,
                temperature=0.1,
                max_tokens=1024
            )
        else:  # Azure (DIAL)
            chat_model = AzureChatOpenAI(
                azure_deployment=AZURE_CHAT_DEPLOYMENT,
                openai_api_version=AZURE_API_VERSION,
                azure_endpoint=AZURE_ENDPOINT,
                api_key=AZURE_API_KEY,
                temperature=0
            )
        print("✅ AI clients initialized.")
        return embeddings_model, chat_model

    except Exception as e:
        print(f"❌ Failed to initialize AI clients. Please check your .env file or model names. Error: {e}")
        # Stop execution if clients fail to initialize
        raise

def connect_weaviate():
    print("\n🔗 Connecting to Weaviate...")
    weaviate_client = weaviate.connect_to_local(
        host="localhost",
        port=WEAVIATE_HTTP_PORT,
        grpc_port=WEAVIATE_GRPC_PORT
    )

    if not weaviate_client.is_ready():
        print("❌ Failed to connect to Weaviate")
        exit()

    rag_collection = weaviate_client.collections.get(COLLECTION_NAME)
    print(f"✅ Connected to collection: {COLLECTION_NAME}")
    return weaviate_client, rag_collection

import csv
import pandas as pd
import weaviate
import weaviate.classes as wvc
from weaviate.util import generate_uuid5
from tqdm import tqdm
import sys

def fill_weaviate_from_csv(csv_file_path, embeddings_model=None, batch_size=10,
                          recreate_collection=False):
    """
    Fill Weaviate database with movie data from CSV file.

    Args:
        csv_file_path (str): Path to the CSV file
        embeddings_model: Embeddings model instance (from setupAiClients)
        batch_size (int): Number of documents to process in each batch
        recreate_collection (bool): Whether to recreate the collection if it exists

    Returns:
        bool: True if successful, False otherwise
    """
    
    try:
        # --- 1. Load and prepare CSV data ---
        print(f"\n--- 1. Loading CSV data from {csv_file_path} ---")

        # Read CSV file
        df = pd.read_csv(csv_file_path)
        
        # Print column information
        print(f"Found {len(df)} rows with columns: {list(df.columns)}")

        print("\n--- 3. Connecting to Weaviate ---")
        # Connect to Weaviate

        # Prepare documents data
        documents_data = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preparing data"):
            # Combine relevant fields into a comprehensive content field for embedding
            content_parts = []

            # Add overview/description
            if pd.notna(row.get('Overview', '')):
                content_parts.append(str(row['Overview']))

            # Add genre information
            if pd.notna(row.get('Genre', '')):
                content_parts.append(f"Genre: {row['Genre']}")
            
            # Add director
            if pd.notna(row.get('Director', '')):
                content_parts.append(f"Directed by: {row['Director']}")

            # Add stars/actors
            stars = []
            for i in range(1, 5):
                star_col = f'Star{i}'
                if pd.notna(row.get(star_col, '')):
                    stars.append(str(row[star_col]))
            if stars:
                content_parts.append(f"Starring: {', '.join(stars)}")

            # Add runtime
            if pd.notna(row.get('Runtime', '')):
                content_parts.append(f"Runtime: {row['Runtime']}")
            
            # Add certificate/rating
            if pd.notna(row.get('Certificate', '')):
                content_parts.append(f"Rating: {row['Certificate']}")

            # Create the content string
            content = ". ".join(content_parts)

            # Prepare document data with all columns
            doc = {
                'title': str(row['Series_Title']) if pd.notna(row.get('Series_Title', '')) else f"Movie_{idx}",
                'content': content,
                # Store all original fields as properties
                'poster': str(row['Poster_Link']) if pd.notna(row.get('Poster_Link', '')) else '',
                'year': str(row['Released_Year']) if pd.notna(row.get('Released_Year', '')) else '',
                'certificate': str(row['Certificate']) if pd.notna(row.get('Certificate', '')) else '',
                'runtime': str(row['Runtime']) if pd.notna(row.get('Runtime', '')) else '',
                'genre': str(row['Genre']) if pd.notna(row.get('Genre', '')) else '',
                'imdb_rating': str(row['IMDB_Rating']) if pd.notna(row.get('IMDB_Rating', '')) else '',
                'overview': str(row['Overview']) if pd.notna(row.get('Overview', '')) else '',
                'meta_score': str(row['Meta_score']) if pd.notna(row.get('Meta_score', '')) else '',
                'director': str(row['Director']) if pd.notna(row.get('Director', '')) else '',
                'star1': str(row['Star1']) if pd.notna(row.get('Star1', '')) else '',
                'star2': str(row['Star2']) if pd.notna(row.get('Star2', '')) else '',
                'star3': str(row['Star3']) if pd.notna(row.get('Star3', '')) else '',
                'star4': str(row['Star4']) if pd.notna(row.get('Star4', '')) else '',
                'no_of_votes': str(row['No_of_Votes']) if pd.notna(row.get('No_of_Votes', '')) else '',
                'gross': str(row['Gross']) if pd.notna(row.get('Gross', '')) else ''
            }
            documents_data.append(doc)

        print(f"✅ Prepared {len(documents_data)} documents")

        # --- 4. Generate embeddings in batches ---
        print("\n--- 4. Generating embeddings for documents (batched) ---")
        batch_size = batch_size or 50
        print(f"Using batch size: {batch_size}")
        # If no embeddings_model passed, try to initialize a local one
        if embeddings_model is None:
            try:
                print("⚠️ No embeddings model provided. Initializing local HuggingFaceEmbeddings as fallback.")
                embeddings_model = HuggingFaceEmbeddings(
                    model_name=LOCAL_EMBEDDING_MODEL if 'LOCAL_EMBEDDING_MODEL' in globals() else "sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
                print("✅ Initialized fallback HuggingFaceEmbeddings for embedding generation.")
            except Exception as e:
                print(f"⚠️ Could not initialize embeddings model: {e}")
                embeddings_model = None
        print("Generating embeddings...")
        # Compute embeddings in batches and attach to documents
        if embeddings_model is not None:
            all_contents = [d['content'] for d in documents_data]
            print(all_contents[:2])  # Debug: print first 2 contents
            all_vectors = []
            for i in range(0, len(all_contents), batch_size):
                batch_texts = all_contents[i:i+batch_size]
                try:
                    print(embeddings_model)
                    batch_vectors = embeddings_model.embed_documents(batch_texts)
                    print(f"Generated embeddings for batch {i//batch_size + 1}: {len(batch_vectors)} vectors")
                    all_vectors.extend(batch_vectors)
                except Exception as e:
                    print(f"⚠️ Embedding batch {i//batch_size + 1} failed: {e}")
                    # Fallback to embedding per-doc
                    for txt in batch_texts:
                        try:
                            v = embeddings_model.embed_query(txt)
                            all_vectors.append(v)
                        except Exception as ee:
                            print(f"Failed fallback embedding: {ee}")
                            all_vectors.append([0.0])

            # Attach vectors to documents
            for idx, doc in enumerate(documents_data):
                try:
                    doc['content_vector'] = all_vectors[idx]
                except Exception:
                    doc['content_vector'] = [0.0]
        else:
            # No embeddings model available — attach zero vectors
            for doc in documents_data:
                doc['content_vector'] = [0.0]

        # --- 4. Create or recreate Weaviate Collection ---
        print(f"\n--- 4. Setting up Weaviate collection: '{COLLECTION_NAME}' ---")

        # Delete collection if it exists and recreate is requested
        if weaviate_client.collections.exists(COLLECTION_NAME):
            if recreate_collection:
                weaviate_client.collections.delete(COLLECTION_NAME)
                print(f"Deleted existing collection '{COLLECTION_NAME}'.")
            else:
                print(f"Collection '{COLLECTION_NAME}' already exists. Skipping creation.")
                # Just get the existing collection
                rag_collection = weaviate_client.collections.get(COLLECTION_NAME)

        # Create new collection if it doesn't exist
        if not weaviate_client.collections.exists(COLLECTION_NAME):
            # Define properties for our movie data
            properties = [
                wvc.config.Property(name="title", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="content", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="poster", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="year", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="certificate", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="runtime", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="genre", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="imdb_rating", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="overview", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="meta_score", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="director", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="star1", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="star2", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="star3", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="star4", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="no_of_votes", data_type=wvc.config.DataType.TEXT),
                wvc.config.Property(name="gross", data_type=wvc.config.DataType.TEXT),
            ]
            
            # Create collection with self-provided vectors
            rag_collection = weaviate_client.collections.create(
                name=COLLECTION_NAME,
                properties=properties,
                vector_config=wvc.config.Configure.Vectors.self_provided(
                    vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                        distance_metric=wvc.config.VectorDistances.COSINE
                    )
                )
            )
            print(f"✅ Collection '{COLLECTION_NAME}' created successfully.")
        else:
            rag_collection = weaviate_client.collections.get(COLLECTION_NAME)

        # --- 5. Batch-Insert Data ---
        print(f"\n--- 5. Ingesting {len(documents_data)} documents into Weaviate ---")


        # Ingest in batches
        for i in range(0, len(documents_data), batch_size):
            batch = documents_data[i:i + batch_size]

            with rag_collection.batch.dynamic() as batcher:
                for doc in batch:
                    try:
                        batcher.add_object(
                            properties={
                                "title": doc['title'],
                                "content": doc['content'],
                                "poster": doc['poster'],
                                "year": doc['year'],
                                "certificate": doc['certificate'],
                                "runtime": doc['runtime'],
                                "genre": doc['genre'],
                                "imdb_rating": doc['imdb_rating'],
                                "overview": doc['overview'],
                                "meta_score": doc['meta_score'],
                                "director": doc['director'],
                                "star1": doc['star1'],
                                "star2": doc['star2'],
                                "star3": doc['star3'],
                                "star4": doc['star4'],
                                "no_of_votes": doc['no_of_votes'],
                                "gross": doc['gross'],
                            },
                            vector=doc['content_vector'],
                            uuid=generate_uuid5(doc['title'] + doc['year'])
                        )
                    except Exception as e:
                        print(f"❌ Failed inserting object {doc['title']}: {e}")

            print(f"Inserted batch {i//batch_size + 1}/{(len(documents_data)-1)//batch_size + 1}")
        print("🎉 Done! Successfully ingested all documents into Weaviate.")
        return True

    except Exception as e:
        print(f"❌ Ingestion failed: {e}")
        return False



# Optional: Add a Streamlit interface for the function
def streamlit_fill_db_interface():
    """Add a Streamlit interface to fill the database from CSV"""

    st.sidebar.subheader("Database Management")
    
    if st.sidebar.button("Fill Database from CSV"):
        csv_path = st.sidebar.text_input("CSV File Path", "imdb_top_1000.csv")
        
        if csv_path:
            with st.spinner("Loading data and generating embeddings..."):
                success = fill_weaviate_from_csv(
                    csv_file_path=csv_path,
                    embeddings_model=embeddings_model,  # Use the global embeddings_model
                    recreate_collection=True  # Or let user choose
                )

                if success:
                    st.sidebar.success("Database filled successfully!")
                else:
                    st.sidebar.error("Failed to fill database. Check console for errors.")

@st.cache_resource
def get_weaviate_client():
    """Return a cached Weaviate client."""
    try:
        client = weaviate.connect_to_local(
            host="localhost",
            port=WEAVIATE_HTTP_PORT,
            grpc_port=WEAVIATE_GRPC_PORT
        )
        if client.is_ready():
            return client
    except Exception as e:
        print(f"Failed to connect to Weaviate: {e}")
        return None
    return None

@st.cache_resource
def get_ai_clients():
    return setupAiClients()

embeddings_model, chat_model = get_ai_clients()

# Use cached weaviate client
weaviate_client = get_weaviate_client()
collection = None

if weaviate_client is not None:
    # Check if collection exists and has data
    try:
        if weaviate_client.collections.exists(COLLECTION_NAME):
            collection = weaviate_client.collections.get(COLLECTION_NAME)
            existing_count = len(collection)
            print(f"✅ Collection '{COLLECTION_NAME}' exists with {existing_count} documents.")
            
            # Only fill if collection is empty
            if existing_count == 0:
                print("⚠️ Collection is empty. Filling database...")
                filled = fill_weaviate_from_csv(
                    csv_file_path="imdb_top_1000.csv",
                    embeddings_model=embeddings_model,
                    recreate_collection=False
                )
                if filled:
                    collection = weaviate_client.collections.get(COLLECTION_NAME)
            else:
                print("✅ Using existing data in collection.")
        else:
            # Collection doesn't exist, create and fill it
            print(f"⚠️ Collection '{COLLECTION_NAME}' does not exist. Creating and filling...")
            filled = fill_weaviate_from_csv(
                csv_file_path="imdb_top_1000.csv",
                embeddings_model=embeddings_model,
                recreate_collection=False
            )
            if filled:
                collection = weaviate_client.collections.get(COLLECTION_NAME)
    except Exception as e:
        print(f"Error checking/filling collection: {e}")
        collection = None
else:
    print("❌ Could not connect to Weaviate.")


# Move query to main page
st.subheader("Query")
user_query = st.text_input("Ask about movies (enter query and press Search below)", placeholder="What are some mind-bending psychological thrillers similar to Inception?", value="")
run = st.button("Search")

if run and user_query:
    st.write("### Results for:", user_query)
    # 1) Expand the query using the chat model (to improve retrieval)
    try:
        expansion_prompt = (
            "You are a movie expert and search assistant. Rephrase the following movie-related query to be more descriptive "
            "and suitable for a vector database search of movie plots, descriptions, and metadata. Include relevant keywords like "
            "genres, directors, actors, themes, or time periods. Return only the rephrased query.\n\n"
            f"Original Query: '{user_query}'\n\nRephrased Query:"
        )
        expanded_query_raw = chat_model.invoke(expansion_prompt)
        print(f"Expanded Query Raw: {expanded_query_raw}")
        # Normalize the response
        if isinstance(expanded_query_raw, list) and len(expanded_query_raw) > 0:
            expanded_query = expanded_query_raw[0]
        elif isinstance(expanded_query_raw, dict):
            expanded_query = expanded_query_raw.get('generated_text') or expanded_query_raw.get('text') or str(expanded_query_raw)
        else:
            expanded_query = str(expanded_query_raw)
        expanded_query = expanded_query.strip()
        if not expanded_query:
            expanded_query = user_query
    except Exception as e:
        st.warning(f"Query expansion failed, using original query: {e}")
        expanded_query = user_query

    # 2) Embed the expanded query
    try:
        query_embedding = embeddings_model.embed_query(expanded_query)
    except Exception as e:
        st.error(f"Embedding error: {e}")
        query_embedding = None
    # 3) Search Weaviate (show loading spinner while retrieving)
    retrieved = []
    if weaviate_client and collection and query_embedding is not None:
        try:
            with st.spinner('Searching database — retrieving relevant movies...'):
                res = collection.query.near_vector(
                    near_vector=query_embedding,
                    limit=int(results_to_show),
                    return_properties=["title", "poster", "year", "genre", "imdb_rating", "content", "director", "runtime"],
                )
                # Optional progress indicator when iterating objects
                total = len(res.objects) if hasattr(res, 'objects') else 0
                progress = st.progress(0)
                for idx, obj in enumerate(res.objects):
                    retrieved.append(obj.properties)
                    if total > 0:
                        progress.progress((idx + 1) / total)
                progress.empty()
        except Exception as e:
            st.warning(f"Weaviate search failed: {e}")
    print(f"Retrieved {len(retrieved)} documents from Weaviate.")
    # Apply sidebar filters locally
    def filter_movie(m):
        try:
            rating = m.get('imdb_rating')
            if rating in (None, '', 'N/A'):
                rating_val = 0.0
            else:
                rating_val = float(rating)
            return (rating_val >= float(min_rating) and rating_val <= float(max_rating))
        except Exception:
            return False

    retrieved = [m for m in retrieved if filter_movie(m)]

    if not retrieved:
        st.info("No documents retrieved or Weaviate unavailable.")
    else:
        # Render each movie as a card with poster, stars and metadata
        for r in retrieved:
            cols = st.columns([1,2])
            with cols[0]:
                poster = r.get('poster')
                if poster:
                    st.image(poster, width=220)
                else:
                    st.write(":framed_picture: No image available")

            with cols[1]:
                title = r.get('title','Unknown')
                rating = r.get('imdb_rating')
                st.markdown(f"## {title}")

                # Show metadata on separate lines
                if rating not in (None, '', 'N/A'):
                    st.markdown(f"⭐️ **Rating:** {rating}/10")
                if r.get('year'):
                    st.markdown(f"📅 **Year:** {r.get('year')}")
                if r.get('genre'):
                    st.markdown(f"🎭 **Genre:** {r.get('genre')}")
                if r.get('director'):
                    st.markdown(f"🎬 **Director:** {r.get('director')}")
                if r.get('runtime'):
                    st.markdown(f"⏱️ **Runtime:** {r.get('runtime')}")

                desc = r.get('content') or r.get('description') or ''
                if desc:
                    st.write(desc[:800] + ("..." if len(desc) > 800 else ""))

                # Show any other available fields
                extras = {k:v for k,v in r.items() if k not in ['title','poster','poster_url','image','year','genre','imdb_rating','content','description','director','actors','runtime']}
                if extras:
                    st.markdown("**Other Info:**")
                    for k,v in extras.items():
                        st.markdown(f"- **{k}**: {v}")


st.write("\n---\nBuilt with a local HuggingFace pipeline.")