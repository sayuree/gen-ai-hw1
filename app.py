import os
from configuration import WEAVIATE_GRPC_PORT, WEAVIATE_HTTP_PORT
from models import COLLECTION_NAME
import streamlit as st
import torch
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import HuggingFaceEmbeddings
from configuration import WEAVIATE_HTTP_PORT, WEAVIATE_GRPC_PORT, COLLECTION_NAME
import weaviate

st.set_page_config(page_title="IMDB RAG Demo", layout="wide")

st.title("IMDB 1000 — Query & Chat")

# Basic model loading (safe defaults)
@st.cache_resource
def load_chat_model():

    try:
        pipe = pipeline(
            "text-generation",
            model=os.getenv("LOCAL_LLM_MODEL", "microsoft/DialoGPT-small"),
            max_new_tokens=200,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        # set pad token to eos if missing
        try:
            if pipe.tokenizer.pad_token_id is None and hasattr(pipe.model.config, 'eos_token_id'):
                pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
        except Exception:
            pass
        return HuggingFacePipeline(pipeline=pipe)
    except Exception as e:
        st.warning(f"Could not load local chat model: {e}")
        class Dummy:
            def invoke(self, input_value):
                # Accept either a prompt string or a dict with question/context
                if isinstance(input_value, dict):
                    q = input_value.get('question') or input_value.get('prompt') or ''
                    return f"Dummy response to: {q}"
                return f"Dummy response to: {str(input_value)[:200]}"
        return Dummy()

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name=os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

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

chat_model = load_chat_model()
embeddings = load_embeddings()
weaviate_client, collection = connect_weaviate()

with st.sidebar:
    st.header("Filters")
    min_rating, max_rating = st.slider("Rating (IMDB)", 0.0, 10.0, (0.0, 10.0), step=0.1)
    results_to_show = st.slider("Results to show", 1, 10, 6, step=1)


# Move query to main page
st.subheader("Query")
user_query = st.text_input("Ask about movies (enter query and press Search below)", placeholder="What are some mind-bending psychological thrillers similar to Inception?", value="")
run = st.button("Search")

if run and user_query:
    st.write("### Results for:", user_query)
    # Embed query
    try:
        query_embedding = embeddings.embed_query(user_query)
    except Exception as e:
        st.error(f"Embedding error: {e}")
        query_embedding = None

    retrieved = []
    if weaviate_client and collection and query_embedding is not None:
        try:
            res = collection.query.near_vector(near_vector=query_embedding, limit=int(results_to_show), return_properties=["title","poster","year","genre","imdb_rating","content","director","runtime"])
            for obj in res.objects:
                retrieved.append(obj.properties)
        except Exception as e:
            st.warning(f"Weaviate search failed: {e}")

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
