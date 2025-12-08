import os
from enum import StrEnum, auto
from dotenv import load_dotenv

# ==========================================
# 1. Credentials from .env file 
# ==========================================

ENV_TEMPLATE = r"""
# --- SECRETS (add to .gitignore and never commit!) ---
AZURE_OPENAI_API_KEY=''
HUGGINGFACE_API_TOKEN=''
GROQ_API_KEY=''
GITHUB_MODELS_API_TOKEN=''
"""

# Create a .env file if it doesn't exist
if not os.path.exists('.env'):
    with open('.env', 'w', encoding='utf-8') as f:
        f.write(ENV_TEMPLATE)
    print("⚠️ Created a template .env file. Please fill it with your credentials and rerun cell.")


# Load environment variables from .env file
load_dotenv()

# ==========================================
# 2. OPTIONS: Model Providers & Registry
# ==========================================

class Provider(StrEnum):
    """Model providers. Used as options. """
    AZURE = "azure"    # models from Azure OpenAI or EPAM DIAL (requires an API key and funds in the account)
    LOCAL = "local"    # to use a local LLM via Hugging Face Pipeline (free, runs on CPU/GPU, here is CPU optimized)
    HF_API = "hf_api"  # HuggingFace API (requires an API key, some models are deployed on demand for free)
    GROQ = "groq"      # Groq API (Free Beta, requires GROQ_API_KEY, 30-60 RPM, 100-14.4k requestes per day)
    GITHUB = "github"  # GitHub Models (Free Tier, requires GITHUB_MODELS_API_TOKEN, 1-15 RPM, 8-150 per day)


# --- GLOBAL SWITCHES ---

# 1. EMBEDDINGS SOURCE
# Note: Groq does NOT support embeddings. If using Groq for LLM, use others for embeddings.
EMBEDDING_SOURCE = Provider.LOCAL

# 2. LLM (CHAT) SOURCE
LLM_SOURCE = Provider.LOCAL


class Models:
    """
    Registry of all available models across providers.
    Format: "Model Name/Path or Deployment Name": "tag1, tag2, type: embedding, ..."
    """
    REGISTRY = {
        # --- AZURE (DIAL) MODELS ---
        "gpt-oss-120b": "azure",  # the most pricy from this collection of five models
        "gemini-2.5-flash-lite": "azure",  # average price among 5
        "gemini-2.0-flash-lite": "azure",  # lower price among 5
        "rlab-qwq-32b": "azure", # Qwen QWQ 32B, the lowest price, reasoning, slow 
        "rlab-qwen3-32b": "azure", # Qwen 3 32B, the lowest price, non-reasoning, slow
        "text-embedding-3-small-1": "azure, type: embedding",  # the cheapest from the provider

        # --- HUGGING FACE API ---
        # Note: Qwen2.5-72B is currently the best free model on HF (by the opinion of AI that is 1-year-old).
        # If "Qwen/Qwen3..." is not available, switch to "Qwen/Qwen2.5-72B-Instruct"
        "Qwen/Qwen2.5-72B-Instruct": "hf_api",
        # Standard HF embedding model, 384 dimensions, use locally if Gemma doesn't work
        "sentence-transformers/all-MiniLM-L6-v2": "hf_api, local, type: embedding",

        # --- GROQ API ---
        # Note: Groq does NOT provide embedding models.
        "groq/compound": "groq",
        "groq/compound-mini": "groq",
        "llama-3.1-70b-versatile": "groq",
        "llama-3.1-8b-instant": "groq",
        "openai/gpt-oss-120b": "groq",
        "openai/gpt-oss-20b": "groq",
        "qwen/qwen3-32b": "groq",  # 60 RPM, other 30 RPM

        # --- GITHUB MODELS ---
        "gpt-4o-mini": "github",  # "Lite" plan, 15 RPM / 150 RPD
        "text-embedding-3-small": "github, type: embedding",  # "Lite" plan

        # --- LOCAL MODELS ---
        # If you have access to Gemma (you logged in via huggingface-cli with HF API token and accepted Gemma licenses)
        "google/embeddinggemma-300m": "local, type: embedding",  #  (768 dimensions)
        "google/gemma-3-1b-it": "local",
    }

    @classmethod
    def get(cls, selector, *required_tags):
        """
        Selects model by Index (int) or Substring (str).
        Validates presence of all required tags (strings or Provider enums).
        """
        for i, (name, tags_str) in enumerate(cls.REGISTRY.items()):
            # Check 1: Selector match (Index or Substring)
            is_match = (isinstance(selector, int) and i == selector) or \
                       (isinstance(selector, str) and selector in name)

            if is_match:
                # Check 2: Validate all required tags exist in the model's tag string
                # StrEnum automatically converts to string here
                if all(str(tag) in tags_str for tag in required_tags):
                    return name

        raise StopIteration(f"Model not found or tags mismatch for: {selector}")

# ==========================================
# 3. CONFIGURATION
# ==========================================

# --- AZURE CONFIG ---
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = 'https://ai-proxy.lab.epam.com'
AZURE_API_VERSION = '2025-03-01-preview'

# Get full name or path or deployment name of the model
AZURE_CHAT_DEPLOYMENT = Models.get(2, Provider.AZURE) 
AZURE_EMBEDDING_DEPLOYMENT = Models.get("text-embedding-3-small-1", Provider.AZURE, "type: embedding")

# --- HUGGING FACE CONFIG ---
HF_API_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")
HF_CHAT_MODEL = Models.get("Qwen2.5-72B-Instruct", Provider.HF_API)
HF_EMBEDDING_MODEL = Models.get("all-MiniLM", Provider.HF_API, "type: embedding")
HF_ENDPOINT = "https://router.huggingface.co/v1"

# --- GROQ CONFIG ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_CHAT_MODEL = Models.get("groq/compound-mini", Provider.GROQ)
GROQ_ENDPOINT = "https://api.groq.com/openai/v1"

# --- GITHUB MODELS CONFIG ---
GITHUB_TOKEN = os.getenv("GITHUB_MODELS_API_TOKEN")
GITHUB_CHAT_MODEL = Models.get("gpt-4o-mini", Provider.GITHUB)
GITHUB_EMBEDDING_MODEL = Models.get("text-embedding-3-small", Provider.GITHUB, "type: embedding")
GITHUB_ENDPOINT = "https://models.inference.ai.azure.com"

# --- LOCAL MODELS CONFIG ---
LOCAL_LLM_MODEL = Models.get("gemma-3-1b", Provider.LOCAL)
LOCAL_EMBEDDING_MODEL = Models.get("embeddinggemma", Provider.LOCAL, "type: embedding")

# --- VECTOR DATABASE CONFIGURATION: WEAVIATE ---
WEAVIATE_CONTAINER_NAME = "simple-rag-weaviate"
WEAVIATE_IMAGE = "semitechnologies/weaviate:1.33.7"
WEAVIATE_HTTP_PORT = 8080
WEAVIATE_GRPC_PORT = 50051
COLLECTION_NAME = "IMDB_Movies"

print(f"✅ Configuration loaded.\n   Embeddings: {EMBEDDING_SOURCE}\n   LLM: {LLM_SOURCE}")



