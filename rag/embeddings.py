from huggingface_hub import InferenceClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from huggingface_hub import login
import torch
import time
import os

# --- Wrapper for Rate Limiting ---
class RateLimitedRunnable(Runnable):
    """
    Wraps a Runnable to enforce a minimum time interval between calls.
    Useful for free tier APIs with strict rate limits (RPM).
    """

    def __init__(self, runnable, min_interval_seconds):
        self.runnable = runnable
        self.min_interval = min_interval_seconds
        self.last_call_time = 0

    def invoke(self, input, config: RunnableConfig = None, **kwargs):
        elapsed = time.time() - self.last_call_time
        if elapsed < self.min_interval:
            sleep_time = self.min_interval - elapsed
            # print(f"⏳ Rate limit: sleeping for {sleep_time:.2f}s...")
            time.sleep(sleep_time)

        result = self.runnable.invoke(input, config, **kwargs)
        self.last_call_time = time.time()
        return result


# --- Wrapper class for the local Embeddings model ---
class LocalHuggingFaceEmbeddings:
    """
    This class adapts a local SentenceTransformer model
    to the LangChain interface, which expects the methods embed_documents and embed_query.
    """

    def __init__(self, model_name):
        print(f"📥 Loading local embedding model: {model_name}...")
        if not setup_huggingface_auth():
            raise Exception("Authentication failed. Cannot load Gemma.")
        try:
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        except Exception as e:
            print(f"❌ Error loading {model_name}. Falling back to 'all-MiniLM-L6-v2'.")
            print(f"Error details: {e}")

    # --- Set up authentication ---


    def embed_documents(self, texts):
        # Returns a list of lists
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, text):
        # Returns a single list
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()


# --- Wrapper class for the local LLM ---
class LocalHuggingFaceChatModel(Runnable):
    """
    A simple wrapper around the Transformers Pipeline to make it compatible
    with LangChain's 'invoke' method and the pipe '|' operator.
    """

    def __init__(self, model_name):
        print(f"📥 Loading local LLM: {model_name}...")
        if not setup_huggingface_auth():
            raise Exception("Authentication failed. Cannot load Gemma.")
        # This is the 'Automatic Transmission' setup we discussed:
        # 1. device=-1 forces CPU usage.
        # 2. torch_dtype=torch.float32 is the fastest format for CPU.
        self.pipe = pipeline(
            "text-generation",
            model=model_name,
            device=-1,  # CPU
            torch_dtype=torch.float32
        )
        print("✅ Local LLM loaded successfully.")

        import os

    def invoke(self, input_data, config: RunnableConfig = None, **kwargs):
        """
        Adapts LangChain inputs (PromptValue or Messages) to the pipeline format.
        """
        # 1. Convert LangChain input to the list-of-dicts format expected by the pipeline
        messages = []

        # Handle LangChain PromptValue (which has .to_messages())
        if hasattr(input_data, 'to_messages'):
            lc_messages = input_data.to_messages()
            for msg in lc_messages:
                # Map LangChain message types to role strings
                role = "user"
                if msg.type == "system":
                    role = "system"
                elif msg.type == "ai":
                    role = "assistant"

                # Gemma pipeline expects content as a list of dicts or string.
                messages.append({"role": role, "content": [{"type": "text", "text": msg.content}]})

        # Handle raw string input (fallback)
        elif isinstance(input_data, str):
            messages = [{"role": "user", "content": [{"type": "text", "text": input_data}]}]

        # 2. Run the pipeline ("Automatic Transmission")
        # We set max_new_tokens to limit the answer length
        outputs = self.pipe(messages, max_new_tokens=512)

        # 3. Extract the generated text
        # The pipeline returns a list of dicts. The last message is the assistant's reply.
        generated_text = outputs[0]['generated_text'][-1]['content']

        # 4. Return as an AIMessage to satisfy LangChain's StrOutputParser
        return AIMessage(content=generated_text)


class HFServerlessEmbeddings:
    """Wrapper around InferenceClient for LangChain compatibility"""

    def __init__(self, model_name, api_key):
        self.client = InferenceClient(token=api_key)
        self.model_name = model_name

    def embed_documents(self, texts):
        # Use feature_extraction
        result = self.client.feature_extraction(texts, model=self.model_name)
        return result.tolist()  # array to list

    def embed_query(self, text):
        # For single query
        result = self.client.feature_extraction([text], model=self.model_name)
        return result.tolist()[0]


def setup_huggingface_auth():
        """Set up Hugging Face authentication with multiple fallback methods"""
        hf_token = None

        token_sources = [
            os.getenv("HUGGINGFACEHUB_API_TOKEN"),
        ]

        for token in token_sources:
            if token and token.startswith("hf_"):
                hf_token = token
                break

        if not hf_token:
            print("❌ No Hugging Face token found!")
            print("Please set HF_TOKEN in your .env file or environment variables")
            print("Get token from: https://huggingface.co/settings/tokens")
            return False

        try:
            # Login to Hugging Face
            login(token=hf_token)
            print("✅ Successfully authenticated with Hugging Face")
            return True
        except Exception as e:
            print(f"❌ Authentication failed: {e}")
            return False