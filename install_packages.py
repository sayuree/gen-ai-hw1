import sys
import subprocess

# Core RAG pipeline dependencies:
# - weaviate-client: connects to vector database for storing document embeddings
# - langchain: orchestrates RAG workflow (retrieval + generation)
# - langchain-openai: integrates OpenAI LLMs and embeddings into the pipeline
# - langchain-community: provides additional integrations and utilities
# - python-dotenv: loads API keys and configuration from .env file
# - pandas: processes and displays retrieved results in tabular format

# Local embedding models dependencies:
# - sentence-transformers: runs embedding models locally (alternative to OpenAI embeddings)
# - accelerate: enables GPU acceleration for faster local model inference

# HuggingFace serverless API dependencies:
# - huggingface_hub: calls HuggingFace inference API for serverless embedding generation

# Prefer install in a single command or requirements.txt to allow pip resolve dependencies better

def install_packages():
    """Install required packages programmatically"""
    
    packages = [
        "weaviate-client==4.18.3",
        "langchain==1.1.2", 
        "langchain-openai==1.1.0",
        "langchain-community==0.4.1",
        "python-dotenv==1.2.1",
        "pandas==2.2.3",
        "sentence-transformers==5.1.2",
        "accelerate==1.12.0",
        "huggingface-hub==0.36.0"
    ]
    
    # Build the command
    cmd = [sys.executable, "-m", "pip", "install"] + packages
    
    # Run the command
    print("📦 Installing required packages...")
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ Required libraries have been installed successfully!")
        
        # Show output if not quiet
        if result.stdout:
            print("Output:", result.stdout)
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Installation failed with error code: {e.returncode}")
        print("Error output:", e.stderr)
        sys.exit(1)

if __name__ == "__main__":
    install_packages()