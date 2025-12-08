import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import pandas as pd
from IPython.display import display, Markdown
import weaviate
import weaviate.classes as wvc
from weaviate.util import generate_uuid5
import os
import torch
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline


# --- Configuration ---
WEAVIATE_HTTP_PORT = 8080
WEAVIATE_GRPC_PORT = 50051
COLLECTION_NAME = "IMDB_Movies"

# Re-connect to Weaviate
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

# --- Initialize Chat Model (assuming you have one set up) ---
# You'll need to initialize your chat model. Example for Azure OpenAI:
# from langchain_openai import AzureChatOpenAI
# chat_model = AzureChatOpenAI(...)

# For now, let's create a placeholder or use a local model
# Uncomment and configure based on your setup:

# Option 1: Azure OpenAI
# from langchain_openai import AzureChatOpenAI
# chat_model = AzureChatOpenAI(
#     azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
#     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
#     api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
#     azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
# )

# Option 2: Local Ollama (if you have it)
# from langchain_community.llms import Ollama
# chat_model = Ollama(model="llama2")

# Option 3: HuggingFace (for demo purposes)
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
import torch

# Load a small local model for testing
print("\n🤖 Loading chat model...")
try:
    # Use a small model that can run locally
    pipe = pipeline(
        "text-generation",
        model="microsoft/DialoGPT-small",
        max_new_tokens=200,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    # Ensure pad_token_id is set to eos_token_id to avoid padding warnings for some tokenizers
    try:
        if getattr(pipe, 'tokenizer', None) is not None and getattr(pipe, 'model', None) is not None:
            if pipe.tokenizer.pad_token_id is None and hasattr(pipe.model.config, 'eos_token_id'):
                pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
    except Exception:
        pass
    chat_model = HuggingFacePipeline(pipeline=pipe)
    print("✅ Chat model loaded (DialoGPT-small)")
except:
    print("⚠️ Could not load chat model. Using dummy responses.")
    # Create a dummy model for demonstration
    class DummyChatModel:
        def invoke(self, input_dict):
            return f"Dummy response to: {input_dict.get('question', 'unknown')}"
    chat_model = DummyChatModel()

# --- Initialize Embeddings Model ---
print("\n🔤 Loading embeddings model...")
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
print("✅ Embeddings model loaded")

# --- Define Test Questions for IMDB Movies ---
test_questions = [
    {
        "category": "Movie Recommendations",
        "question": "What are some mind-bending psychological thrillers similar to Inception?"
    },
    {
        "category": "Movie Information",
        "question": "Tell me about the highest rated Christopher Nolan movies"
    },
    {
        "category": "Genre Exploration",
        "question": "What are the best sci-fi movies from the 1980s?"
    },
    {
        "category": "Actor/Director Focus",
        "question": "Which movies starring Leonardo DiCaprio have the highest ratings?"
    },
    {
        "category": "Comparative Analysis",
        "question": "Compare epic fantasy movies like Lord of the Rings"
    },
    {
        "category": "Detailed Query",
        "question": "Find me romantic comedies from the 2000s with high ratings"
    },
    {
        "category": "Specific Request",
        "question": "What movies similar to The Shawshank Redemption would you recommend?"
    }
]

# --- Create Mappings for Movie Validation ---
# We'll create a mapping of movies to their properties for validation
print("\n📊 Creating movie validation mappings...")

# First, let's fetch some movies from the database to create our mappings
sample_movies = rag_collection.query.fetch_objects(
    limit=100,
    return_properties=["title", "genre", "director", "year", "imdb_rating"]
)

# Create mappings
movie_to_genre = {}
movie_to_director = {}
movie_to_year = {}
movie_to_rating = {}

for obj in sample_movies.objects:
    title = obj.properties['title']
    movie_to_genre[title] = obj.properties.get('genre', 'Unknown')
    movie_to_director[title] = obj.properties.get('director', 'Unknown')
    movie_to_year[title] = obj.properties.get('year', 'Unknown')
    movie_to_rating[title] = obj.properties.get('imdb_rating', 0)

print(f"✅ Created mappings for {len(movie_to_genre)} movies")

# --- Define LangChain Chains ---

# 1. Chain for Query Expansion (movie-specific)
expansion_prompt = ChatPromptTemplate.from_template(
    "You are a movie expert and search assistant. "
    "Please rephrase the following movie-related query to be more descriptive "
    "and suitable for a vector database search of movie plots, descriptions, and metadata. "
    "Include relevant keywords like genres, directors, actors, themes, or time periods. "
    "Return only the rephrased query, no additional text.\n\n"
    "Original Query: '{query}'\n\nRephrased Query:"
)
query_expansion_chain = expansion_prompt | chat_model | StrOutputParser()

# 2. Chain for Final Answer Generation (movie-focused)
generation_prompt = ChatPromptTemplate.from_template(
    "You are a movie expert assistant. "
    "Your task is to answer the user's question about movies based ONLY on the provided context. "
    "The context contains information about movies retrieved from a database. "
    "\n\nIMPORTANT RULES:\n"
    "1. ONLY use information from the provided context\n"
    "2. Do NOT add any external movie knowledge\n"
    "3. If the context doesn't contain relevant movies, say: 'No relevant movies found in the database.'\n"
    "4. Format your response as a bullet-point list with key details\n"
    "5. For each movie, include: Title, Year, Rating, and key features mentioned\n"
    "6. Organize by relevance to the query\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)
answer_generation_chain = generation_prompt | chat_model | StrOutputParser()

# 3. Chain for analyzing retrieved movies
analysis_prompt = ChatPromptTemplate.from_template(
    "Analyze these retrieved movies and rate how relevant they are to the query: '{query}'\n\n"
    "Movies:\n{movies}\n\n"
    "Provide a brief relevance analysis (1-2 sentences):"
)
analysis_chain = analysis_prompt | chat_model | StrOutputParser()

# --- Run the Experiment ---
print("\n" + "="*80)
print("🎬 IMDB MOVIE RAG EXPERIMENT")
print("="*80)

experiment_results = []

for index, item in enumerate(test_questions):
    user_query = item["question"]
    category = item["category"]
    
    print(f"\n{'='*80}")
    print(f"Processing Query {index+1}/{len(test_questions)}")
    print(f"Category: {category}")
    print(f"Question: {user_query}")
    print('='*80)
    
    display(Markdown(f"### Query {index+1}: {category}"))
    display(Markdown(f"**Original Question:** {user_query}"))
    
    try:
        # 1. Expand the query
        print("\n🔄 Expanding query...")
        expanded_query = query_expansion_chain.invoke({"query": user_query})
        display(Markdown(f"**Expanded Query:** {expanded_query}"))
        
        # 2. Embed Expanded Query
        query_embedding = embeddings_model.embed_query(expanded_query)
        
        # 3. Retrieve Movies from Weaviate
        print("🔍 Retrieving movies...")
        retrieved_objects = rag_collection.query.near_vector(
            near_vector=query_embedding,
            limit=8,  # Get more for better analysis
            return_properties=["title", "genre", "director", "year", "imdb_rating", "content"],
            return_metadata=["distance", "score"]
        )
        
        # Prepare context for LLM
        retrieved_docs_content = []
        for obj in retrieved_objects.objects:
            content = f"Title: {obj.properties['title']}\n"
            content += f"Year: {obj.properties.get('year', 'N/A')}\n"
            content += f"Genre: {obj.properties.get('genre', 'N/A')}\n"
            content += f"Director: {obj.properties.get('director', 'N/A')}\n"
            content += f"IMDB Rating: {obj.properties.get('imdb_rating', 'N/A')}\n"
            content += f"Description: {obj.properties.get('content', 'No description')[:200]}...\n"
            retrieved_docs_content.append(content)
        
        context_for_llm = "\n\n---\n\n".join(retrieved_docs_content)
        
        # Display retrieved movies with details
        retrieved_data = []
        for i, obj in enumerate(retrieved_objects.objects):
            props = obj.properties
            retrieved_data.append({
                'Rank': i+1,
                'Title': props['title'],
                'Year': props.get('year', 'N/A'),
                'Genre': props.get('genre', 'N/A'),
                'Director': props.get('director', 'N/A'),
                'Rating': props.get('imdb_rating', 'N/A'),
                'Similarity': f"{1 - obj.metadata.distance:.3f}" if hasattr(obj.metadata, 'distance') else 'N/A'
            })
        
        df_retrieved = pd.DataFrame(retrieved_data)
        display(Markdown("**Top Retrieved Movies:**"))
        display(df_retrieved)
        
        # 4. Analyze relevance of retrieved movies
        print("\n📊 Analyzing relevance...")
        movies_text = "\n".join([f"{i+1}. {row['Title']} ({row['Year']}) - {row['Genre']}" 
                                for i, row in df_retrieved.iterrows()])
        
        relevance_analysis = analysis_chain.invoke({
            "query": user_query,
            "movies": movies_text
        })
        display(Markdown(f"**Relevance Analysis:** {relevance_analysis}"))
        
        # 5. Get answer without RAG (baseline)
        print("\n🤔 Generating baseline answer (no RAG)...")
        try:
            baseline_answer = answer_generation_chain.invoke({
                "context": "No movie database context available.",
                "question": user_query
            })
            display(Markdown(f"**Baseline Answer (No RAG):**\n{baseline_answer}"))
        except:
            baseline_answer = "Could not generate baseline answer."
            display(Markdown(f"**Baseline Answer:** {baseline_answer}"))
        
        # 6. Generate Final Answer using RAG
        print("\n💡 Generating RAG-enhanced answer...")
        final_answer = answer_generation_chain.invoke({
            "context": context_for_llm,
            "question": user_query
        })
        display(Markdown(f"**RAG-Enhanced Answer:**\n{final_answer}"))
        
        # 7. Evaluate the results
        print("\n📈 Evaluating results...")
        
        # Simple evaluation metrics
        relevance_keywords = ["similar", "mind-bending", "psychological", "Christopher Nolan", 
                            "sci-fi", "1980s", "Leonardo DiCaprio", "fantasy", "romantic", 
                            "comedy", "Shawshank Redemption"]
        
        keyword_hits = sum(1 for keyword in relevance_keywords 
                          if keyword.lower() in user_query.lower() and 
                          any(keyword.lower() in str(row).lower() for row in df_retrieved.values.flatten()))
        
        avg_similarity = df_retrieved['Similarity'].apply(lambda x: float(x) if x != 'N/A' else 0).mean()
        rating_threshold = 7.5
        high_rated_count = sum(1 for rating in df_retrieved['Rating'] 
                              if rating != 'N/A' and float(rating) >= rating_threshold)
        
        display(Markdown(f"**Evaluation Metrics:**"))
        display(Markdown(f"- Keyword Relevance: {keyword_hits}/{len(relevance_keywords)} keywords matched"))
        display(Markdown(f"- Average Similarity Score: {avg_similarity:.3f}"))
        display(Markdown(f"- High-Rated Movies (≥{rating_threshold}): {high_rated_count}/{len(df_retrieved)}"))
        
        # Store results
        experiment_results.append({
            "query_id": index + 1,
            "category": category,
            "original_query": user_query,
            "expanded_query": expanded_query,
            "retrieved_count": len(retrieved_objects.objects),
            "top_movie": df_retrieved.iloc[0]['Title'] if len(df_retrieved) > 0 else "None",
            "top_similarity": df_retrieved.iloc[0]['Similarity'] if len(df_retrieved) > 0 else "N/A",
            "avg_similarity": avg_similarity,
            "high_rated_count": high_rated_count,
            "baseline_answer": baseline_answer[:100] + "..." if len(baseline_answer) > 100 else baseline_answer,
            "rag_answer": final_answer[:100] + "..." if len(final_answer) > 100 else final_answer
        })
        
        print(f"✅ Query {index+1} completed")
        
    except Exception as e:
        print(f"❌ Error processing query {index+1}: {e}")
        import traceback
        traceback.print_exc()
        
        experiment_results.append({
            "query_id": index + 1,
            "category": category,
            "original_query": user_query,
            "error": str(e)
        })

# --- Generate Experiment Summary ---
print("\n" + "="*80)
print("📊 EXPERIMENT SUMMARY")
print("="*80)

if experiment_results:
    # Convert results to DataFrame
    results_df = pd.DataFrame(experiment_results)
    
    # Display summary statistics
    display(Markdown("### Overall Statistics"))
    
    successful_queries = [r for r in experiment_results if 'error' not in r]
    
    if successful_queries:
        avg_similarity = sum(r.get('avg_similarity', 0) for r in successful_queries) / len(successful_queries)
        avg_high_rated = sum(r.get('high_rated_count', 0) for r in successful_queries) / len(successful_queries)
        
        display(Markdown(f"- **Total Queries Processed:** {len(experiment_results)}"))
        display(Markdown(f"- **Successful Queries:** {len(successful_queries)}"))
        display(Markdown(f"- **Average Similarity Score:** {avg_similarity:.3f}"))
        display(Markdown(f"- **Average High-Rated Movies per Query:** {avg_high_rated:.1f}"))
        
        # Show category breakdown
        category_counts = results_df['category'].value_counts()
        display(Markdown("\n### Queries by Category"))
        for category, count in category_counts.items():
            display(Markdown(f"- **{category}:** {count} queries"))
    
    # Display detailed results table
    display(Markdown("\n### Detailed Results"))
    
    # Create a simplified results table for display
    display_cols = ['query_id', 'category', 'original_query', 'top_movie', 'avg_similarity']
    display_df = results_df[display_cols] if all(col in results_df.columns for col in display_cols) else results_df
    
    # Format for better display
    def truncate_text(text, length=50):
        return text if len(str(text)) <= length else str(text)[:length] + "..."
    
    if 'original_query' in display_df.columns:
        display_df['original_query'] = display_df['original_query'].apply(truncate_text)
    
    display(display_df)
    
    # Save results to CSV
    results_df.to_csv("imdb_rag_experiment_results.csv", index=False)
    print("\n💾 Results saved to 'imdb_rag_experiment_results.csv'")
    
else:
    display(Markdown("No results were collected due to errors."))

# Close connection
weaviate_client.close()
print("\n✅ Experiment completed!")