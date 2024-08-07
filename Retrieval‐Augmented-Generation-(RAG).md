Using Sentence Transformers and Vector Databases for Natural Language Search

# Sentence Transformers

Sentence transformers are a new type of AI Model with a new structure that manages to understand the semantic meaning of text, vs using pure lexical analysis. They create high-dimensional embeddings of sentences to place into vector spaces for similarity searches.

Sentence Transformers are a type of transformer-based neural network designed to generate high-quality sentence embeddings, which are dense vector representations of sentences. These embeddings can be used for various natural language processing (NLP) tasks, such as semantic search, clustering, paraphrase detection, and more. Sentence Transformers build on top of pre-trained transformer models like BERT, RoBERTa, and others, and fine-tune them specifically to produce meaningful embeddings for sentences or longer text spans.

<img width="425" alt="image" src="https://github.com/user-attachments/assets/3439b580-8b77-44ff-926d-913c973fef7e">

Example Code

```python
import warnings
from tqdm import TqdmExperimentalWarning
warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)

from sentence_transformers import SentenceTransformer

# Load a pre-trained Sentence Transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Define some sentences
sentences = [
    "This is an example sentence.",
    "Each sentence is converted into a vector representation.",
    "Sentence Transformers provide high-quality embeddings."
]

# Generate embeddings for the sentences
embeddings = model.encode(sentences)

# Print the embeddings
for sentence, embedding in zip(sentences, embeddings):
    print(f"Sentence: {sentence}")
    print(f"Embedding: {embedding}\n")
```

# Vector Databases

A vector database is a specialized type of database designed to store and manage high-dimensional vectors efficiently. These vectors are typically used to represent data in a numerical format that captures the essential features and relationships of the data, often derived from machine learning models or other data processing techniques. Vector databases are particularly useful for tasks that involve similarity search, clustering, recommendation systems, and other applications where comparing high-dimensional data points is crucial.

<img width="458" alt="image" src="https://github.com/user-attachments/assets/4c29bf28-01e5-4626-a766-e6a0d20773ec">

# Semantic Search

Semantic search is a search technique that aims to improve search accuracy by understanding the intent and contextual meaning of the search query, rather than relying solely on keyword matching. It uses natural language processing (NLP) and machine learning (ML) techniques to interpret the semantics of the query and the content of the documents, enabling more relevant and meaningful search results.

<img width="485" alt="image" src="https://github.com/user-attachments/assets/52c8a2b0-d9a0-4fb0-995a-92de1af4c7aa"> 

<img width="294" alt="image" src="https://github.com/user-attachments/assets/d3862866-31b2-458e-a24a-f1aef25b0bf6">

Example Code

```python
from sentence_transformers import SentenceTransformer, util

# Load a pre-trained Sentence Transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Define some documents
documents = [
    "The quick brown fox jumps over the lazy dog.",
    "A fast, brown animal leaps over a sleeping canine.",
    "Artificial intelligence and machine learning are transforming the world.",
    "Self-driving cars use machine learning for navigation."
]

# Encode the documents to get their embeddings
document_embeddings = model.encode(documents, convert_to_tensor=True)

# Define a query
query = "What technologies are used in autonomous vehicles?"

# Encode the query to get its embedding
query_embedding = model.encode(query, convert_to_tensor=True)

# Compute the cosine similarity between the query and the documents
cosine_scores = util.pytorch_cos_sim(query_embedding, document_embeddings)

# Get the most similar document
most_similar_idx = cosine_scores.argmax().item()
most_similar_doc = documents[most_similar_idx]

print("Query:", query)
print("Most similar document:", most_similar_doc)
```
Output
```
Query: What technologies are used in autonomous vehicles?
Most similar document: Self-driving cars use machine learning for navigation.
```

# Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) is a method that combines the strengths of information retrieval (IR) and natural language generation (NLG) to produce high-quality, contextually relevant text. It integrates a retrieval system with a generative model, allowing the model to access external knowledge sources during the generation process. This approach enhances the model’s ability to generate accurate and informative responses by grounding the generated text in retrieved information.

<img width="1098" alt="image" src="https://github.com/user-attachments/assets/8125d6c8-6a41-4896-aaec-e45f16faa8bf">

## Encode Documents into Vector DB

```python
import os
import re
import string
from html import unescape
import uuid
import httpx
import chromadb
from chromadb.config import Settings

# ChromaDB Configuration Settings for Data
print("ChromaDB starting...")
DIR = "."
DB_PATH = os.path.join(DIR, 'data')
chroma_client = chromadb.PersistentClient(path=DB_PATH, settings=Settings(allow_reset=True, anonymized_telemetry=False))
sample_collection = chroma_client.get_or_create_collection(name="jasonacox")

# Initialize arrays
documents = []
metadatas = []
ids = []

# Read in blog data from jasonacox.com
tag_re = re.compile('<.*?>') # regex to remove html tags
feed = "https://www.jasonacox.com/wordpress/feed/json"
print(f"Pulling blog json feed content from {feed}...")
data = httpx.get(feed, timeout=None).json()
print(f"Size: {len(data['items'])}")

# Loop to read in all articles - ignore any errors
print("Indexing blog articles...")
n = 1
for item in data["items"]:
    uid = str(uuid.uuid1().int)[:32]
    title = item["title"]
    url = item["url"]
    meta = {'title': title, 'url': url}
    body = tag_re.sub('', item["content_html"])
    body = unescape(body)
    body = ''.join(char for char in body if char in string.printable)
    documents.append(body)
    metadatas.append(meta)
    ids.append(uid)
    n = n + 1
print(f"Loaded {len(documents)} documents")

# Add vectors to collection
sample_collection.add(documents=documents, metadatas=metadatas, ids=ids)
print(sample_collection)

# Query the collection - TEST
prompt = "Give me some facts about solar in California."
query_result = sample_collection.query(query_texts=prompt, n_results=5)
print(len(query_result['metadatas'][0]))

docs = []
print("")
print("Prompt: " + prompt)
print(f"Top {5} Documents found:")
# Print Titles and Concatenate Documents
x = 0
for result in query_result['metadatas'][0]:
    print(" * " + result['title'])
    doc = {
        'title': result['title'],
        'text': query_result['documents'][0][x]
    }
    docs.append(doc)
    x += 1

context_str = "\n".join([f"{doc['title']}\n{doc['text']}" for doc in docs])
```

Output:

```
Prompt: Give me some facts about solar in California.
Top 5 Documents found:
 * California Solar and Net Metering
 * 23.5 Degrees
 * An Ocean of Science
 * Halfway Out of the Dark
 * Dog Days of Summer
```

## Use LLM to Provide NL Answer

```python
prompt = "Give me some facts about solar."
rag = f"""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. Back up your answer using facts from the following context.
Context: {context_str}
Question: {prompt}
Answer:
"""

import openai
api_key = "API_KEY"
base_url = "http://localhost:8000/v1"
model = "meta-llama/Meta-Llama-3.1-8B-Instruct"

llm = openai.OpenAI(api_key=api_key, base_url=base_url)
response = llm.chat.completions.create(
    model=model,
    max_tokens=2000,
    stream=False,
    temperature=0.0,
    messages=[{"role": "user", "content": rag}],
)
# Print the answer
print("LLM:")
print(response.choices[0].message.content)
```
