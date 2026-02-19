# RAG Fundamentals - Your Interview Prep Guide

## What is RAG? (Retrieval-Augmented Generation)

### The Problem RAG Solves

Imagine you're interviewing and they ask: *"Why can't we just use ChatGPT for our internal documents?"*

**Here's your answer:**

Traditional LLMs have three critical limitations:

1. **Knowledge Cutoff** - GPT-4 was trained on data up to April 2023. It knows nothing about your Q4 2024 report.
2. **No Private Data Access** - It can't read your company's internal PDFs, contracts, or databases.
3. **Hallucination** - When it doesn't know something, it makes up plausible-sounding but completely wrong answers.

**RAG fixes all three problems** by giving the LLM access to your specific documents in real-time.

---

## The RAG Three-Step Dance

Think of RAG like a research assistant who:
1. **Reads your entire library** (Ingestion)
2. **Finds relevant passages** when you ask a question (Retrieval)
3. **Writes an answer** using only those passages (Generation)

### Step 1: Ingestion (One-Time Per Document)

```
Your PDF → Extract Text → Split into Chunks → Convert to Embeddings → Store in Vector DB
```

**What happens:**
- User uploads `Q4_Report.pdf` (50 pages)
- We extract all text: ~25,000 words
- Split into ~50 chunks of ~500 tokens each
- Generate an embedding vector for each chunk (1,536 numbers per chunk)
- Store in ChromaDB with metadata (page number, document ID)

**Interview Question**: *"Why chunk at all? Why not embed the whole document?"*

**Your Answer**: "LLMs have token limits (e.g., GPT-4 has 128k tokens, but that's expensive). More importantly, smaller chunks give us **precision**. If I ask 'What are the Q4 risks?', I want the exact 2 paragraphs about risks, not the entire 50-page report. Chunking lets us retrieve only the most relevant context."

---

### Step 2: Retrieval (Every Question)

```
User Question → Convert to Embedding → Search Vector DB → Return Top 5 Most Similar Chunks
```

**Example:**
- User asks: *"What were the main risks in Q4?"*
- We convert this question into an embedding vector (same 1,536 dimensions)
- ChromaDB compares this vector to all 50 chunk vectors using **cosine similarity**
- Returns the 5 chunks with highest similarity scores
- These chunks might be from pages 12, 15, 15, 23, 31 (notice page 15 appears twice—that's good! Multiple relevant passages)

**Interview Question**: *"Why cosine similarity instead of Euclidean distance?"*

**Your Answer**: "Cosine similarity measures the **angle** between vectors, not the magnitude. This is crucial because we care about semantic direction (meaning), not vector length. Two sentences with identical meaning but different lengths should still be considered similar. Cosine similarity is normalized (0 to 1), making it easier to set thresholds."

---

### Step 3: Generation (The LLM Call)

```
System Prompt + Retrieved Context + User Question → GPT-4o-mini → Grounded Answer
```

**The Magic Prompt:**
```
System: "You are a helpful assistant. Answer the question using ONLY the context provided below. 
If the answer is not in the context, respond with 'I don't know based on the provided document.'"

Context:
[Chunk 1: "Q4 risks include supply chain delays..."]
[Chunk 2: "The primary concern is vendor reliability..."]
[Chunk 3: "Risk mitigation strategies involve..."]
...

User: "What were the main risks in Q4?"
```

**Why This Works:**
- The LLM is **constrained** to only use the provided context
- It can't hallucinate facts not in the chunks
- If the answer isn't there, it admits it (trustworthy!)

**Interview Question**: *"How do you prevent hallucination in RAG?"*

**Your Answer**: "The system prompt is critical. By explicitly instructing the LLM to only use the provided context and to say 'I don't know' when information is missing, we constrain its behavior. Additionally, we return source citations (page numbers) so users can verify the answer themselves. This makes the system **auditable**, which is essential for enterprise use."

---

## Deep Dive: Embeddings

### What Are Embeddings?

**Simple Explanation**: Embeddings are a way to convert words/sentences into numbers that capture their **meaning**.

**Example:**
- "The cat sat on the mat" → `[0.23, -0.45, 0.67, ..., 0.12]` (1,536 numbers)
- "A feline rested on the rug" → `[0.21, -0.43, 0.69, ..., 0.14]` (very similar numbers!)

Notice how semantically similar sentences have similar vectors, even though they use different words.

### How OpenAI's text-embedding-3-small Works

**Model Details:**
- **Dimensions**: 1,536 (vs. 3,072 for `text-embedding-3-large`)
- **Cost**: $0.02 per 1M tokens (5x cheaper than 3-large)
- **Performance**: ~97% as accurate as 3-large for most tasks
- **Speed**: Faster due to smaller vector size

**Why 1,536 dimensions?**
- Trade-off between **accuracy** and **efficiency**
- More dimensions = more nuanced meaning, but slower search and higher storage
- 1,536 is the sweet spot for production RAG systems

**Interview Question**: *"Why use OpenAI embeddings instead of open-source models like Sentence-BERT?"*

**Your Answer**: 
"OpenAI's embeddings are:
1. **Higher quality** - Trained on massive, diverse datasets
2. **Consistent** - Same model version across time (important for reproducibility)
3. **Fast** - Optimized infrastructure
4. **Cost-effective** - At $0.02/1M tokens, it's cheaper than self-hosting GPUs for most startups

However, for **very high volume** (billions of documents) or **sensitive data** (can't send to OpenAI), I'd consider self-hosted models like `all-MiniLM-L6-v2` or `gte-large`."

---

## Deep Dive: Vector Databases

### Why Regular Databases Can't Do This

**Scenario**: You have 1 million document chunks. User asks a question.

**SQL Approach** (doesn't work):
```sql
SELECT * FROM chunks WHERE text LIKE '%risk%';
```
- Only finds exact keyword matches
- Misses "concern", "threat", "vulnerability" (synonyms)
- No semantic understanding

**Vector DB Approach** (works):
```python
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=5
)
```
- Finds semantically similar chunks, even with different words
- Uses approximate nearest neighbor (ANN) search
- Returns results in milliseconds, even with millions of vectors

### ChromaDB vs. Pinecone vs. Weaviate

| Feature | ChromaDB | Pinecone | Weaviate |
|---------|----------|----------|----------|
| **Cost** | Free | $70/mo (starter) | Free (self-hosted) |
| **Hosting** | Local/embedded | Fully managed | Self-hosted or cloud |
| **Best For** | Development, MVPs | Production, scale | Hybrid search, flexibility |
| **Max Vectors** | Unlimited (disk-limited) | 100k (free), millions (paid) | Unlimited |
| **Search Speed** | Fast (HNSW) | Very fast (proprietary) | Fast (HNSW) |
| **Metadata Filtering** | Yes | Yes | Yes (advanced) |
| **Learning Curve** | Easy | Easy | Medium |

**Interview Question**: *"When would you migrate from ChromaDB to Pinecone?"*

**Your Answer**: 
"I'd migrate when:
1. **Scale** - Approaching millions of documents (ChromaDB slows down)
2. **Availability** - Need 99.9% uptime SLA (managed service)
3. **Team** - No DevOps resources to manage infrastructure
4. **Performance** - Need sub-50ms query latency at scale

For an MVP or startup with <100k documents, ChromaDB is perfect. It's persistent, free, and easy to deploy. The migration path is straightforward—both use similar upsert/query APIs."

---

## Deep Dive: Chunking Strategies

### Why Chunk?

**Problem**: A 50-page PDF is ~25,000 tokens. GPT-4's context window is 128k tokens, but:
- **Cost**: Using full context costs $0.01 per request (adds up fast)
- **Precision**: The LLM gets distracted by irrelevant info
- **Latency**: Larger context = slower responses

**Solution**: Only send the most relevant 2,000 tokens (5 chunks × 400 tokens each)

### Fixed-Size vs. Recursive Splitting

**Fixed-Size** (naive):
```python
chunks = [text[i:i+500] for i in range(0, len(text), 500)]
```
- Problem: Cuts mid-sentence, mid-paragraph
- Loses context at boundaries

**Recursive Splitting** (smart):
```python
RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "]
)
```
- Tries to split at paragraph breaks (`\n\n`) first
- Falls back to sentence breaks (`. `)
- Only splits mid-sentence if absolutely necessary
- **Maintains semantic coherence**

### The Overlap Trick

**Why 50-token overlap?**

Imagine this text:
```
Chunk 1: "...the main risk is supply chain delays."
Chunk 2: "Supply chain delays could impact Q1 revenue..."
```

Without overlap, if a user asks "What are the supply chain risks?", we might only retrieve Chunk 1 and miss the Q1 impact detail in Chunk 2.

**With 50-token overlap:**
```
Chunk 1: "...the main risk is supply chain delays. Supply chain delays could..."
Chunk 2: "...supply chain delays. Supply chain delays could impact Q1 revenue..."
```

Now both chunks contain "supply chain delays", so retrieval is more robust.

**Interview Question**: *"How did you choose 500 tokens as chunk size?"*

**Your Answer**: 
"I tested 250, 500, and 1000 token chunks:
- **250 tokens**: Too granular, lost context (e.g., a risk mentioned in one chunk, mitigation in another)
- **500 tokens**: Sweet spot—usually 2-3 paragraphs, enough context to be self-contained
- **1000 tokens**: Too broad, retrieval precision dropped (irrelevant info in chunks)

The 500-token size aligns with research (LangChain's default) and balances **context preservation** with **retrieval precision**. I also use 50-token overlap (10%) to ensure boundary information isn't lost."

---

## Cosine Similarity Math (Interview Deep Dive)

### The Formula

Given two vectors **A** and **B**:

```
cosine_similarity = (A · B) / (||A|| × ||B||)
```

Where:
- `A · B` = dot product (sum of element-wise multiplication)
- `||A||` = magnitude of A (square root of sum of squares)

### Example

**Vector A** (embedding for "cat"): `[1, 2, 3]`  
**Vector B** (embedding for "feline"): `[2, 3, 4]`

```
A · B = (1×2) + (2×3) + (3×4) = 2 + 6 + 12 = 20
||A|| = √(1² + 2² + 3²) = √14 ≈ 3.74
||B|| = √(2² + 3² + 4²) = √29 ≈ 5.39

cosine_similarity = 20 / (3.74 × 5.39) ≈ 0.99
```

**Interpretation**: 0.99 is very close to 1.0, meaning "cat" and "feline" are semantically very similar.

**Interview Question**: *"What does a cosine similarity of 0.5 mean?"*

**Your Answer**: "It means the vectors are at a 60-degree angle (cos(60°) = 0.5). In practice, for text embeddings:
- **0.9-1.0**: Highly similar (synonyms, paraphrases)
- **0.7-0.9**: Related (same topic, different aspects)
- **0.5-0.7**: Loosely related
- **<0.5**: Probably not relevant

For RAG, I typically retrieve chunks with similarity >0.7 to ensure relevance."

---

## RAG vs. Fine-Tuning

**Interview Question**: *"Why use RAG instead of fine-tuning the LLM on your documents?"*

| Aspect | RAG | Fine-Tuning |
|--------|-----|-------------|
| **Data Updates** | Instant (just re-embed new docs) | Requires full retrain ($$$) |
| **Cost** | ~$0.02 per 1M tokens (embeddings) | $1,000+ per training run |
| **Transparency** | Shows sources, auditable | Black box |
| **Use Case** | Dynamic knowledge (news, reports) | Style/tone adaptation |
| **Hallucination Risk** | Low (constrained to context) | Medium (bakes in training data) |

**Your Answer**: "RAG is better for **knowledge retrieval** because:
1. Documents change frequently (new reports, updated policies)
2. Users need to verify sources (compliance, legal)
3. Cost-effective at scale

Fine-tuning is better for **behavior adaptation** (e.g., making the LLM write in your company's tone). In practice, many production systems use **both**: fine-tune for style, RAG for facts."

---

## Key Takeaways (Memorize These)

1. **RAG = Retrieval + Generation** - Find relevant context, then generate answer
2. **Embeddings capture meaning** - Similar meanings → similar vectors
3. **Chunking balances precision and context** - 500 tokens with 50-token overlap
4. **Cosine similarity measures semantic similarity** - Not keyword matching
5. **System prompts prevent hallucination** - Constrain LLM to provided context
6. **ChromaDB for dev, Pinecone for prod** - Start simple, scale when needed

---

## Your Turn: Self-Test Questions

Before we move to Module 2 (coding), make sure you can answer these:

1. Explain RAG to a non-technical manager in 2 sentences.
Ans. Rag is like giving context to the llm and the llm generates answer based on the context, rather than answering from its own knowledge. This results in faster retrival of information, less hallucination and more accurate answers.
2. Why do we chunk documents instead of embedding the whole thing?
Ans. We need chunk documents so that the when retriving information results in more accurate and faster generation, Since we are not reading the whole document, we are just retriving chunks which have semantic similarity to the query.
3. What's the difference between cosine similarity and keyword search?
Cosine similarity is a measure between 0 and 1, with 1 being more semantic similar to the query and 0 being no similarity. This means that the llm does  not need to read and find similary keywords and synonymns which is the case in keyword search.
4. How does RAG prevent hallucination?
Ans. Since we are providing just the context  of the query, and prompting the llm to not use its own knowledge but just the context to generate the answer results in very less hallucination.
5. When would you use Pinecone instead of ChromaDB?
I would use pinecone when i the document context is over 1 million, since it is run on cloud and not on local servers. therefore it requires more usage and that would result in more cost. This is mainly preferred when i want to implement production of my system. For startups and starting with vector DB, chromadb is the best option.
6. Why 50-token overlap in chunking?
Sometimes, when retriving chunks, there might be the case of boundary risk. That that chunk might miss context related to the query. So to avoid this issue, whe use overlap so that it can view the upcoming context.
**Next Step**: Once you're comfortable with these concepts, we'll build the actual RAG pipeline in **Module 2: Backend Core**. You'll write the code for extraction, chunking, embedding, and retrieval.

Ready to code? 🚀
