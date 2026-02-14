# Mysoft Heaven RAG Chatbot

An AI-powered chatbot for **Mysoft Heaven (BD) Ltd.** that answers questions strictly from the company's knowledge base using Retrieval-Augmented Generation (RAG). The chatbot never hallucinate or fabricates information — it only responds based on supplied company documents.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Browser (Frontend)                       │
│  ┌──────────┐  ┌──────────────┐  ┌────────────────────────────┐ │
│  │ Session   │  │ Chat UI      │  │ Suggested Questions        │ │
│  │ (UUID)    │  │ (Bubbles)    │  │ (Chips)                    │ │
│  └──────────┘  └──────────────┘  └────────────────────────────┘ │
│                         │ POST /api/chat                         │
└─────────────────────────┼───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Server (app.py)                        │
│  ┌────────────────┐  ┌──────────────┐  ┌──────────────────────┐ │
│  │ Request         │  │ CORS          │  │ Static File          │ │
│  │ Validation      │  │ Middleware    │  │ Serving              │ │
│  └────────────────┘  └──────────────┘  └──────────────────────┘ │
│                         │                                        │
│                         ▼                                        │
│  ┌──────────────────────────────────────────────────────────────┐│
│  │              RAG Pipeline (rag_pipeline.py)                   ││
│  │                                                               ││
│  │  ┌─────────────┐   ┌───────────────┐   ┌─────────────────┐  ││
│  │  │ Session      │   │ Vector Store  │   │ Groq LLM        │  ││
│  │  │ Memory       │   │ (FAISS)       │   │ (llama-3.3-70b) │  ││
│  │  │ (Dict)       │   │               │   │                 │  ││
│  │  └─────────────┘   └───────────────┘   └─────────────────┘  ││
│  │                           │                                   ││
│  │                     ┌─────┴──────┐                           ││
│  │                     │ Embeddings │                            ││
│  │                     │ MiniLM-L6  │                            ││
│  │                     └────────────┘                            ││
│  └──────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
```

### RAG Pipeline Flow

1. **User sends a question** with a session ID
2. **Retrieve conversation history** for that session (last 10 exchanges)
3. **Embed the question** using `all-MiniLM-L6-v2` (384-dim vector)
4. **Search FAISS** for top 4 most similar document chunks
5. **Check similarity threshold** (Layer 1 defense):
   - If no chunks score ≥ 0.3 → return fallback response immediately
   - If chunks pass → continue to LLM
6. **Build prompt** with: system rules + conversation history + retrieved context + question
7. **Call Groq LLM** (Layer 2 defense: system prompt enforces strict grounding)
8. **Store exchange** in session memory
9. **Return response** with source sections and confidence score

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/chat` | Send a message, get a RAG-generated response |
| `GET` | `/api/health` | Health check (index status, active sessions) |
| `GET` | `/api/suggested-questions` | Starter questions for the chat UI |
| `POST` | `/api/clear-session` | Clear conversation history for a session |
| `GET` | `/` | Serve the frontend chat interface |

--- 

## Document Chunking Strategy

### Approach: Header-Based Semantic Splitting

We use a **two-phase chunking strategy** that leverages the markdown document's natural structure:

#### Phase 1: MarkdownHeaderTextSplitter

The knowledge base is a well-structured markdown file with `##` (Section) and `###` (Subsection) headers that naturally separate topics (services, projects, clients, etc.). We split on these headers to create semantically coherent chunks.

```python
headers_to_split_on = [
    ("##", "Section"),
    ("###", "Subsection"),
]
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,  
)
```

**Why `strip_headers=False`?** The header text (e.g., "## Core Services") provides crucial context for the embedding model. Without it, a chunk about "Web Design & Development" would lose its parent context that it's a service offering.

#### Phase 2: RecursiveCharacterTextSplitter (Safety Net)

Any chunks exceeding 2000 characters (~500 tokens) are further split using recursive character splitting with 200-character overlap. For this knowledge base, all Phase 1 chunks are under the limit, but this ensures the system handles larger documents gracefully.

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,      
    chunk_overlap=200,    
    separators=["\n\n", "\n", ". ", " ", ""],
)
```

### Why This Approach?

| Approach | Pros | Cons |
|----------|------|------|
| **Header-based (our choice)** | Preserves semantic boundaries, natural topic separation, metadata-rich | Relies on well-structured markdown |
| Fixed-size splitting | Simple, uniform chunks | Breaks mid-sentence, loses context |
| Sentence-based | No mid-sentence breaks | May create very small/large chunks |

---

## Embedding Model Choice

### Model: `sentence-transformers/all-MiniLM-L6-v2`

| Property | Value |
|----------|-------|
| Dimensions | 384 |
| Max sequence length | 256 tokens |
| Model size | ~22MB |
| Speed | Very fast (CPU-friendly) |
| Cost | Free (runs locally) |
| Quality | Excellent for semantic search |

### Why This Model?

1. **Free & Local**: No API calls, no usage limits, no API key needed. The model runs entirely on the local machine, making it ideal for a cost-free deployment.

2. **Fast Inference**: With only 22MB and 384 dimensions, it embeds queries in milliseconds on CPU. This keeps chat response times low.

3. **Good Quality**: Despite its small size, it performs well on semantic textual similarity benchmarks. It captures meaning effectively for FAQ-style retrieval.

4. **No Cloud Dependency**: The entire system (embedding + FAISS) runs offline after initial model download. No internet required for inference.

---

## Handling Irrelevant / Unsupported Queries

We use a **dual-defense approach** to prevent the chatbot from answering questions outside the knowledge base:

### Layer 1: Similarity Threshold (Retrieval Level)

Before any context reaches the LLM, we check the relevance scores of retrieved chunks:

```python
SIMILARITY_THRESHOLD = 0.3  # Minimum relevance score (0-1 scale)
```

**How it works:**
1. The user's question is embedded and compared against all knowledge base chunks
2. FAISS returns the top 4 most similar chunks with L2 distances
3. L2 distances are converted to relevance scores: `relevance = 1 - (l2_distance / 2)`
4. Only chunks scoring ≥ 0.3 are kept
5. If **no chunks pass** the threshold, the system immediately returns a fallback response **without calling the LLM at all**

**Why 0.3?** This threshold is intentionally conservative:
- **0.7-1.0**: Highly relevant (direct topic match)
- **0.5-0.7**: Moderately relevant (related topic)
- **0.3-0.5**: Loosely relevant (tangential — let LLM decide)
- **< 0.3**: Irrelevant (random questions like "What is the weather?")

Setting it at 0.3 means we let loosely relevant chunks through and rely on Layer 2 for final filtering. This avoids false rejections for legitimate questions that use different vocabulary.

### Layer 2: System Prompt Grounding (LLM Level)

Even when chunks pass the threshold, the LLM is instructed to only use the provided context:

```
STRICT RULES:
1. ONLY answer questions using the provided context from the company knowledge base.
2. If the context does not contain enough information, politely say so.
3. NEVER fabricate, guess, or use information not present in the context.
```

This handles edge cases where retrieved chunks are tangentially related but don't actually answer the question.

### Fallback Response

When either defense triggers, the user sees:

> "I'm sorry, I don't have enough information in our company documents to answer that question accurately. I can only answer questions about Mysoft Heaven (BD) Ltd., including our services, projects, clients, technology stack, and company information. For further assistance, please contact us at info@mysoftheaven.com or call +880-2-55058040."

### Example Scenarios

| Query | Layer 1 | Layer 2 | Result |
|-------|---------|---------|--------|
| "What services do you offer?" | Passes (score ~0.8) | Context contains answer | Answers from knowledge base |
| "Tell me about your AI projects" | Passes (score ~0.5) | Context has 4IR section | Answers from relevant context |
| "What is the weather today?" | Fails (score < 0.3) | Not reached | Fallback response |
| "Who is the CEO?" | Passes (score ~0.4) | Context lacks CEO info | LLM declines politely |

---

## Multi-Company Scalability

While this implementation serves a single company (Mysoft Heaven), the architecture is designed to scale to multiple companies with minimal changes:

### Current Architecture (Single Company)

```
backend/data/
├── mysoftheaven_knowledge_base.md
└── faiss_index/
    ├── index.faiss
    └── index.pkl
```

### Scaled Architecture (Multiple Companies)

```
backend/data/
├── companies/
│   ├── mysoftheaven/
│   │   ├── knowledge_base.md
│   │   ├── faiss_index/
│   │   └── config.json          # Company-specific branding, prompts
│   ├── company_b/
│   │   ├── knowledge_base.md
│   │   ├── faiss_index/
│   │   └── config.json
│   └── company_c/
│       └── ...
```

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend | FastAPI + Python | REST API server |
| RAG Framework | LangChain | Document processing and LLM orchestration |
| Vector Database | FAISS | Similarity search |
| Embeddings | all-MiniLM-L6-v2 | Text embeddings |
| LLM | Groq (Llama 3.3 70B) | Free, fast inference |
| Frontend | HTML + CSS + JavaScript | Chat interface |
| Containerization | Docker | Deployment |

