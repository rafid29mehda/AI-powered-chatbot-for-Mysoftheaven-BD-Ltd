import time
from typing import Dict, List, Optional, Tuple

from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FALLBACK_RESPONSE,
    GROQ_API_KEY,
    GROQ_MODEL_NAME,
    KNOWLEDGE_BASE_PATH,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    MAX_CONVERSATION_HISTORY,
    SESSION_TIMEOUT_MINUTES,
    SIMILARITY_THRESHOLD,
    TOP_K,
)
from vector_store import VectorStoreManager

# Session Memory
class SessionMemory:
    """
    Manages conversation history for a single chat session.

    """

    def __init__(self):
        self.history: List[Dict[str, str]] = []
        self.last_accessed: float = time.time()

    def add_exchange(self, user_message: str, assistant_response: str) -> None:
        """Add a user-assistant exchange to the history."""
        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": assistant_response})

        # Trim to max exchanges (each exchange = 2 entries: user + assistant)
        max_entries = MAX_CONVERSATION_HISTORY * 2
        if len(self.history) > max_entries:
            self.history = self.history[-max_entries:]

        self.last_accessed = time.time()

    def get_history_text(self) -> str:
        """Format conversation history as plain text for the LLM prompt."""
        if not self.history:
            return "No previous conversation."

        lines = []
        for msg in self.history:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    def is_expired(self) -> bool:
        """Check if this session has been inactive beyond the timeout."""
        return (time.time() - self.last_accessed) > (SESSION_TIMEOUT_MINUTES * 60)

# RAG Pipeline
class RAGPipeline:

    def __init__(self):
        self.vector_store_manager = VectorStoreManager()
        self.sessions: Dict[str, SessionMemory] = {}
        self.llm: Optional[ChatGroq] = None

    def initialize(self) -> None:
        # Try to load existing FAISS index (avoids re-embedding on restart)
        if self.vector_store_manager.load_index():
            print("[RAG] FAISS index loaded from disk.")
        else:
            print("[RAG] No existing FAISS index found. Building from knowledge base...")
            documents = self._load_and_chunk_documents()
            self.vector_store_manager.create_index(documents)
            self.vector_store_manager.save_index()
            print(f"[RAG] FAISS index built with {len(documents)} chunks and saved to disk.")

        # Initialize LLM
        if not GROQ_API_KEY:
            print("[RAG] WARNING: GROQ_API_KEY not set. LLM calls will fail.")

        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL_NAME,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        print(f"[RAG] LLM initialized: {GROQ_MODEL_NAME}")

    def _load_and_chunk_documents(self) -> List[Document]:
        with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as f:
            markdown_content = f.read()

        # Phase 1: Split by markdown headers (## and ###)
        headers_to_split_on = [
            ("##", "Section"),
            ("###", "Subsection"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split_on,
            strip_headers=False,  
        )
        header_chunks = markdown_splitter.split_text(markdown_content)

        # Phase 2: Further split any oversized chunks (safety net)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        final_documents = []
        for chunk in header_chunks:
            if len(chunk.page_content) > CHUNK_SIZE:
                # Chunk is too large — split further while preserving metadata
                sub_chunks = text_splitter.split_documents([chunk])
                final_documents.extend(sub_chunks)
            else:
                final_documents.append(chunk)

        # Enrich metadata with source file info
        for doc in final_documents:
            doc.metadata["source"] = "mysoftheaven_knowledge_base.md"

        print(f"[RAG] Document chunked into {len(final_documents)} pieces.")
        return final_documents

    def _get_session(self, session_id: str) -> SessionMemory:
        """Get or create a session memory for the given session ID."""
        self._cleanup_expired_sessions()

        if session_id not in self.sessions:
            self.sessions[session_id] = SessionMemory()

        session = self.sessions[session_id]
        session.last_accessed = time.time()
        return session

    def _cleanup_expired_sessions(self) -> None:
        """Remove expired sessions to prevent unbounded memory growth."""
        expired = [
            sid for sid, session in self.sessions.items()
            if session.is_expired()
        ]
        for sid in expired:
            del self.sessions[sid]

    def _build_system_prompt(self) -> str:
        return (
            "You are the official AI assistant for Mysoft Heaven (BD) Ltd., "
            "a leading IT company in Bangladesh with 15+ years of experience.\n\n"
            "STRICT RULES:\n"
            "1. ONLY answer questions using the provided context from the company knowledge base.\n"
            "2. If the context does not contain enough information to answer the question, "
            "politely say you don't have that information and suggest contacting the company "
            "at info@mysoftheaven.com or +880-2-55058040.\n"
            "3. NEVER fabricate, guess, or use information not present in the context.\n"
            "4. Be professional, helpful, and concise.\n"
            "5. When listing items, use bullet points or numbered lists for clarity.\n"
            "6. If the user greets you, respond warmly and briefly introduce yourself "
            "as the Mysoft Heaven AI Assistant.\n"
            "7. Always refer to the company as \"Mysoft Heaven\" or use first person (\"we\", \"our\").\n"
            "8. For contact-related questions, provide the full contact details from the context.\n\n"
            "You represent Mysoft Heaven (BD) Ltd. and should answer as a knowledgeable "
            "company representative."
        )

    def _build_user_prompt(
        self, question: str, context: str, history: str
    ) -> str:
        """Build the user message with retrieved context and conversation history."""
        return (
            f"Previous Conversation:\n{history}\n\n"
            f"Retrieved Context from Company Knowledge Base:\n"
            f"---\n{context}\n---\n\n"
            f"User Question: {question}\n\n"
            f"Instructions: Answer the user's question based ONLY on the retrieved context above. "
            f"If the context doesn't contain relevant information to answer the question, "
            f"politely say you don't have that information in the company documents. "
            f"Be concise, professional, and helpful."
        )

    async def get_response(self, question: str, session_id: str) -> Dict:
        session = self._get_session(session_id)

        # Retrieve relevant chunks from the vector store
        relevant_docs, scores, has_relevant = (
            self.vector_store_manager.get_relevant_chunks(
                query=question,
                k=TOP_K,
                threshold=SIMILARITY_THRESHOLD,
            )
        )

        # Layer 1: If no chunks passed the similarity threshold,
        # the question is likely outside our knowledge base scope
        if not has_relevant:
            session.add_exchange(question, FALLBACK_RESPONSE)
            return {
                "response": FALLBACK_RESPONSE,
                "sources": [],
                "confidence": 0.0,
                "is_fallback": True,
            }

        # Build context from retrieved chunks
        context_parts = []
        sources = []
        for doc, score in zip(relevant_docs, scores):
            section = doc.metadata.get("Section", "General")
            subsection = doc.metadata.get("Subsection", "")
            source_label = section + (f" > {subsection}" if subsection else "")

            context_parts.append(doc.page_content)
            sources.append({
                "section": source_label,
                "score": round(score, 3),
            })

        context = "\n\n".join(context_parts)
        history = session.get_history_text()
        avg_confidence = sum(scores) / len(scores)

        # Build messages for the LLM
        messages = [
            SystemMessage(content=self._build_system_prompt()),
            HumanMessage(content=self._build_user_prompt(question, context, history)),
        ]

        # Call the Groq LLM
        try:
            response = await self.llm.ainvoke(messages)
            answer = response.content
        except Exception as e:
            # Graceful error handling — don't expose raw errors to users
            print(f"[RAG] LLM error: {e}")
            answer = (
                "I apologize, but I'm experiencing a temporary technical issue. "
                "Please try again in a moment. If the problem persists, "
                "please contact us at info@mysoftheaven.com."
            )

        # Store the exchange in session memory for follow-up context
        session.add_exchange(question, answer)

        return {
            "response": answer,
            "sources": sources,
            "confidence": round(avg_confidence, 3),
            "is_fallback": False,
        }

    def clear_session(self, session_id: str) -> bool:
        """Clear conversation history for a session. Returns True if session existed."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            return True
        return False
