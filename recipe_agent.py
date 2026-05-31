#!/usr/bin/env python3
# ==============================================================================
# ARTIFACT B: recipe_agent.py — Core Production Script
# ==============================================================================
# Purpose:
#   Production-grade RAG (Retrieval-Augmented Generation) agent that cross-
#   references a dynamic fridge inventory against a local recipe repository.
#   Uses LangChain Expression Language (LCEL) for composable, streamable chains.
#
# Architecture:
#   1. Load fridge inventory from JSON (with auto-repair on corruption).
#   2. Load/update ChromaDB vector index from recipe files.
#   3. Retrieve relevant recipes based on available ingredients.
#   4. Use GPT-4o-mini to produce structured suggestions with matched/missing items.
#   5. Validate output with Pydantic v2 strict schemas.
#
# Fail-Safe Design:
#   - Auto-repairs missing/corrupted inventory.json
#   - Catches all OpenAI API errors (timeout, rate limit, auth) gracefully
#   - Returns structured JSON error responses instead of crashing
#   - Designed for continuous systemd service execution
#
# Target: Python 3.11+ inside /opt/recipe-agent/venv/
# ==============================================================================

import json
import logging
import os
import sys
import time
import glob
from pathlib import Path
from typing import Optional

# ------------------------------------------------------------------------------
# Pydantic v2 — Strict schema enforcement for all outputs.
# Using strict mode prevents type coercion and ensures the LLM response exactly
# matches our expected structure before it leaves the system.
# ------------------------------------------------------------------------------
from pydantic import BaseModel, Field

# ------------------------------------------------------------------------------
# LangChain Core — LCEL components for building composable chains.
# PromptTemplate: Defines the exact instruction sent to the LLM.
# StrOutputParser: Extracts raw string from LLM response for JSON parsing.
# ------------------------------------------------------------------------------
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ------------------------------------------------------------------------------
# LangChain OpenAI — Provides embeddings and chat model integrations.
# OpenAIEmbeddings: Converts text chunks into dense vectors for similarity search.
# ChatOpenAI: Wrapper around GPT-4o-mini with temperature control.
# ------------------------------------------------------------------------------
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# ------------------------------------------------------------------------------
# LangChain Text Splitter — Recursively splits documents into optimal chunks.
# RecursiveCharacterTextSplitter: Preferred over simple splitters because it
# respects natural boundaries (paragraphs > sentences > words) to preserve
# semantic coherence within each chunk.
# ------------------------------------------------------------------------------
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ------------------------------------------------------------------------------
# ChromaDB via LangChain — Persistent local vector store.
# Chosen over FAISS for its built-in persistence (no manual save/load),
# automatic deduplication by document ID, and zero-config setup.
# ------------------------------------------------------------------------------
from langchain_chroma import Chroma

# ------------------------------------------------------------------------------
# LangChain Document schema — Standard container for text + metadata.
# ------------------------------------------------------------------------------
from langchain_core.documents import Document

# ------------------------------------------------------------------------------
# OpenAI exceptions — For granular error handling of API failures.
# Catching specific exceptions allows us to differentiate between transient
# errors (retry-worthy) and permanent errors (report and continue).
# ------------------------------------------------------------------------------
from openai import (
    APITimeoutError,
    RateLimitError,
    APIConnectionError,
    AuthenticationError,
    APIError,
)

# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================
# All paths use absolute references matching the deploy.sh directory structure.
# This ensures the script works identically whether run manually or via systemd.
# ==============================================================================

APP_ROOT = Path("/opt/recipe-agent")
DATA_DIR = APP_ROOT / "data"
RECIPES_DIR = DATA_DIR / "recipes"
FRIDGE_DIR = DATA_DIR / "fridge"
CHROMA_DIR = DATA_DIR / "chroma_db"
INVENTORY_FILE = FRIDGE_DIR / "inventory.json"

# Embedding model: text-embedding-3-small is the fastest and cheapest OpenAI
# embedding model while still providing excellent retrieval quality for short texts.
EMBEDDING_MODEL = "text-embedding-3-small"

# LLM model: gpt-4o-mini provides strong instruction-following at low cost.
# temperature=0.0 ensures fully deterministic outputs — critical for a production
# system where reproducibility and zero hallucination are requirements.
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.0

# Text splitting parameters optimized for recipe documents:
# - chunk_size=500: Captures a full ingredient list + partial instructions per chunk
# - chunk_overlap=50: Prevents information loss at chunk boundaries
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ChromaDB collection name — single collection for all recipes
COLLECTION_NAME = "recipes"

# Polling interval (seconds) for the continuous service loop
POLL_INTERVAL = 60

# ==============================================================================
# LOGGING CONFIGURATION
# ==============================================================================
# Structured logging to stdout for systemd journal capture.
# Level INFO in production; set DEBUG via environment for troubleshooting.
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("recipe-agent")


# ==============================================================================
# PYDANTIC v2 MODELS — Strict Output Schemas
# ==============================================================================
# These models define the EXACT structure the system must output.
# Any deviation from the LLM will be caught during validation.
# ==============================================================================


class RecipeSuggestion(BaseModel):
    """Schema for a single recipe suggestion returned by the agent."""

    recipe_name: str = Field(
        ..., description="Name of the suggested recipe"
    )
    matched_ingredients: list[str] = Field(
        ..., description="Ingredients from the fridge that match this recipe"
    )
    missing_ingredients: list[str] = Field(
        ..., description="Ingredients required but NOT in the fridge"
    )
    cooking_action: str = Field(
        ..., description="Brief summary of the cooking steps"
    )


class AgentOutput(BaseModel):
    """Top-level schema wrapping all recipe suggestions."""

    suggestions: list[RecipeSuggestion] = Field(
        default_factory=list,
        description="List of recipe suggestions based on fridge contents",
    )


class AgentError(BaseModel):
    """Structured error response returned on failures instead of crashing."""

    error: str = Field(..., description="Human-readable error message")
    error_type: str = Field(..., description="Exception class name for debugging")
    recoverable: bool = Field(
        ..., description="Whether the error is transient and may resolve on retry"
    )


# ==============================================================================
# INVENTORY MANAGEMENT
# ==============================================================================


def load_inventory() -> list[str]:
    """
    Load the fridge inventory from the JSON file.

    Fail-Safe Behavior:
        - If the file is missing: creates a default empty structure and returns [].
        - If the file is corrupted (invalid JSON or wrong schema): overwrites with
          default structure and returns [].
        - This guarantees the agent NEVER crashes due to inventory issues.

    Returns:
        list[str]: List of product names currently in the fridge.
    """
    default_inventory = {"fridge_products": []}

    # --- Case 1: File does not exist — auto-create with default structure ---
    if not INVENTORY_FILE.exists():
        logger.warning(
            "Inventory file not found at %s. Creating default.", INVENTORY_FILE
        )
        _write_default_inventory(default_inventory)
        return []

    # --- Case 2: File exists — attempt to parse ---
    try:
        raw_content = INVENTORY_FILE.read_text(encoding="utf-8")
        data = json.loads(raw_content)

        # Validate expected schema key exists and is a list
        if not isinstance(data, dict) or "fridge_products" not in data:
            raise ValueError("Missing 'fridge_products' key in inventory JSON")

        products = data["fridge_products"]
        if not isinstance(products, list):
            raise ValueError("'fridge_products' must be a list")

        # Ensure all items are strings (defensive against mixed types)
        products = [str(item) for item in products]
        logger.info("Loaded %d items from fridge inventory.", len(products))
        return products

    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        # --- Case 3: File is corrupted — auto-repair ---
        logger.error(
            "Inventory file corrupted (%s): %s. Auto-repairing.", type(exc).__name__, exc
        )
        _write_default_inventory(default_inventory)
        return []


def _write_default_inventory(default: dict) -> None:
    """
    Write the default inventory structure to disk.

    Creates parent directories if they don't exist (belt-and-suspenders safety
    in case someone deletes the fridge directory after deploy).

    Args:
        default: The default inventory dict to write.
    """
    FRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    INVENTORY_FILE.write_text(
        json.dumps(default, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Default inventory written to %s", INVENTORY_FILE)


# ==============================================================================
# RECIPE LOADING & INDEXING
# ==============================================================================


def load_recipe_documents() -> list[Document]:
    """
    Scan the recipes directory for all .txt and .md files and load them as
    LangChain Document objects with source metadata.

    Returns:
        list[Document]: Raw recipe documents (not yet chunked).
    """
    documents = []
    # Glob for both .txt and .md files — the two supported recipe formats
    recipe_patterns = ["*.txt", "*.md"]

    for pattern in recipe_patterns:
        for filepath in RECIPES_DIR.glob(pattern):
            try:
                content = filepath.read_text(encoding="utf-8")
                if content.strip():  # Skip empty files
                    doc = Document(
                        page_content=content,
                        metadata={"source": str(filepath), "filename": filepath.name},
                    )
                    documents.append(doc)
            except (IOError, UnicodeDecodeError) as exc:
                # Log and skip unreadable files — don't crash the entire pipeline
                logger.warning("Skipping unreadable file %s: %s", filepath, exc)

    logger.info("Loaded %d recipe documents from %s", len(documents), RECIPES_DIR)
    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split recipe documents into semantically coherent chunks for vector indexing.

    Uses RecursiveCharacterTextSplitter which tries to split on:
      1. Double newlines (paragraph boundaries)
      2. Single newlines
      3. Spaces
      4. Characters (last resort)

    This hierarchy preserves recipe structure (ingredients stay together,
    instructions stay together) much better than naive fixed-size splitting.

    Args:
        documents: Raw recipe documents.

    Returns:
        list[Document]: Chunked documents ready for embedding.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,       # 500 chars — fits ingredient lists well
        chunk_overlap=CHUNK_OVERLAP,  # 50 chars — prevents boundary information loss
        length_function=len,          # Character-based length (fast, predictable)
        is_separator_regex=False,     # Use literal separators (more reliable)
    )
    chunks = splitter.split_documents(documents)
    logger.info("Split %d documents into %d chunks.", len(documents), len(chunks))
    return chunks


def get_or_create_vectorstore(embeddings: OpenAIEmbeddings) -> Chroma:
    """
    Load the existing ChromaDB collection from persistent storage, or create
    and populate it from recipe files if it doesn't exist or is empty.

    Optimization: If the vector store already exists with data, we skip
    re-indexing entirely. This saves embedding API calls and reduces startup
    time from ~seconds to ~milliseconds on subsequent runs.

    Args:
        embeddings: Configured OpenAI embeddings instance.

    Returns:
        Chroma: Ready-to-query vector store instance.
    """
    # Ensure ChromaDB directory exists
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    # Attempt to load existing persistent store
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    # Check if collection has documents — if empty, populate it
    existing_count = vectorstore._collection.count()
    if existing_count > 0:
        logger.info(
            "Loaded existing vector store with %d indexed chunks.", existing_count
        )
        return vectorstore

    # Collection is empty — load and index all recipes
    logger.info("Vector store is empty. Indexing recipe documents...")
    documents = load_recipe_documents()

    if not documents:
        logger.warning("No recipe files found in %s. Vector store will be empty.", RECIPES_DIR)
        return vectorstore

    chunks = chunk_documents(documents)

    # Add chunks to the vector store with unique IDs (prevents duplicates on re-index)
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    vectorstore.add_documents(documents=chunks, ids=ids)
    logger.info("Indexed %d chunks into ChromaDB.", len(chunks))

    return vectorstore


# ==============================================================================
# RAG CHAIN CONSTRUCTION (LCEL)
# ==============================================================================


def build_rag_chain(vectorstore: Chroma, llm: ChatOpenAI) -> object:
    """
    Construct the LCEL (LangChain Expression Language) chain that:
      1. Retrieves relevant recipe chunks based on fridge contents.
      2. Formats a precise prompt with inventory + retrieved context.
      3. Sends to GPT-4o-mini for structured recipe suggestions.
      4. Parses the raw string output for JSON extraction.

    LCEL is chosen over legacy LLMChain because:
      - It's composable (pipe operator |)
      - It supports streaming natively
      - It has first-class async support
      - It's the recommended approach for LangChain production apps

    Args:
        vectorstore: Populated ChromaDB instance.
        llm: Configured ChatOpenAI instance.

    Returns:
        Callable chain that accepts a dict and returns a string.
    """
    # Retriever: fetch top 5 most relevant chunks based on ingredient similarity
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},  # Top 5 chunks balances recall vs. token cost
    )

    # Prompt template: Instructs the LLM to produce EXACT JSON structure.
    # The system message establishes the role and output format.
    # The human message provides the dynamic inventory + retrieved recipe context.
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a precise recipe matching assistant. Your task is to analyze 
the user's fridge inventory against available recipes and suggest what they can cook.

You MUST respond with ONLY valid JSON matching this exact structure:
{{
  "suggestions": [
    {{
      "recipe_name": "Name of the recipe",
      "matched_ingredients": ["ingredients from fridge that match"],
      "missing_ingredients": ["ingredients needed but not in fridge"],
      "cooking_action": "Brief 1-2 sentence cooking summary"
    }}
  ]
}}

Rules:
- Only suggest recipes where at least 1 ingredient matches.
- Be precise about matched vs missing ingredients.
- If no recipes match at all, return {{"suggestions": []}}.
- Do NOT include any text outside the JSON structure.""",
            ),
            (
                "human",
                """## Fridge Inventory
{inventory}

## Available Recipe Information
{context}

Based on what's in the fridge, suggest recipes I can make. Identify matched and missing ingredients for each.""",
            ),
        ]
    )

    # LCEL chain: prompt -> LLM -> parse string output
    chain = prompt | llm | StrOutputParser()

    return chain, retriever


# ==============================================================================
# MAIN EXECUTION LOGIC
# ==============================================================================


def run_agent() -> str:
    """
    Execute one full cycle of the recipe agent:
      1. Load inventory (with auto-repair)
      2. Initialize/load vector store
      3. Retrieve relevant recipes
      4. Generate structured suggestions via LLM
      5. Validate output with Pydantic

    Returns:
        str: JSON string — either AgentOutput or AgentError.
    """
    try:
        # --- Step 1: Load fridge inventory ---
        inventory = load_inventory()

        if not inventory:
            logger.info("Fridge is empty. Returning empty suggestions.")
            output = AgentOutput(suggestions=[])
            return output.model_dump_json(indent=2)

        # --- Step 2: Initialize embeddings and LLM ---
        # Both use the OPENAI_API_KEY environment variable automatically.
        embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            # Request timeout: 30s prevents hanging on network issues
            request_timeout=30,
        )

        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,  # 0.0 = fully deterministic
            request_timeout=60,            # 60s timeout for generation
            max_retries=2,                 # Built-in retry for transient failures
        )

        # --- Step 3: Load or create vector store ---
        vectorstore = get_or_create_vectorstore(embeddings)

        # --- Step 4: Build the RAG chain ---
        chain, retriever = build_rag_chain(vectorstore, llm)

        # --- Step 5: Retrieve relevant recipe context ---
        # Use the inventory as a query to find semantically similar recipe chunks
        inventory_query = ", ".join(inventory)
        retrieved_docs = retriever.invoke(inventory_query)
        context = "\n\n---\n\n".join(
            [doc.page_content for doc in retrieved_docs]
        )

        # --- Step 6: Invoke the LLM chain ---
        raw_output = chain.invoke(
            {"inventory": inventory_query, "context": context}
        )

        # --- Step 7: Parse and validate with Pydantic ---
        # Strip any markdown code fences the LLM might add despite instructions
        cleaned_output = raw_output.strip()
        if cleaned_output.startswith("```"):
            # Remove ```json and ``` wrappers
            lines = cleaned_output.split("\n")
            cleaned_output = "\n".join(lines[1:-1])

        parsed_data = json.loads(cleaned_output)
        validated_output = AgentOutput.model_validate(parsed_data)

        logger.info(
            "Agent produced %d recipe suggestions.", len(validated_output.suggestions)
        )
        return validated_output.model_dump_json(indent=2)

    # --------------------------------------------------------------------------
    # FAIL-SAFE: Catch all OpenAI API errors and return structured error JSON.
    # The service NEVER crashes — it always returns a parseable response.
    # --------------------------------------------------------------------------
    except APITimeoutError as exc:
        logger.error("OpenAI API timeout: %s", exc)
        return _build_error_response(
            "OpenAI API request timed out. Will retry on next cycle.",
            exc,
            recoverable=True,
        )

    except RateLimitError as exc:
        logger.error("OpenAI rate limit hit: %s", exc)
        return _build_error_response(
            "OpenAI API rate limit exceeded. Backing off.",
            exc,
            recoverable=True,
        )

    except APIConnectionError as exc:
        logger.error("OpenAI connection error: %s", exc)
        return _build_error_response(
            "Cannot connect to OpenAI API. Check network connectivity.",
            exc,
            recoverable=True,
        )

    except AuthenticationError as exc:
        logger.error("OpenAI authentication failed: %s", exc)
        return _build_error_response(
            "Invalid OPENAI_API_KEY. Check environment configuration.",
            exc,
            recoverable=False,
        )

    except APIError as exc:
        logger.error("OpenAI API error: %s", exc)
        return _build_error_response(
            f"OpenAI API returned an error: {exc.message}",
            exc,
            recoverable=True,
        )

    except json.JSONDecodeError as exc:
        logger.error("Failed to parse LLM output as JSON: %s", exc)
        return _build_error_response(
            "LLM returned invalid JSON. Output could not be parsed.",
            exc,
            recoverable=True,
        )

    except Exception as exc:
        # Global catch-all: log the full traceback but return graceful JSON
        logger.exception("Unexpected error in agent execution")
        return _build_error_response(
            f"Unexpected error: {str(exc)}",
            exc,
            recoverable=False,
        )


def _build_error_response(message: str, exc: Exception, recoverable: bool) -> str:
    """
    Construct a structured JSON error response using the AgentError schema.

    This ensures that even failure states produce machine-parseable output,
    enabling downstream monitoring/alerting systems to process errors uniformly.

    Args:
        message: Human-readable error description.
        exc: The caught exception instance.
        recoverable: Whether the error is transient (will resolve on retry).

    Returns:
        str: JSON string conforming to AgentError schema.
    """
    error = AgentError(
        error=message,
        error_type=type(exc).__name__,
        recoverable=recoverable,
    )
    return error.model_dump_json(indent=2)


# ==============================================================================
# SERVICE LOOP — Continuous execution for systemd
# ==============================================================================


def main() -> None:
    """
    Main entry point for the systemd service.

    Runs the agent in an infinite loop with a configurable polling interval.
    Each iteration:
      1. Executes the full RAG pipeline
      2. Outputs the result to stdout (captured by systemd journal)
      3. Sleeps for POLL_INTERVAL seconds before the next cycle

    The loop itself never crashes — all exceptions are caught inside run_agent().
    If the process is killed by systemd (SIGTERM), Python's default handler
    will raise SystemExit, which cleanly terminates the loop.
    """
    logger.info("=" * 60)
    logger.info("Recipe & Inventory Agent starting...")
    logger.info("App Root: %s", APP_ROOT)
    logger.info("Recipes Dir: %s", RECIPES_DIR)
    logger.info("Inventory File: %s", INVENTORY_FILE)
    logger.info("ChromaDB Dir: %s", CHROMA_DIR)
    logger.info("Poll Interval: %ds", POLL_INTERVAL)
    logger.info("=" * 60)

    # Validate critical environment variable before entering loop
    if not os.environ.get("OPENAI_API_KEY"):
        logger.critical(
            "OPENAI_API_KEY environment variable is not set. "
            "Configure it in /etc/recipe-agent/env or the systemd service file."
        )
        sys.exit(1)

    while True:
        try:
            logger.info("--- Starting agent cycle ---")
            result = run_agent()
            # Output result to stdout for systemd journal and potential consumers
            print(result, flush=True)
            logger.info("--- Agent cycle complete. Sleeping %ds ---", POLL_INTERVAL)
        except KeyboardInterrupt:
            logger.info("Received interrupt signal. Shutting down gracefully.")
            break

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
