#!/usr/bin/env bash
# ==============================================================================
# ARTIFACT A: deploy.sh — Automated Provisioning Script
# ==============================================================================
# Purpose:
#   This script fully provisions a fresh Debian 12 / Ubuntu Server 24.04 LTS
#   machine to run the Recipe & Inventory Agent. It is idempotent — safe to
#   re-run without causing damage to existing data or configurations.
#
# Target: Proxmox VE guest VM with persistent storage.
# Runtime: Execute as root (or via sudo) once after VM creation.
# ==============================================================================

# ------------------------------------------------------------------------------
# STRICT MODE — halt immediately on any error, undefined variable, or pipe fail.
# This prevents partial deployments that leave the system in an inconsistent state.
# ------------------------------------------------------------------------------
set -euo pipefail

# ------------------------------------------------------------------------------
# CONSTANTS — Centralized path definitions matching the Storage Architecture spec.
# Using constants avoids typos and makes future path changes a single-line edit.
# ------------------------------------------------------------------------------
APP_ROOT="/opt/recipe-agent"                    # Main application root directory
DATA_DIR="${APP_ROOT}/data"                     # Parent for all persistent data
RECIPES_DIR="${DATA_DIR}/recipes"               # Recipe files (*.txt, *.md)
FRIDGE_DIR="${DATA_DIR}/fridge"                 # Fridge inventory storage
CHROMA_DIR="${DATA_DIR}/chroma_db"             # ChromaDB persistent vector store
VENV_DIR="${APP_ROOT}/venv"                     # Python virtual environment
INVENTORY_FILE="${FRIDGE_DIR}/inventory.json"   # Dynamic fridge inventory JSON

# ------------------------------------------------------------------------------
# STEP 1: System Package Installation
# ------------------------------------------------------------------------------
# Update package lists to ensure we fetch the latest available versions.
# Install only the minimal set of packages required:
#   - python3-pip:        Python package installer (needed for pip inside venv)
#   - python3-venv:       Provides the `venv` module for isolated environments
#   - build-essential:    C/C++ compiler toolchain required by ChromaDB's native
#                         dependencies (hnswlib) during wheel compilation
# ------------------------------------------------------------------------------
echo "[1/6] Updating package lists and installing system dependencies..."
apt-get update -qq
apt-get install -y --no-install-recommends \
    python3-pip \
    python3-venv \
    build-essential

# ------------------------------------------------------------------------------
# STEP 2: Directory Structure Creation
# ------------------------------------------------------------------------------
# Create the full directory tree in a single command using -p (no error if exists).
# Permissions set to 755:
#   - Owner (root/service user): full read/write/execute
#   - Group & Others: read/execute only (security best practice for services)
# ------------------------------------------------------------------------------
echo "[2/6] Creating application directory structure..."
mkdir -p "${RECIPES_DIR}" "${FRIDGE_DIR}" "${CHROMA_DIR}"
chmod -R 755 "${APP_ROOT}"

# ------------------------------------------------------------------------------
# STEP 3: Python Virtual Environment Setup
# ------------------------------------------------------------------------------
# Isolating Python dependencies in a venv prevents conflicts with system packages
# and ensures reproducible deployments. The venv is only created if it does not
# already exist (idempotency safeguard).
# ------------------------------------------------------------------------------
echo "[3/6] Setting up Python virtual environment..."
if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv "${VENV_DIR}"
fi

# Activate the virtual environment for the remainder of this script
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

# ------------------------------------------------------------------------------
# STEP 4: Python Dependency Installation
# ------------------------------------------------------------------------------
# Install the exact set of libraries required by the agent:
#   - langchain:          Core orchestration framework for LLM chains
#   - langchain-openai:   OpenAI-specific integrations (embeddings + chat models)
#   - langchain-chroma:   LangChain integration for ChromaDB vector store
#   - chromadb:           Local persistent vector database for RAG retrieval
#   - pydantic:           v2 strict schema validation for all JSON outputs
#   - openai:             Official OpenAI SDK (transitive dep, pinned for clarity)
#
# --upgrade ensures we always get the latest compatible versions on re-runs.
# --quiet reduces log noise in production provisioning.
# ------------------------------------------------------------------------------
echo "[4/6] Installing Python dependencies into virtual environment..."
pip install --upgrade --quiet \
    langchain \
    langchain-openai \
    langchain-chroma \
    chromadb \
    pydantic \
    openai

# ------------------------------------------------------------------------------
# STEP 5: Boilerplate Inventory File
# ------------------------------------------------------------------------------
# Create a default empty inventory.json ONLY if one does not already exist.
# This prevents the agent from crashing on first run due to a missing file.
# The structure matches the spec: {"fridge_products": []}
# ------------------------------------------------------------------------------
echo "[5/6] Initializing default inventory file..."
if [ ! -f "${INVENTORY_FILE}" ]; then
    cat > "${INVENTORY_FILE}" <<'EOF'
{
  "fridge_products": []
}
EOF
    chmod 644 "${INVENTORY_FILE}"
fi

# ------------------------------------------------------------------------------
# STEP 6: Sample Recipe File
# ------------------------------------------------------------------------------
# Provide a sample recipe so the RAG pipeline has at least one document to index
# on first run. Without this, ChromaDB would have an empty collection, and the
# agent would return zero results — confusing for initial validation.
# ------------------------------------------------------------------------------
echo "[6/6] Creating sample recipe file..."
SAMPLE_RECIPE="${RECIPES_DIR}/sample_pasta_carbonara.md"
if [ ! -f "${SAMPLE_RECIPE}" ]; then
    cat > "${SAMPLE_RECIPE}" <<'EOF'
# Pasta Carbonara

## Ingredients
- 400g spaghetti
- 200g guanciale (or pancetta)
- 4 egg yolks
- 100g Pecorino Romano cheese (grated)
- Black pepper (freshly ground)
- Salt (for pasta water)

## Instructions
1. Bring a large pot of salted water to a boil. Cook spaghetti until al dente.
2. Cut guanciale into small strips. Fry in a pan over medium heat until crispy.
3. In a bowl, whisk egg yolks with grated Pecorino and generous black pepper.
4. Drain pasta, reserving 1 cup of pasta water.
5. Toss hot pasta with guanciale (off heat) then quickly mix in egg/cheese mixture.
6. Add pasta water a tablespoon at a time to reach creamy consistency.
7. Serve immediately with extra Pecorino and black pepper on top.

## Notes
- Never use cream — authentic carbonara gets its creaminess from eggs and cheese.
- Work quickly off heat to avoid scrambling the eggs.
EOF
    chmod 644 "${SAMPLE_RECIPE}"
fi

# ------------------------------------------------------------------------------
# COMPLETION SUMMARY
# ------------------------------------------------------------------------------
echo ""
echo "=============================================="
echo " DEPLOYMENT COMPLETE"
echo "=============================================="
echo " App Root:      ${APP_ROOT}"
echo " Virtual Env:   ${VENV_DIR}"
echo " Recipes Dir:   ${RECIPES_DIR}"
echo " Inventory:     ${INVENTORY_FILE}"
echo " ChromaDB:      ${CHROMA_DIR}"
echo ""
echo " Next steps:"
echo "   1. Copy recipe_agent.py to ${APP_ROOT}/"
echo "   2. Set OPENAI_API_KEY in /etc/recipe-agent/env"
echo "   3. Install recipe-agent.service to /etc/systemd/system/"
echo "   4. Run: systemctl daemon-reload && systemctl enable --now recipe-agent"
echo "=============================================="
