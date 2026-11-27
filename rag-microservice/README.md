# ProofSense: AI Fact-Checking Engine

ProofSense is an Agentic AI system that verifies claims against user-uploaded documents and returns structured JSON evidence, including a verdict, reasoning, exact quotes, and source metadata.

## Tech stack

- **Groq** for language-model inference.
- **Qdrant** for managed vector storage (ChromaDB is available for local development).
- **Streamlit** for the user interface.

## Features

- JWT bearer authentication with one-hour access tokens and SQLite-backed accounts.
- ChromaDB for local development or managed Qdrant Cloud for shared vector storage, with per-user filters.
- PDF, TXT, DOCX, and CSV ingestion with source citations.
- Evidence-grounded follow-up answers with conversation history kept in the Streamlit session.
- ProofSense Streamlit interface and Docker Compose deployment.
- Local Hugging Face embeddings and Groq-powered language-model responses.

## Local setup

Requires Python 3.10+ and a [Groq API key](https://console.groq.com/).

```powershell
cd rag-microservice
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GROQ_API_KEY = "your-groq-api-key"
$env:JWT_SECRET_KEY = (& python -c "import secrets; print(secrets.token_urlsafe(48))")
```

In one terminal, start the API:

```powershell
uvicorn app.main:app --reload
```

In another terminal, start the ProofSense UI:

```powershell
streamlit run frontend.py
```

Open `http://localhost:8501`. Choose **Create account** to register; the same credentials can be used to log in later. Use `BACKEND_URL` (or the legacy `API_URL`) to point the UI at a non-local API (default `http://localhost:8000`).

The API is also available at `http://localhost:8000/docs`. `POST /register` (`/auth/register`) and `POST /login` (`/auth/login`) accept JSON `{ "username": "...", "password": "..." }` and return a bearer token. Authenticated requests to `POST /ingest`, `POST /query`, `POST /verify`, and `POST /followup` require `Authorization: Bearer <token>`. ProofSense sends a single claim field to `/verify`; the endpoint retrieves the signed-in user's top five chunks and returns a JSON verdict, reasoning, exact evidence quotes, and source/page metadata. Follow-up requests use `POST /followup` with a question and prior messages, for example `{ "question": "What evidence supports this?", "chat_history": [{ "role": "user", "content": "Verify this claim: ..." }, { "role": "assistant", "content": "Verdict and retrieved evidence..." }] }`. Roles are `user` or `assistant`; the frontend keeps this history in `st.session_state` and sends it back for each follow-up. The API rebuilds LangChain conversation memory from the supplied history per request; it does not persist chat history on the server.

Set `JWT_SECRET_KEY` to a random secret of at least 32 characters. Do not use a development secret in production. Account data defaults to `auth.db`; vector data defaults to `chroma_db`. Override their locations with `AUTH_DB_PATH` and `CHROMA_DB_DIR`.

## Managed Qdrant Cloud

The default `VECTOR_STORE=chroma` keeps local development unchanged. To use [Qdrant Cloud](https://cloud.qdrant.io/), create a cluster and add its URL and API key to the ignored local `.env` file:

```dotenv
VECTOR_STORE=qdrant
QDRANT_URL=https://2c15222f-aded-4b18-ad91-4cf046c9cf8a.us-east-1-1.aws.cloud.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key
QDRANT_COLLECTION_NAME=rag_documents
```

Restart the API after changing these settings. The application creates the collection on first use using the configured embedding dimensions, cosine distance, and a payload index for user namespace filtering. All API replicas must use the same Qdrant cluster, collection name, embedding model, and `JWT_SECRET_KEY`. Re-ingest documents after switching from Chroma; existing vectors are not migrated automatically.

Qdrant provides shared vector storage, but the current account store is SQLite. For multiple API replicas to share user accounts as well, move accounts to a shared database such as PostgreSQL.

## Cloud deployment

The backend Dockerfile runs the FastAPI service on port `8000`. Deploy the backend repository to Render as a Docker Web Service, then set these environment variables in the Render dashboard:

```text
VECTOR_STORE=qdrant
QDRANT_URL=https://2c15222f-aded-4b18-ad91-4cf046c9cf8a.us-east-1-1.aws.cloud.qdrant.io
QDRANT_API_KEY=<set securely in the Render dashboard>
QDRANT_COLLECTION_NAME=rag_documents
GROQ_API_KEY=<set securely in the Render dashboard>
JWT_SECRET_KEY=<a random secret of at least 32 characters>
AUTH_DB_PATH=/var/data/auth.db
```

Attach a persistent Render disk mounted at `/var/data` for SQLite account data. Without persistent storage, user accounts are lost when the service's filesystem is replaced. Set the Render service port to `8000`. Keep API keys and JWT secrets in Render's environment settings, never in source control. Re-ingest documents after moving from Chroma; existing local vectors are not copied to Qdrant.

Deploy the Streamlit frontend repository ([Rag-Microservice-Frontend-](https://github.com/yashbroyadav2506-commits/Rag-Microservice-Frontend-)) separately to Streamlit Community Cloud, selecting `frontend.py` as the app file. The backend exposes authenticated `/verify` and `/followup` endpoints for claim checks and evidence-based follow-up questions. In the app's **Settings → Secrets**, set:

```toml
BACKEND_URL = "https://<your-render-service>.onrender.com"
```

The frontend also accepts `BACKEND_URL` as an environment variable and continues to support `API_URL` for existing deployments. Use the Render service's public HTTPS URL with no trailing slash.

## Docker Compose

Set `JWT_SECRET_KEY` and `GROQ_API_KEY` in the shell or a `.env` file, then run:

```powershell
docker compose up --build
```

The API is available at `http://localhost:8000` and the UI at `http://localhost:8501`. In default Chroma mode, Docker stores vector data and account data in the local `data` directory. Set the Qdrant variables above in `.env` to select Qdrant for the API container.

## Document namespaces

Uploaded chunks are tagged with the authenticated user's immutable ID; retrieval always filters by that ID. Documents already present in an older, unscoped ChromaDB are not visible to any account. Re-ingest those documents after creating an account to make them available.
