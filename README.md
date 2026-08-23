# SAP Document Assistant

An intelligent **SAP Document Question-Answering System** built with **LangChain, Retrieval-Augmented Generation (RAG), ChromaDB, HuggingFace Embeddings, Groq LLM, SQLAlchemy, and Streamlit**.

The application connects SAP project documents from Google Drive, processes and organizes their content, creates searchable vector embeddings, and allows users to interact with their documents through a conversational interface.

---

## Overview

SAP projects often contain large amounts of technical and functional documentation distributed across modules, folders, subfolders, and different file formats.

The SAP Document Assistant provides a centralized conversational interface where users can select an SAP module and ask natural-language questions about its documents.

The system uses a RAG pipeline to retrieve relevant information before generating a grounded response.

---

## Key Features

- Google Drive document ingestion
- SAP module-wise document organization
- Recursive folder and subfolder processing
- PDF, DOCX, and XLSX document support
- ZIP archive processing
- Nested ZIP handling
- Dynamic metadata extraction
- Structure-aware document chunking
- Local HuggingFace embeddings
- Persistent ChromaDB vector storage
- Module-filtered semantic retrieval
- Retrieval-Augmented Generation (RAG)
- LangChain-based LLM pipeline
- Groq LLM integration
- Context-aware follow-up questions
- Multiple isolated chat sessions
- Conversation memory per session
- Source document references
- Streamlit conversational UI
- Technical and functional document support

---

## System Architecture

```text
Google Drive
     │
     ▼
SAP Module Folders
     │
     ▼
Recursive Document Loader
     │
     ├── PDF
     ├── DOCX
     ├── XLSX
     └── ZIP / Nested ZIP
     │
     ▼
Metadata Extraction & Attachment
     │
     ▼
Structure-Aware Chunking
     │
     ▼
HuggingFace Embeddings
all-MiniLM-L6-v2
     │
     ▼
ChromaDB Vector Store
     │
     ▼
Module-Filtered Retrieval
     │
     ▼
Relevant Document Context
     │
     ▼
LangChain RAG Pipeline
     │
     ▼
Groq LLM
     │
     ▼
Grounded Answer + Sources
     │
     ▼
Streamlit Chat Interface
```

---

## RAG Workflow

### 1. Document Ingestion

The application connects to Google Drive using read-only access and processes SAP module folders recursively.

Supported document types include:

- `.pdf`
- `.docx`
- `.xlsx`
- `.zip`

ZIP archives can contain additional supported documents and nested archives.

### 2. Metadata Processing

Document metadata is extracted and attached to LangChain documents before chunking.

Metadata may include document-specific fields such as:

- WRICEF ID
- Object Type
- Module Name
- Form
- Program
- T-Code
- Project Code
- Complexity

The pipeline also preserves system metadata such as:

- Folder name
- Subfolder path
- File name
- File type
- File path
- Document type
- Section information
- ZIP information

The architecture supports dynamic metadata rather than relying only on a fixed set of fields.

### 3. Meaningful Chunking

Documents are converted into meaningful LangChain chunks while preserving their original metadata and document structure.

This helps maintain relationships such as:

```text
File
  ↓
Metadata
  ↓
Section / Heading
  ↓
Content
  ↓
Chunk
```

### 4. Embedding Generation

Each chunk is converted into a semantic vector using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embeddings are generated locally through LangChain's HuggingFace integration.

### 5. Vector Storage

Document chunks and their metadata are stored persistently in **ChromaDB**.

```text
Chunk Content
     ↓
Embedding

Chunk Metadata
     ↓
Document Identity + Structure
```

### 6. Retrieval

When a user asks a document-related question:

1. The current SAP module is identified.
2. The question is analyzed.
3. Relevant document information is retrieved from the selected module.
4. Retrieved sections and metadata are organized into context.
5. The context is supplied to the LLM.

This keeps retrieval scoped to the user's selected SAP module.

### 7. Answer Generation

LangChain combines the user question with retrieved SAP document context and sends it to the configured Groq model.

The assistant is instructed to answer from the supplied document information and avoid inventing unavailable information.

Relevant source files can also be displayed with document answers.

---

## Conversation Memory

The application supports multiple independent chat sessions.

Each session maintains:

- Selected SAP module
- User messages
- Assistant responses
- Conversation history

Session isolation ensures that conversation history from one session is not used in another session.

Follow-up questions such as:

```text
Explain Solution Design.
```

followed by:

```text
Explain it in detail.
```

can use the current session context to understand the reference while performing fresh document retrieval when required.

---

## Request Routing

The assistant distinguishes between different request types:

```text
User Request
     │
     ├── Conversation
     │      └── Session Memory
     │
     ├── Document Question
     │      └── RAG Retrieval
     │
     └── Out of Scope
            └── Safe Response
```

This prevents simple greetings or conversation-related questions from unnecessarily triggering document retrieval.

---

## Streamlit Interface

The Streamlit interface provides:

- SAP module selector
- New conversation creation
- Recent conversation history
- Isolated sessions
- Active module indicator
- Chat-style interaction
- Structured document information
- Expandable source references
- Context-aware follow-up conversations

---

## Project Structure

```text
SAPDATA-CHATBOT/
│
├── chunking/
│   ├── __init__.py
│   └── text_splitter.py
│
├── database/
│   ├── __init__.py
│   ├── database.py
│   └── models.py
│
├── drive/
│   ├── __init__.py
│   ├── file_downloader.py
│   ├── folder_manager.py
│   ├── selected_folder_loader.py
│   └── zip_handler.py
│
├── embeddings/
│   ├── __init__.py
│   └── embedding.py
│
├── loaders/
│   ├── __init__.py
│   ├── document_loader.py
│   └── loader.py
│
├── memory/
│   ├── __init__.py
│   └── session_memory.py
│
├── metadata/
│   ├── __init__.py
│   ├── metadata_attacher.py
│   ├── metadata_builder.py
│   └── metadata_extractor.py
│
├── rag/
│   ├── __init__.py
│   └── rag_chain.py
│
├── retrieval/
│   ├── __init__.py
│   └── retriever.py
│
├── vectorstore/
│   ├── __init__.py
│   └── chroma_store.py
│
├── init_db.py
├── main.py
├── run_embedding.py
├── streamlit_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| AI Framework | LangChain |
| LLM Provider | Groq |
| Embeddings | HuggingFace |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Document Source | Google Drive |
| Database | SQLite / SQLAlchemy |
| Frontend | Streamlit |
| RAG | LangChain-based retrieval pipeline |

---

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd SAPDATA-CHATBOT
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Configuration

Create a `.env` file in the project root.

Example:

```env
GROQ_API_KEY=your_groq_api_key
MODEL_NAME=your_model_name

GOOGLE_DRIVE_FOLDER_ID=your_google_drive_folder_id
GOOGLE_ACCOUNT_FILE=credentials/your_service_account_file.json
```

> Never commit API keys, Google Drive IDs, service-account credentials, or other private configuration to GitHub.

---

## Google Drive Setup

The application uses a Google service account with read-only Google Drive access.

High-level setup:

1. Create a Google Cloud project.
2. Enable the Google Drive API.
3. Create a service account.
4. Generate its credential JSON file.
5. Store the JSON file inside the local `credentials/` directory.
6. Share the required Google Drive folder with the service account.
7. Configure the required values through `.env`.

---

## Prepare the Vector Database

Run the embedding pipeline:

```bash
python run_embedding.py
```

The pipeline processes SAP module folders and:

```text
Loads Documents
      ↓
Extracts Metadata
      ↓
Creates Chunks
      ↓
Generates Embeddings
      ↓
Stores Chunks in ChromaDB
```

---

## Run Backend Test

The backend can be tested independently using:

```bash
python main.py
```

This is useful for verifying retrieval, RAG responses, sessions, and document processing without the UI.

---

## Run the Application

Start the Streamlit interface:

```bash
streamlit run streamlit_app.py
```

Then open the local Streamlit application in your browser.

---

## Security

Sensitive and locally generated resources should not be committed to the repository.

The project `.gitignore` excludes resources such as:

```text
.env
credentials/
temp_files/
venv/
chroma_db/
*.db
__pycache__/
*.pyc
.vscode/
```

This protects:

- API keys
- Google service-account credentials
- SAP temporary document content
- Local vector databases
- Local application databases
- Development environment files

---

## Design Principles

The project follows several important principles:

- **Grounded answers:** document questions are answered using retrieved SAP information.
- **Module isolation:** retrieval is restricted to the selected SAP module.
- **Session isolation:** conversations remain independent.
- **Metadata preservation:** document identity and structure remain associated with chunks.
- **Source transparency:** relevant document sources can be shown with answers.
- **Security:** sensitive credentials and local SAP data remain outside Git version control.
- **Modularity:** ingestion, chunking, embeddings, retrieval, memory, RAG, and UI are separated into dedicated components.

---

## Future Improvements

Possible future extensions include:

- Role-based document access
- Authentication and user management
- Additional SAP modules
- Additional document formats
- Cloud-hosted vector databases
- Advanced retrieval and reranking
- Evaluation and observability
- Containerization with Docker
- Production deployment
- Enterprise database integration

---

## Author

**Sikander Hayat**

Computer Science | Generative AI | RAG | LangChain | AI Engineering