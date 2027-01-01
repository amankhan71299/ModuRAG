# Multimodal RAG Assistant

A Multimodal Retrieval-Augmented Generation (RAG) system built with Streamlit, LangChain, and Groq. This application allows users to upload PDF documents containing text, tables, and images, and ask questions about the contents. The system extracts diverse modalities, embeds them into a vector space, and uses both text and vision LLMs to provide context-aware answers.

---

## 🏛️ Architecture

The architecture is explicitly designed to handle multimodal data efficiently, strictly splitting into an **Indexing Phase** and a **Query Phase**.

```mermaid
graph TD
    %% Styling
    classDef source fill:#f5f5f5,stroke:#999,stroke-width:2px,color:#333
    classDef process fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#01579b
    classDef llm fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px,color:#4a148c
    classDef db fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#1b5e20
    classDef output fill:#fff8e1,stroke:#ffa000,stroke-width:2px,color:#ff6f00

    subgraph "INDEXING PHASE"
        DOC[📄 PDF Document]:::source
        INGEST[PyMuPDF Ingestion<br>rag/ingestion.py]:::process
        
        DOC --> INGEST
        
        TEXT[📝 Text Extractor]:::process
        TABLE[📊 Table Extractor<br>Pandas DataFrame]:::process
        IMG[🖼️ Image Extractor<br>Local Storage]:::process
        
        INGEST --> TEXT
        INGEST --> TABLE
        INGEST --> IMG
        
        VISION_SUM[🧠 Vision Summarization<br>qwen/qwen3.8-27b]:::llm
        IMG -->|Raw Image| VISION_SUM
        
        CHUNKS[Document Objects]:::process
        TEXT -->|Raw Text| CHUNKS
        TABLE -->|Markdown Table| CHUNKS
        VISION_SUM -->|Text Summary<br>+ Image Path| CHUNKS
        
        EMBED[🔢 Embeddings<br>all-MiniLM-L6-v2]:::process
        VS[(🌲 Pinecone<br>Vector Store)]:::db
        
        CHUNKS --> EMBED
        EMBED --> VS
    end

    subgraph "QUERY PHASE"
        USER[👤 User Query]:::source
        PIPE[⚙️ Pipeline Orchestrator<br>rag/pipeline.py]:::process
        
        USER --> PIPE
        
        RET[🔍 Retriever<br>k=5]:::process
        PIPE --> RET
        VS -.->|Vector Similarity| RET
        
        CTX[✂️ Context Builder<br>Token-bounded]:::process
        RET -->|Retrieved Docs| CTX
        
        TEXT_LLM[🤖 Text LLM<br>openai/gpt-oss-20b]:::llm
        VIS_LLM[👁️ Vision LLM<br>qwen/qwen3.8-27b]:::llm
        
        CTX -->|Standard Query<br>Text Context Only| TEXT_LLM
        CTX -->|Visual Keywords<br>Text Context + Base64 Images| VIS_LLM
        
        ANS[💡 Final Answer & Sources]:::output
        TEXT_LLM --> ANS
        VIS_LLM --> ANS
    end
```

---

## ⚙️ How the Multimodal RAG Pipeline Works

This project is not a standard text-based RAG. It explicitly handles tables and images alongside raw text to preserve complex document semantics.

### 1. Data Ingestion & Parsing
Users upload PDF files via the Streamlit interface (`app.py`), which are temporarily saved and passed to `rag/ingestion.py`. PyMuPDF (`fitz`) iterates through the PDF page by page to extract three distinct modalities concurrently:
- **Text:** Raw text is extracted and stored as a Langchain `Document`.
- **Tables:** Tables are identified using `fitz`, parsed into Pandas DataFrames, and converted to structured Markdown (`df.to_markdown()`). This prevents LLM confusion caused by raw whitespace-separated text.
- **Images:** Images are extracted and saved locally to an `extracted_images/` directory.

### 2. Vision Summarization
To make images semantically searchable, raw images are not embedded directly. Instead, `rag/vision.py` passes each extracted image to a Groq vision model (`qwen/qwen3.8-27b`) during ingestion. The model summarizes the visual information (e.g., extracting values from charts or mapping relationships in diagrams). This text summary becomes the chunk's content, while the local image path is preserved in the metadata.

### 3. Embeddings & Vector Store
The `sentence-transformers/all-MiniLM-L6-v2` HuggingFace embedding model (`rag/indexing.py`) generates vector representations for all chunks (text, markdown tables, and image summaries). These vectors are pushed to a Serverless Pinecone index on AWS `us-east-1`.

### 4. Query Processing & Retrieval
When a user asks a question, the orchestrator (`rag/pipeline.py`) calls the retriever (`rag/retrieval.py`). The Pinecone vector store performs a similarity search, returning the top 5 (`k=5`) most relevant chunks based on the query embedding.

### 5. Context Construction & Token Safety
`rag/llm.py` dynamically builds the prompt context (`build_bounded_context`). Because PDF extractions and Base64 images consume massive token allocations, this step implements a strict "token-bounding" mechanism. It estimates token usage and aggressively truncates or drops chunks to ensure the final payload remains safely under 6,000 tokens.

### 6. Dynamic LLM Routing
To optimize latency and cost, `rag/pipeline.py` intelligently routes the generation task:
- **Vision Pipeline:** If the question contains visual keywords (e.g., "graph", "chart", "image") **and** relevant image paths exist in the retrieved context, it uses `answer_with_vision`. Up to 3 local images are Base64-encoded and passed alongside the text context directly to the Vision LLM (`qwen/qwen3.8-27b`).
- **Text Pipeline:** Otherwise, it falls back to a standard text generation chain using `ChatGroq` with `openai/gpt-oss-20b`.

### 7. Evaluation & Metrics
Every successful query records runtime metrics—including retrieval latency, LLM inference time, total latency, and estimated prompt tokens. These are appended to `rag_metrics_optimized.jsonl`. A built-in dashboard (`rag/evaluation.py`) parses this JSONL file to visualize P50 and P95 latencies and token usage trends.

---

### 📊 Retrieval Optimization & Benchmark Evaluation

The Multimodal Retrieval-Augmented Generation (RAG) system was evaluated to understand how retrieval depth affects system performance, response latency, token consumption, and answer quality.

The evaluation compared four retrieval configurations (k = 3, 5, 8, 10) using a controlled benchmark setup. All experiments maintained the same benchmark questions, document collection, Pinecone namespace, embedding model, and LLM configuration to ensure consistency.

### ⚙️ Experimental Configuration
The following configuration was maintained throughout the evaluation:



| **Parameter** | **Configuration** |
| --- | --- |
| **Vector Database** | Pinecone |
| **Namespace** | `fy2026-demo-chunked` |
| **Embedding Model** | `all-MiniLM-L6-v2` |
| **Text LLM** | Groq |
| **Retrieval Configurations** | `k = 3, 5, 8, 10` |
| **Benchmark Questions** | 7 |
| **Validation Runs** | 3 per configuration |
| **Context Token Limit** | 2,800 tokens |

The evaluation focused on the following performance and quality metrics:

- Retrieval latency and LLM generation latency.
- Total end-to-end response latency.
- Retrieved context size and estimated prompt tokens.
- Answer consistency and factual accuracy.
- Evidence availability across different retrieval depths.
- Multimodal information retrieval performance.

### 1. Initial Retrieval Performance

The initial experiment measured system performance across seven benchmark questions for each retrieval configuration.

### Performance Comparison
| **Metric** | **k=3** | **k=5** | **k=8** | **k=10** |
| --- | ---: | ---: | ---: | ---: |
| **Avg. Retrieval Latency (ms)** | 1812 | 1339 | 1520 | 1461 |
| **Avg. LLM Latency (ms)** | 833 | 2654 | 11193 | 12740 |
| **Avg. Total Latency (ms)** | 2645 | 3993 | 12713 | 14202 |
| **Avg. Context Tokens** | 668 | 1032 | 1571 | 1868 |
| **Avg. Prompt Tokens** | 770 | 1134 | 1674 | 1971 |
| **Avg. Retrieved Chunks** | 3 | 5 | 8 | 10 |

### Key Observations
- **k=3:** Achieved the lowest average LLM generation latency and total response latency.
- **k=5:** Provided a moderate increase in contextual information with relatively manageable response latency.
- **k=8:** Retrieved substantially more context, increasing the likelihood of finding relevant evidence for complex questions.
- **k=10:** Provided the largest context window among the tested configurations but introduced the highest generation latency.

Increasing retrieval depth increased the amount of contextual information supplied to the LLM. However, retrieval latency did not increase proportionally with k, indicating that vector-search latency and LLM generation latency behave differently.

No token safety triggers occurred during these initial experiments.

### 2. Repeated Validation Experiment

To minimize the influence of individual API response fluctuations, a repeated validation experiment was conducted across all four retrieval configurations.

Each configuration was evaluated using three independent runs, with the same seven benchmark questions in every run.

### Validation Setup
| **Parameter** | **Value** |
| --- | ---: |
| **Retrieval Configurations** | 4 |
| **Runs per Configuration** | 3 |
| **Questions per Run** | 7 |
| **Total LLM Queries** | 84 |
| **Total Configurations Tested** | 12 |

### Additional Metrics Collected

Beyond the initial performance metrics, the repeated validation experiment captured additional information from Groq API responses and the retrieval pipeline:

- Groq-reported prompt and completion tokens.
- Groq queue, prompt, completion, and total processing time.
- HTTP response status codes.
- Rate-limit remaining tokens and reset intervals.
- Retrieved and selected context chunks.
- Query-specific evidence availability.

This additional instrumentation enabled a more detailed analysis of system behavior across repeated executions.

### 3. Answer Quality & Evidence Coverage Analysis

Answer quality was evaluated by examining factual consistency and the availability of supporting evidence at different retrieval depths.

The benchmark included questions covering the following business and operational areas:

- FY2026 strategic priorities.
- Revenue growth.
- Financial performance.
- Regional revenue growth.
- Facility electricity consumption.
- Supply-chain quality-control information.

### Key Finding: Multi-Part Question Retrieval
One particularly important observation emerged from the combined solar-energy and supply-chain question.

At lower retrieval depths, the system successfully retrieved information about solar energy but could not consistently identify the critical quality-control location.

At higher retrieval depths (k=8 and k=10), the relevant information about the **Quality Lab in Singapore** became available in the retrieved context, allowing the system to generate a more complete answer.

This demonstrates that increasing retrieval depth can improve evidence coverage for complex, multi-part questions.

However, the improvement in evidence availability came with additional LLM generation latency due to the larger context supplied to the model.

### 4. Retrieval Optimization Trade-Offs
The experiments highlight the relationship between retrieval depth, contextual information, response latency, and answer completeness.

| **Configuration** | **Main Advantage** | **Main Trade-Off** |
| --- | --- | --- |
| **k=3** | Lowest initial response latency | Limited evidence coverage |
| **k=5** | Moderate context and latency | May miss some complex evidence |
| **k=8** | Improved evidence coverage | Higher generation latency |
| **k=10** | Maximum tested retrieval depth | Highest context and generation overhead |

The results indicate that retrieval depth should be selected according to the complexity of the question rather than assuming that retrieving more chunks will always produce better answers.

For straightforward questions, a lower retrieval depth can provide faster responses. For complex questions requiring multiple pieces of evidence, a higher retrieval depth can improve answer completeness.

### 5. Experiment Conclusion

The evaluation demonstrates that retrieval optimization involves balancing three important factors:

1. **Retrieval Quality:** Retrieving sufficient relevant information to support accurate answers.
2. **Response Latency:** Minimizing retrieval and LLM generation time to improve user experience.
3. **Context Efficiency:** Controlling prompt token consumption while preserving important evidence.

The initial experiment showed that k=3 delivered the best latency performance, while higher retrieval depths provided greater contextual coverage.

The repeated validation experiment further expanded the evaluation by collecting API-level performance metrics, token usage, rate-limit information, and query-specific evidence availability.

Overall, the findings suggest that the optimal retrieval configuration depends on question complexity and the importance of retrieving multiple pieces of supporting evidence. A balanced retrieval strategy is therefore more effective than simply maximizing the number of retrieved chunks.

**Experimental Note:** The initial performance measurements and repeated validation experiments represent two separate datasets. The initial latency values should not be interpreted as averages of the 84-query repeated validation experiment.


---

## 📁 Project Structure

```text
multimodal-rag/
├── app.py                         # Main Streamlit application entrypoint
├── requirements.txt               # Python dependencies
├── .env.example                   # Example environment variables
├── rag_metrics_optimized.jsonl    # Logged runtime metrics for evaluation
├── extracted_images/              # Local storage for extracted PDF images
├── utils/
│   └── config.py                  # Static config & environment variables
└── rag/
    ├── ingestion.py               # PyMuPDF extraction (Text, Tables, Images)
    ├── vision.py                  # Groq Vision APIs for image summarization
    ├── indexing.py                # Pinecone & HuggingFace Embeddings logic
    ├── retrieval.py               # Vector similarity search config (k=5)
    ├── llm.py                     # Prompts, context bounding, and LLM chains
    ├── pipeline.py                # Orchestrates retrieval, routing, and generation
    └── evaluation.py              # Streamlit dashboard for evaluating latencies
```

---

## 💻 Installation

1. Clone the repository and navigate into the `multimodal-rag` directory.
2. Create and activate a virtual environment:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # Linux/macOS
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file based on the example and configure your API keys.

## 🔐 Environment Variables

Copy `.env.example` to `.env` and fill in the required keys.

| Variable | Description | Required |
| -------- | ----------- | -------- |
| `GROQ_API_KEY` | API key for Groq (Text & Vision inference) | Yes |
| `PINECONE_API_KEY` | API key for Pinecone vector database | Yes |

*(Note: The Pinecone index name and specific models are statically configured in `utils/config.py`)*

---

## 🚀 Running the Application

Start the Streamlit application using the following command:

```bash
streamlit run app.py
```

---

## 📖 Usage

1. Open the Streamlit web interface.
2. In the sidebar, upload a PDF document.
3. Wait for the processing to finish (text/table/image extraction ➔ vision summarization ➔ embedding ➔ indexing).
4. Once processed, type your questions in the chat input.
5. The assistant will answer using context and cite the relevant pages and modalities. It will also display the retrieved visual images if they were used for generation.
6. To view performance metrics, toggle the **App Mode** in the sidebar to **RAG Evaluation Dashboard**.

---

## 🛠️ Technologies

| Component | Technology |
| --- | --- |
| **Language** | Python |
| **Application Framework** | Streamlit |
| **RAG Orchestration** | LangChain |
| **Document Parsing** | PyMuPDF (`fitz`), Pandas |
| **Embedding Model** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Vector Store** | Pinecone (Serverless) |
| **Text LLM** | Groq (`openai/gpt-oss-20b`) |
| **Vision LLM** | Groq (`qwen/qwen3.8-27b`) |
