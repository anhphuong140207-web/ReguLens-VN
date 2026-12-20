```mermaid
flowchart LR
  A[Legal Documents] --> B[Legal Chunking]
  B --> C[BM25 Index]
  B --> D[Dense Index - optional/disabled]
  C --> E[BM25 Retrieval]
  D --> F[Dense Retrieval]
  E --> G[RRF Hybrid Search]
  F --> G
  G --> H[Top-K Chunks]
  H --> I[Related Context Expansion]
  I --> J[Evidence Checking]
  J --> K[Fixed LLM]
  K --> L[Citation Validation]
  L --> M[Answer or Abstention]

  N[Case 1: Direct legal identifier] -.-> E
  O[Case 2: Semantic multi-source] -.-> G
  P[Case 3: Ambiguity/conditions] -.-> J
  Q[Case 4: Out-of-scope/insufficient evidence] -.-> M
```

Current code does not implement a query router. Dense is optional and currently disabled.
