```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "primaryColor": "#1a1a2e",
    "primaryTextColor": "#e2e8f0",
    "primaryBorderColor": "#4f46e5",
    "lineColor": "#6366f1",
    "secondaryColor": "#0f172a",
    "tertiaryColor": "#1e1b4b",
    "background": "#0f0f1a",
    "mainBkg": "#1a1a2e",
    "nodeBorder": "#4f46e5",
    "clusterBkg": "#1e1b4b",
    "titleColor": "#a5b4fc",
    "edgeLabelBackground": "#1e1b4b",
    "fontFamily": "Inter, ui-sans-serif, system-ui"
  }
}}%%

flowchart TD
    USER(["💬 User Message\n_'Alice from Acme used the wrong\nAPI in Berlin and it caused a prod outage'_"])

    subgraph RECEIVE ["  ① Receive  "]
        GATE["🔌 Interface\nMCP · REST · Proxy"]
        MASK["🔒 Secret Masking\nKeys and tokens cut\nto their prefix"]
        SENTIMENT["💜 Emotional Tone\nAuto-detected valence & intensity\na speaker's mood is damped"]
        WHEN["🗓️ Temporal Resolution\n'mañana' → 2026-08-27\nresolved against the write time"]
    end

    subgraph UNDERSTAND ["  ② Understand  "]
        NER["🔍 Named Entity Recognition\n16 types: person · organization · project\nrole · technology · skill · topic\nmedia · health · location · event & more"]
        RESOLVE["🔗 Entity Resolution\nMerge on exact or folded labels\na near match makes a new entity"]
        CLAIMS["🧠 Claim Extraction\nRelations · Beliefs · Goals\nConstraints · Preferences\n'she' → Alice from known entities"]
        CONTEXT["📚 Memory Context Injection\nKnown entities from graph\nfed back into extraction"]
    end

    subgraph STORE ["  ③ Remember  "]
        ATOMS["⚛️ Atom Graph\nEvery entity & claim becomes\na node with rich metadata"]
        TV["📊 Truth Value\nProbability × Confidence\nrevised from evidence (PLN)"]
        AV["⚡ Attention Value\nShort-term · Long-term\nImportance weights"]
        VAL["❤️ Emotional Valence\nPositive / Negative / Neutral\nwith Intensity"]
        EDGES["🕸️ Relation Edges\nDirectional typed links\nbetween all entities"]
    end

    subgraph EVOLVE ["  ④ Consolidate (background)  "]
        REVISE["📜 Revise\nPending evidence moves\ntruth values (PLN)"]
        DECAY["📉 Decay\nFade less-used memories\nover time"]
        PROPAGATE["🌊 Propagate\nSpread importance &\nemotion through the graph"]
        HEAL["🩹 Heal\nReconnect orphaned\nepisodes to known entities"]
        PROMOTE["⬆️ Promote\nElevate high-importance\nnodes to long-term memory"]
        CONTRADICT["⚔️ Resolve\nA superseded claim\nloses its probability"]
        PRUNE["✂️ Prune\nRemove irrelevant,\ncontradicted, or stale nodes"]
    end

    subgraph RETRIEVE ["  ⑤ Recall  "]
        KNN["🔎 Semantic Search\nVector similarity over every\nmemory, long ones in windows"]
        BM25["🔤 Lexical Search\nBM25 over the words\nthemselves · any language"]
        FUSE["⚖️ Rank Fusion\nReciprocal Rank Fusion\npicks the candidate pool"]
        EXPAND["🌐 Graph Expansion\nFollow relation edges\nto related concepts"]
        SALIENCE["🏆 Salience Ranking\nSimilarity · Keyword match\nAttention · Confidence · Valence"]
        JUDGE["⚖️ Evidence Judgement\nlocal model · off by default\nanswers? links? superseded? contradicts?"]
        DIVERSE["🎛️ Diversity Cap\nRepeats from one moment\nyield to other evidence"]
    end

    subgraph CLASSIFY ["  ⑥ Classify  "]
        CRITICAL["🚨 Critical Warning\nFailures the caller flagged\nfound even outside top_k"]
        ANTIPATTERN["⚠️ Known Antipattern\nClaims a later claim replaced\nor evidence disproved"]
        CONTEXT_OUT["💡 Background Context\nRelevant facts &\ngoals for the response"]
    end

    RESPOND(["✨ Memory-Enriched Response\nBehavioral constraints injected first\nContext woven into the answer"])

    USER --> GATE
    GATE --> MASK
    MASK --> WHEN
    WHEN --> SENTIMENT
    SENTIMENT --> NER
    NER --> RESOLVE
    RESOLVE --> CLAIMS
    CONTEXT -.->|"known entities"| CLAIMS
    CLAIMS --> ATOMS
    ATOMS --> TV & AV & VAL & EDGES

    ATOMS <-.->|"one epoch each time\nthe space is used"| REVISE
    REVISE --> DECAY --> PROPAGATE --> HEAL --> PROMOTE --> CONTRADICT --> PRUNE

    ATOMS -->|"on recall"| KNN & BM25
    KNN & BM25 --> FUSE
    FUSE --> EXPAND --> SALIENCE --> DIVERSE
    SALIENCE -.->|"shortlist, one at a time\nwithin the deadline"| JUDGE -.-> DIVERSE
    DIVERSE --> CRITICAL & ANTIPATTERN & CONTEXT_OUT
    CRITICAL & ANTIPATTERN & CONTEXT_OUT --> RESPOND

    classDef userNode fill:#312e81,stroke:#818cf8,stroke-width:2px,color:#e0e7ff,rx:20
    classDef receiveNode fill:#1e1b4b,stroke:#6366f1,stroke-width:1.5px,color:#c7d2fe
    classDef understandNode fill:#1e3a5f,stroke:#38bdf8,stroke-width:1.5px,color:#bae6fd
    classDef storeNode fill:#14303d,stroke:#06b6d4,stroke-width:1.5px,color:#a5f3fc
    classDef evolveNode fill:#1a2e1a,stroke:#22c55e,stroke-width:1.5px,color:#bbf7d0
    classDef retrieveNode fill:#2d1b4e,stroke:#a855f7,stroke-width:1.5px,color:#e9d5ff
    classDef criticalNode fill:#3b1515,stroke:#ef4444,stroke-width:2px,color:#fca5a5
    classDef warnNode fill:#3b2c00,stroke:#f59e0b,stroke-width:2px,color:#fde68a
    classDef contextNode fill:#1a2e1a,stroke:#10b981,stroke-width:2px,color:#a7f3d0
    classDef respondNode fill:#312e81,stroke:#818cf8,stroke-width:2px,color:#e0e7ff,rx:20

    class USER userNode
    class GATE,MASK,SENTIMENT,WHEN receiveNode
    class NER,RESOLVE,CLAIMS,CONTEXT understandNode
    class ATOMS,TV,AV,VAL,EDGES storeNode
    class REVISE,DECAY,PROPAGATE,HEAL,PROMOTE,CONTRADICT,PRUNE evolveNode
    class KNN,BM25,FUSE,EXPAND,SALIENCE,JUDGE,DIVERSE retrieveNode
    class CRITICAL criticalNode
    class ANTIPATTERN warnNode
    class CONTEXT_OUT contextNode
    class RESPOND respondNode
```
