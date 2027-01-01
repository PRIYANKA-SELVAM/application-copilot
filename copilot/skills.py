"""A small, explicit skill vocabulary used for grounding.

The fit analyst and the honesty guardrail both need to answer "does this text mention
skill X?" the same way, so the matching lives here. Matching is deliberately simple:
case-insensitive aliases with custom word boundaries (so "C#", ".NET" and "C++" work).
A skill the vocabulary doesn't know is invisible to the deterministic checks; the LLM
judge in the evals is the backstop for those.
"""

import re

# canonical name -> aliases (regex fragments, matched case-insensitively)
VOCABULARY = {
    # --- generative AI
    "Generative AI": [r"generative ai", r"gen ?ai"],
    "LLMs": [r"llms?", r"large language models?"],
    "Azure OpenAI": [r"azure openai"],
    "OpenAI API": [r"openai"],
    "Gemini API": [r"gemini"],
    "prompt engineering": [r"prompt engineering", r"prompt design"],
    "LLM evaluation": [r"llm evaluations?", r"model evaluations?", r"evals", r"eval suites?", r"evaluations",
                       r"llm[- ]as[- ](?:a[- ])?judge"],
    "model benchmarking": [r"benchmark(?:ed|ing|s)?"],
    "AI agents": [r"ai agents?", r"llm agents?", r"agentic", r"autonomous agents?", r"agent skills?"],
    "tool calling": [r"tool[- ]calling", r"function[- ]calling", r"tool use"],
    "MCP": [r"mcp", r"model context protocol"],
    "prompt-injection red-teaming": [r"prompt[- ]injection", r"red[- ]team(?:ing|s)?"],
    "responsible AI": [r"responsible ai"],
    "GitHub Copilot": [r"github copilot"],
    # --- application development
    "REST APIs": [r"rest(?:ful)? apis?", r"restful"],
    "C#": [r"c#"],
    ".NET": [r"\.net", r"asp\.net"],
    "TypeScript": [r"typescript"],
    "JavaScript": [r"javascript"],
    "Angular": [r"angular"],
    "Jasmine": [r"jasmine"],
    "HTML/CSS": [r"html5?", r"css3?"],
    # --- data and ML
    "Python": [r"python"],
    "pandas": [r"pandas"],
    "scikit-learn": [r"scikit[- ]learn", r"sklearn"],
    "Prophet": [r"prophet"],
    "SQL": [r"sql", r"t-sql"],
    "KQL": [r"kql", r"kusto"],
    "Microsoft Fabric": [r"microsoft fabric"],
    "Power BI": [r"power ?bi"],
    "machine learning": [r"machine learning"],
    "regression and classification": [r"regression", r"classification"],
    "forecasting": [r"forecasting", r"time[- ]series"],
    "PCA": [r"pca", r"principal component analysis"],
    # --- production engineering
    "Azure": [r"azure"],
    "GitHub Actions": [r"github actions"],
    "CI/CD": [r"ci/cd", r"continuous integration", r"continuous delivery"],
    "feature flags": [r"feature flags?"],
    "staged rollouts": [r"staged rollouts?", r"phased rollouts?"],
    "telemetry": [r"telemetry"],
    "incident management": [r"incident management", r"on[- ]call", r"incidents?"],
    "accessibility": [r"accessibility", r"a11y"],
    "privacy review": [r"privacy"],
    # --- commonly requested, NOT in the resume today
    "LangChain": [r"langchain"],
    "LangGraph": [r"langgraph"],
    "LlamaIndex": [r"llama ?index"],
    "RAG": [r"rag", r"retrieval[- ]augmented(?: generation)?"],
    "vector databases": [r"vector (?:databases?|dbs?|stores?|search)", r"pinecone", r"faiss", r"weaviate",
                         r"chroma(?:db)?", r"milvus", r"pgvector", r"qdrant"],
    "embeddings": [r"embeddings?"],
    "fine-tuning": [r"fine[- ]?tun(?:e|ed|ing)", r"lora", r"qlora", r"peft"],
    "multi-agent systems": [r"multi[- ]agent"],
    "Semantic Kernel": [r"semantic kernel"],
    "AutoGen": [r"autogen"],
    "CrewAI": [r"crew ?ai"],
    "DSPy": [r"dspy"],
    "PyTorch": [r"pytorch", r"torch"],
    "TensorFlow": [r"tensorflow", r"keras"],
    "JAX": [r"jax"],
    "Hugging Face": [r"hugging ?face"],
    "transformer models": [r"transformers?"],
    "CUDA": [r"cuda"],
    "distributed training": [r"distributed training"],
    "RLHF": [r"rlhf", r"reinforcement learning"],
    "computer vision": [r"computer vision"],
    "NLP": [r"nlp", r"natural language processing"],
    "MLOps": [r"mlops"],
    "MLflow": [r"mlflow"],
    "Kubernetes": [r"kubernetes", r"k8s"],
    "Docker": [r"docker", r"containeri[sz]ed"],
    "Terraform": [r"terraform"],
    "AWS": [r"aws", r"amazon web services", r"sagemaker", r"amazon bedrock"],
    "GCP": [r"gcp", r"google cloud", r"vertex ai"],
    "Java": [r"java"],
    "Golang": [r"golang"],
    "Rust": [r"(?-i:Rust)"],
    "C++": [r"c\+\+"],
    "Scala": [r"scala"],
    "Kafka": [r"kafka"],
    "Spark": [r"(?-i:Spark)", r"pyspark", r"apache spark"],
    "Airflow": [r"airflow"],
    "Databricks": [r"databricks"],
    "Snowflake": [r"snowflake"],
    "React": [r"react(?:\.js|js)", r"(?-i:React)"],
    "Node.js": [r"node\.?js"],
    "GraphQL": [r"graphql"],
    "PostgreSQL": [r"postgres(?:ql)?"],
    "MongoDB": [r"mongo(?:db)?"],
    "Redis": [r"redis"],
    "Elasticsearch": [r"elastic ?search"],
    "embedded systems": [r"embedded systems?", r"embedded software", r"firmware"],
    "RTOS": [r"rtos", r"real[- ]time operating systems?"],
    "Verilog": [r"verilog", r"vhdl", r"fpga"],
    "iOS/Swift": [r"ios", r"(?-i:Swift)"],
    "Android/Kotlin": [r"android", r"kotlin"],
    "PhD": [r"ph\.?d\.?", r"doctorate"],
}

_EDGE_BEFORE = r"(?<![A-Za-z0-9+#.])"
_EDGE_AFTER = r"(?![A-Za-z0-9+#])"

_PATTERNS = {
    name: re.compile(_EDGE_BEFORE + "(?:" + "|".join(aliases) + ")" + _EDGE_AFTER, re.IGNORECASE)
    for name, aliases in VOCABULARY.items()
}


def find_skills(text):
    """Canonical names of every vocabulary skill mentioned in the text."""
    text = text or ""
    return {name for name, pattern in _PATTERNS.items() if pattern.search(text)}


def skill_pattern(name):
    return _PATTERNS[name]


def mentions_skill(text, name):
    return bool(_PATTERNS[name].search(text or ""))
