export interface ModelInfo {
  id: string
  name: string
  contextWindow?: number
  isDefault?: boolean
  note?: string
}

export interface ProviderInfo {
  id: string
  name: string
  type: "cloud" | "local"
  category: "llm" | "embedding" | "reranker"
  description: string
  requiresApiKey: boolean
  defaultBaseUrl?: string
  detectModelsEndpoint?: string
  models: ModelInfo[]
}

export const LLM_PROVIDERS: ProviderInfo[] = [
  {
    id: "anthropic", name: "Anthropic", type: "cloud", category: "llm",
    description: "Claude models — best-in-class for code understanding",
    requiresApiKey: true,
    models: [
      { id: "claude-sonnet-4-20250514", name: "Claude Sonnet 4", contextWindow: 200000, isDefault: true, note: "Best balance" },
      { id: "claude-opus-4-20250514", name: "Claude Opus 4", contextWindow: 200000, note: "Highest quality" },
      { id: "claude-haiku-4-5-20251001", name: "Claude Haiku 4.5", contextWindow: 200000, note: "Fast & cheap" },
      { id: "claude-3-5-sonnet-20241022", name: "Claude 3.5 Sonnet", contextWindow: 200000, note: "Previous gen" },
    ],
  },
  {
    id: "openai", name: "OpenAI", type: "cloud", category: "llm",
    description: "GPT-4o and o-series models",
    requiresApiKey: true,
    models: [
      { id: "gpt-4.1", name: "GPT-4.1", contextWindow: 1047576, isDefault: true, note: "Latest & best" },
      { id: "gpt-4.1-mini", name: "GPT-4.1 Mini", contextWindow: 1047576, note: "Fast & cheap" },
      { id: "gpt-4o", name: "GPT-4o", contextWindow: 128000, note: "Previous gen" },
      { id: "o4-mini", name: "o4-mini", contextWindow: 200000, note: "Reasoning, fast" },
      { id: "o3-mini", name: "o3-mini", contextWindow: 200000, note: "Reasoning, cheaper" },
    ],
  },
  {
    id: "google", name: "Google", type: "cloud", category: "llm",
    description: "Gemini models with large context windows",
    requiresApiKey: true,
    models: [
      { id: "gemini-2.0-flash", name: "Gemini 2.0 Flash", contextWindow: 1000000, isDefault: true, note: "Fast & free tier" },
      { id: "gemini-2.5-flash-preview-04-17", name: "Gemini 2.5 Flash", contextWindow: 1000000, note: "Latest, best value" },
      { id: "gemini-2.5-pro-preview-03-25", name: "Gemini 2.5 Pro", contextWindow: 1000000, note: "Highest quality" },
      { id: "gemini-2.0-flash-lite", name: "Gemini 2.0 Flash Lite", contextWindow: 1000000, note: "Cheapest" },
    ],
  },
  {
    id: "deepseek", name: "DeepSeek", type: "cloud", category: "llm",
    description: "Strong coding model at low cost",
    requiresApiKey: true,
    models: [
      { id: "deepseek-chat", name: "DeepSeek V3", contextWindow: 64000, isDefault: true, note: "Best value" },
      { id: "deepseek-reasoner", name: "DeepSeek R1", contextWindow: 64000, note: "Reasoning model" },
    ],
  },
  {
    id: "groq", name: "Groq", type: "cloud", category: "llm",
    description: "Ultra-fast inference on open-source models",
    requiresApiKey: true,
    models: [
      { id: "llama-3.3-70b-versatile", name: "Llama 3.3 70B", isDefault: true, note: "Best quality" },
      { id: "llama-3.1-8b-instant", name: "Llama 3.1 8B", note: "Fastest" },
      { id: "gemma2-9b-it", name: "Gemma 2 9B", note: "Compact" },
    ],
  },
  {
    id: "bedrock", name: "AWS Bedrock", type: "cloud", category: "llm",
    description: "Any Bedrock model — Claude, Llama, Nova, Mistral, Cohere, AI21 via AWS",
    requiresApiKey: false,
    models: [
      // Anthropic Claude — cross-region inference profiles (recommended, us. prefix)
      { id: "us.anthropic.claude-opus-4-5:0", name: "Claude Opus 4.5", contextWindow: 200000, isDefault: true, note: "Best quality" },
      { id: "us.anthropic.claude-sonnet-4-5:0", name: "Claude Sonnet 4.5", contextWindow: 200000, note: "Best balance" },
      { id: "us.anthropic.claude-3-5-sonnet-20241022-v2:0", name: "Claude 3.5 Sonnet v2", contextWindow: 200000, note: "Widely available" },
      { id: "us.anthropic.claude-3-5-haiku-20241022-v1:0", name: "Claude 3.5 Haiku", contextWindow: 200000, note: "Fast & cheap" },
      { id: "us.anthropic.claude-3-opus-20240229-v1:0", name: "Claude 3 Opus", contextWindow: 200000, note: "Prev gen flagship" },
      { id: "us.anthropic.claude-3-haiku-20240307-v1:0", name: "Claude 3 Haiku", contextWindow: 200000, note: "Cheapest Claude" },
      // Amazon Nova
      { id: "amazon.nova-pro-v1:0", name: "Amazon Nova Pro", contextWindow: 300000, note: "Best Nova" },
      { id: "amazon.nova-lite-v1:0", name: "Amazon Nova Lite", contextWindow: 300000, note: "Fast & cheap" },
      { id: "amazon.nova-micro-v1:0", name: "Amazon Nova Micro", contextWindow: 128000, note: "Text only, fastest" },
      // Meta Llama 3.x — cross-region inference profiles
      { id: "us.meta.llama3-3-70b-instruct-v1:0", name: "Llama 3.3 70B", note: "Latest Llama" },
      { id: "us.meta.llama3-1-405b-instruct-v1:0", name: "Llama 3.1 405B", note: "Largest open model" },
      { id: "us.meta.llama3-1-70b-instruct-v1:0", name: "Llama 3.1 70B", note: "Best open balance" },
      { id: "us.meta.llama3-1-8b-instruct-v1:0", name: "Llama 3.1 8B", note: "Lightweight" },
      { id: "us.meta.llama3-2-90b-instruct-v1:0", name: "Llama 3.2 90B", note: "Vision capable" },
      { id: "us.meta.llama3-2-11b-instruct-v1:0", name: "Llama 3.2 11B", note: "Vision, compact" },
      { id: "us.meta.llama3-2-3b-instruct-v1:0", name: "Llama 3.2 3B", note: "Edge / fast" },
      // Mistral — cross-region inference profiles
      { id: "us.mistral.mistral-large-2407-v1:0", name: "Mistral Large 2", note: "Strong coding" },
      { id: "us.mistral.mistral-large-2402-v1:0", name: "Mistral Large", note: "Prev gen" },
      { id: "us.mistral.mistral-small-2402-v1:0", name: "Mistral Small", note: "Fast & cheap" },
      { id: "mistral.mixtral-8x7b-instruct-v0:1", name: "Mixtral 8x7B", note: "MoE architecture" },
      { id: "mistral.mistral-7b-instruct-v0:2", name: "Mistral 7B", note: "Lightest Mistral" },
      // Cohere
      { id: "cohere.command-r-plus-v1:0", name: "Command R+", note: "Best Cohere" },
      { id: "cohere.command-r-v1:0", name: "Command R", note: "Efficient RAG" },
      // AI21 Jamba
      { id: "ai21.jamba-1-5-large-v1:0", name: "Jamba 1.5 Large", note: "Long context" },
      { id: "ai21.jamba-1-5-mini-v1:0", name: "Jamba 1.5 Mini", note: "Fast & affordable" },
      // DeepSeek
      { id: "deepseek.r1-v1:0", name: "DeepSeek R1", note: "Reasoning model" },
    ],
  },
  {
    id: "ollama", name: "Ollama", type: "local", category: "llm",
    description: "Run open-source models locally",
    requiresApiKey: false,
    defaultBaseUrl: "http://localhost:11434",
    detectModelsEndpoint: "/api/tags",
    models: [],
  },
  {
    id: "lmstudio", name: "LM Studio", type: "local", category: "llm",
    description: "Run models locally with a visual interface",
    requiresApiKey: false,
    defaultBaseUrl: "http://localhost:1234/v1",
    detectModelsEndpoint: "/models",
    models: [],
  },
  {
    id: "custom", name: "Custom Endpoint", type: "local", category: "llm",
    description: "Any OpenAI-compatible API endpoint",
    requiresApiKey: false,
    models: [],
  },
]

export const EMBEDDING_PROVIDERS: ProviderInfo[] = [
  {
    id: "voyage", name: "Voyage AI", type: "cloud", category: "embedding",
    description: "Best-in-class code embeddings",
    requiresApiKey: true,
    models: [
      { id: "voyage-code-3", name: "Voyage Code 3", isDefault: true, note: "Best for code" },
      { id: "voyage-3", name: "Voyage 3" },
    ],
  },
  {
    id: "openai", name: "OpenAI", type: "cloud", category: "embedding",
    description: "Solid general-purpose embeddings",
    requiresApiKey: true,
    models: [
      { id: "text-embedding-3-small", name: "Embedding 3 Small", isDefault: true, note: "Best value" },
      { id: "text-embedding-3-large", name: "Embedding 3 Large", note: "Higher quality" },
    ],
  },
  {
    id: "local", name: "HuggingFace (local)", type: "local", category: "embedding",
    description: "Run embedding models locally via sentence-transformers",
    requiresApiKey: false,
    models: [
      { id: "sentence-transformers/all-MiniLM-L6-v2", name: "MiniLM L6", isDefault: true, note: "Small & fast" },
      { id: "BAAI/bge-large-en-v1.5", name: "BGE Large", note: "Higher quality" },
      { id: "BAAI/bge-code-v1", name: "BGE Code", note: "Code-specialized" },
    ],
  },
]

export const RERANKER_PROVIDERS: ProviderInfo[] = [
  {
    id: "cohere", name: "Cohere", type: "cloud", category: "reranker",
    description: "Best reranking quality",
    requiresApiKey: true,
    models: [{ id: "rerank-v3.5", name: "Rerank v3.5", isDefault: true }],
  },
  {
    id: "flashrank", name: "FlashRank", type: "local", category: "reranker",
    description: "Free local reranker — good quality, no API key",
    requiresApiKey: false,
    models: [{ id: "ms-marco-MiniLM-L-12-v2", name: "MiniLM L12", isDefault: true }],
  },
  {
    id: "none", name: "None", type: "local", category: "reranker",
    description: "Skip reranking — uses retrieval scores only",
    requiresApiKey: false,
    models: [],
  },
]
