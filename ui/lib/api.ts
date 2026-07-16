const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"

export interface Repo {
  repo_url: string
  repo_slug: string
  branch: string
  status: string
  total_chunks: number
  total_symbols: number
  total_files: number
  indexed_at: string
  framework: string | null
  languages: Record<string, number>
}

export interface IndexResponse {
  status: string
  repo_slug: string
  total_files: number
  total_chunks: number
  total_symbols: number
  services: Service[]
  error?: string
}

export interface Service {
  name: string
  root_path: string
  file_count: number
  chunk_count: number
  description?: string
}

export interface AskResponse {
  answer: string
  sources: { file_path: string; start_line: number; score: number }[]
  tool_calls: { tool: string; args: Record<string, unknown> }[]
  iterations: number
  tokens_used: number
  scope_used: string | null
}

export interface ThinkingStep {
  step: number
  action: string
  query?: string
  path?: string
  result_summary?: string
  files_found?: string[]
  reason?: string
}

export async function fetchRepos(): Promise<Repo[]> {
  const res = await fetch(`${BASE_URL}/api/repos`)
  if (!res.ok) throw new Error("Failed to fetch repos")
  return res.json()
}

export async function deleteRepo(repoSlug: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/api/repos/${repoSlug}`, { method: "DELETE" })
  if (!res.ok) throw new Error("Failed to delete repo")
}

export async function reindexRepo(repoSlug: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/api/repos/${repoSlug}/reindex`, { method: "POST" })
  if (!res.ok) throw new Error("Failed to reindex repo")
}

export async function indexRepo(
  repoUrl: string,
  branch = "main",
  llm?: LLMConfig,
  embedding?: EmbeddingConfig,
  reranker?: RerankerConfig,
): Promise<IndexResponse> {
  const res = await fetch(`${BASE_URL}/api/index`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo_url: repoUrl, branch, llm, embedding, reranker }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || "Indexing failed")
  }
  return res.json()
}

export interface LLMConfig {
  provider: string
  model: string
  api_key?: string
  base_url?: string
  // AWS Bedrock
  aws_secret_key?: string
  aws_region?: string
  aws_session_token?: string
}

export interface EmbeddingConfig {
  provider: string
  model: string
  api_key?: string
}

export interface RerankerConfig {
  provider: string
  api_key?: string
}

export async function askQuestion(
  repo: string,
  question: string,
  scope?: string | null,
  refresh = false,
  llm?: LLMConfig,
  embedding?: EmbeddingConfig,
  reranker?: RerankerConfig
): Promise<AskResponse> {
  const res = await fetch(`${BASE_URL}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ repo, question, scope, refresh, llm, embedding, reranker }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({}))
    throw new Error(err.detail || "Question failed")
  }
  return res.json()
}

export async function getServices(repoSlug: string): Promise<{ services: Service[] }> {
  const res = await fetch(`${BASE_URL}/api/repos/${repoSlug}/services`)
  if (!res.ok) throw new Error("Failed to fetch services")
  return res.json()
}

export interface LiveModel {
  id: string
  name: string
}

export async function fetchProviderModels(
  provider: string,
  apiKey?: string,
  baseUrl?: string,
  extra?: { awsSecretKey?: string; awsRegion?: string; awsSessionToken?: string },
): Promise<{ models: LiveModel[]; error?: string }> {
  const params = new URLSearchParams()
  if (apiKey) params.set("api_key", apiKey)
  if (baseUrl) params.set("base_url", baseUrl)
  if (extra?.awsSecretKey) params.set("aws_secret_key", extra.awsSecretKey)
  if (extra?.awsRegion) params.set("aws_region", extra.awsRegion)
  if (extra?.awsSessionToken) params.set("aws_session_token", extra.awsSessionToken)
  const res = await fetch(`${BASE_URL}/api/providers/${provider}/models?${params}`)
  if (!res.ok) return { models: [], error: "Request failed" }
  return res.json()
}

export async function testProvider(config: {
  provider: string
  apiKey?: string
  baseUrl?: string
  model: string
}): Promise<{ success: boolean; latency_ms?: number; error?: string }> {
  const res = await fetch(`${BASE_URL}/api/test-provider`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  })
  return res.json()
}

/** Stream agent thinking steps and final answer via SSE */
export function askStream(
  repo: string,
  question: string,
  scope?: string | null,
  onThinking?: (step: ThinkingStep) => void,
  onToken?: (token: string) => void,
  onDone?: (meta: { iterations: number; tokens_used: number; response_format?: string }) => void,
  onError?: (err: string) => void,
  llm?: LLMConfig,
  embedding?: EmbeddingConfig,
  reranker?: RerankerConfig
): () => void {
  const ctrl = new AbortController()

  ;(async () => {
    try {
      const res = await fetch(`${BASE_URL}/api/ask/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({ repo, question, scope, llm, embedding, reranker }),
        signal: ctrl.signal,
      })

      if (!res.ok || !res.body) {
        // fallback to non-streaming
        const data = await askQuestion(repo, question, scope, false, llm, embedding, reranker)
        onToken?.(data.answer)
        onDone?.({ iterations: data.iterations, tokens_used: data.tokens_used })
        return
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buf = ""

      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })

        const lines = buf.split("\n")
        buf = lines.pop() ?? ""

        for (const line of lines) {
          if (!line.startsWith("data:")) continue
          const raw = line.slice(5).trim()
          if (!raw || raw === "[DONE]") continue
          try {
            const msg = JSON.parse(raw)
            if (msg.type === "thinking_start" || msg.type === "thinking_step") {
              onThinking?.(msg)
            } else if (msg.type === "answer_token") {
              onToken?.(msg.token)
            } else if (msg.type === "answer_done") {
              onDone?.(msg)
            } else if (msg.type === "error") {
              onError?.(msg.message)
            }
          } catch {
            // ignore parse errors
          }
        }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        onError?.((e as Error).message)
      }
    }
  })()

  return () => ctrl.abort()
}
