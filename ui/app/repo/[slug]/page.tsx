"use client"
import { useState, useEffect, useRef, useCallback, useId } from "react"
import { useParams, useRouter } from "next/navigation"
import { motion, AnimatePresence } from "framer-motion"
import {
  ChevronLeft, ChevronRight, Settings, Plus, Send, Loader2, Square,
  GitBranch, Layers, ChevronDown, ChevronUp, X, ExternalLink,
  Search, FileCode, GitMerge, Code2, List, AlignLeft, LayoutList,
  AlertTriangle
} from "lucide-react"
import Link from "next/link"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter"
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism"
import { fetchRepos, getServices, askStream, type Repo, type Service, type ThinkingStep, type LLMConfig, type EmbeddingConfig, type RerankerConfig } from "@/lib/api"
import { useSettingsStore } from "@/stores/settings-store"
import { slugToDisplayName, timeAgo } from "@/lib/utils"

interface Message {
  id: string
  role: "user" | "assistant"
  content: string
  isError?: boolean
  scope?: string | null
  thinking?: ThinkingStep[]
  thinkingExpanded?: boolean
  iterations?: number
  tokensUsed?: number
  streaming?: boolean
  responseFormat?: string
}

const SUGGESTIONS = [
  "How does the authentication flow work?",
  "What is the main entry point?",
  "How is the database accessed?",
  "What are the key API endpoints?",
]

const FORMAT_META: Record<string, { label: string; icon: React.ReactNode; color: string }> = {
  diagram:  { label: "Diagram",      icon: <GitMerge size={10} />,   color: "#818cf8" },
  code:     { label: "Code",         icon: <Code2 size={10} />,      color: "#34d399" },
  list:     { label: "List",         icon: <List size={10} />,       color: "#f59e0b" },
  brief:    { label: "Brief",        icon: <AlignLeft size={10} />,  color: "#60a5fa" },
  full:     { label: "Full",         icon: <LayoutList size={10} />, color: "#a78bfa" },
}

function FormatBadge({ format }: { format: string }) {
  const meta = FORMAT_META[format]
  if (!meta) return null
  return (
    <span
      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium"
      style={{
        background: `${meta.color}15`,
        border: `1px solid ${meta.color}40`,
        color: meta.color,
      }}
    >
      {meta.icon}
      {meta.label}
    </span>
  )
}

function MermaidBlock({ code }: { code: string }) {
  const id = useId().replace(/:/g, "")
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let cancelled = false
    import("mermaid").then((m) => {
      if (cancelled || !ref.current) return
      m.default.initialize({ startOnLoad: false, theme: "dark", securityLevel: "loose" })
      m.default.render(`mermaid-${id}`, code).then(({ svg }) => {
        if (!cancelled && ref.current) ref.current.innerHTML = svg
      }).catch(() => {
        if (!cancelled && ref.current)
          ref.current.innerHTML = `<pre style="color:#ef4444;font-size:0.75rem">${code}</pre>`
      })
    })
    return () => { cancelled = true }
  }, [code, id])

  return (
    <div
      ref={ref}
      className="my-3 rounded-lg p-4 overflow-x-auto"
      style={{ background: "var(--bg-elevated)", border: "1px solid var(--border)" }}
    />
  )
}

// File reference pill component
function FileRef({ path, line, onClick }: { path: string; line?: number; onClick: (path: string, line?: number) => void }) {
  const display = line ? `${path}:${line}` : path
  return (
    <button
      onClick={() => onClick(path, line)}
      className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs mono transition-colors hover:opacity-80"
      style={{
        background: "var(--bg-elevated)",
        border: "1px solid var(--border-strong)",
        color: "#a78bfa",
        fontFamily: "JetBrains Mono, monospace",
      }}
    >
      <FileCode size={10} />
      {display}
    </button>
  )
}


// Slide-in file viewer
function FileViewer({
  path, line, repoUrl, onClose
}: { path: string; line?: number; repoUrl: string; onClose: () => void }) {
  const ghUrl = `${repoUrl}/blob/main/${path}${line ? `#L${line}` : ""}`
  return (
    <motion.div
      initial={{ x: "100%" }} animate={{ x: 0 }} exit={{ x: "100%" }}
      transition={{ type: "spring", damping: 28, stiffness: 280 }}
      className="fixed top-0 right-0 h-full w-[45%] min-w-[380px] flex flex-col z-50 shadow-2xl"
      style={{ background: "var(--bg-surface)", borderLeft: "1px solid var(--border-strong)" }}
    >
      <div
        className="flex items-center justify-between px-4 py-3 text-sm"
        style={{ borderBottom: "1px solid var(--border)" }}
      >
        <span className="mono truncate" style={{ color: "var(--text-secondary)", fontSize: "0.8rem" }}>
          {path}{line ? `:${line}` : ""}
        </span>
        <div className="flex items-center gap-2 shrink-0 ml-3">
          <a
            href={ghUrl} target="_blank" rel="noopener noreferrer"
            className="p-1.5 rounded transition-colors hover:opacity-70"
            style={{ color: "var(--text-muted)" }}
          >
            <ExternalLink size={13} />
          </a>
          <button
            onClick={onClose}
            className="p-1.5 rounded transition-colors hover:opacity-70"
            style={{ color: "var(--text-muted)" }}
          >
            <X size={14} />
          </button>
        </div>
      </div>
      <div className="flex-1 overflow-auto p-4">
        <p className="text-sm" style={{ color: "var(--text-secondary)" }}>
          Open this file on GitHub to see the full source with line highlighting.
        </p>
        <a
          href={ghUrl} target="_blank" rel="noopener noreferrer"
          className="mt-4 inline-flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium"
          style={{ background: "var(--accent)", color: "white" }}
        >
          <ExternalLink size={14} />
          Open on GitHub
        </a>
      </div>
    </motion.div>
  )
}

// Thinking steps indicator
function ThinkingIndicator({ steps, expanded, onToggle, done }: {
  steps: ThinkingStep[]; expanded: boolean; onToggle: () => void; done: boolean
}) {
  if (steps.length === 0 && !done) return null
  const summary = done
    ? `${steps.length} step${steps.length !== 1 ? "s" : ""} · ${steps.filter(s => s.action === "read_file").length} files read`
    : `Step ${steps.length}: ${steps[steps.length - 1]?.action ?? "thinking"}...`

  return (
    <div className="mb-3">
      <button
        onClick={onToggle}
        className="flex items-center gap-2 text-xs transition-opacity hover:opacity-70"
        style={{ color: "var(--text-muted)" }}
      >
        {!done && <Loader2 size={11} className="animate-spin" style={{ color: "var(--accent)" }} />}
        {done && <Search size={11} style={{ color: "var(--accent)" }} />}
        {summary}
        {expanded ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
      </button>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden"
          >
            <div
              className="mt-2 rounded-lg p-3 flex flex-col gap-1.5"
              style={{ background: "var(--bg-base)", border: "1px solid var(--border)" }}
            >
              {steps.map((step, i) => (
                <div key={i} className="flex items-start gap-2 text-xs">
                  <span className="shrink-0 w-4 text-right" style={{ color: "var(--text-muted)" }}>
                    {step.step}
                  </span>
                  <span style={{ color: "var(--accent)", fontFamily: "JetBrains Mono, monospace" }}>
                    {step.action}
                  </span>
                  {step.query && (
                    <span style={{ color: "var(--text-secondary)" }}>"{step.query}"</span>
                  )}
                  {step.path && (
                    <span style={{ color: "var(--text-secondary)" }}>{step.path}</span>
                  )}
                  {step.result_summary && (
                    <span style={{ color: "var(--text-muted)" }}>→ {step.result_summary}</span>
                  )}
                </div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export default function ChatPage() {
  const { slug } = useParams<{ slug: string }>()
  const router = useRouter()

  const [repo, setRepo] = useState<Repo | null>(null)
  const [services, setServices] = useState<Service[]>([])
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState("")
  const [scope, setScope] = useState<string | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [allRepos, setAllRepos] = useState<Repo[]>([])
  const [fileViewer, setFileViewer] = useState<{ path: string; line?: number } | null>(null)
  const [thinkingExpanded, setThinkingExpanded] = useState<Record<string, boolean>>({})
  const [loading, setLoading] = useState(false)

  const bottomRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const stopRef = useRef<(() => void) | null>(null)
  const { settings } = useSettingsStore()

  useEffect(() => {
    Promise.all([fetchRepos(), getServices(slug)]).then(([repos, svcData]) => {
      const found = repos.find((r) => r.repo_slug === slug)
      if (!found) { router.push("/"); return }
      setRepo(found)
      setAllRepos(repos)
      setServices(svcData.services || [])
    }).catch(() => router.push("/"))
  }, [slug, router])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages])

  function autoResize() {
    const el = textareaRef.current
    if (!el) return
    el.style.height = "auto"
    el.style.height = Math.min(el.scrollHeight, 120) + "px"
  }

  const send = useCallback(() => {
    const q = input.trim()
    if (!q || loading || !repo) return

    const userMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content: q,
      scope,
    }
    const assistantId = (Date.now() + 1).toString()
    const assistantMsg: Message = {
      id: assistantId,
      role: "assistant",
      content: "",
      thinking: [],
      thinkingExpanded: false,
      streaming: true,
    }

    setMessages((prev) => [...prev, userMsg, assistantMsg])
    setInput("")
    setLoading(true)
    if (textareaRef.current) textareaRef.current.style.height = "auto"

    const llmConfig: LLMConfig = {
      provider: settings.llm.provider,
      model: settings.llm.model,
      api_key: (settings.apiKeys ?? {})[settings.llm.provider],
      base_url: settings.llm.baseUrl,
      aws_secret_key: (settings.apiKeys ?? {})[`${settings.llm.provider}_secret`],
      aws_region: settings.llm.awsRegion,
      aws_session_token: settings.llm.awsSessionToken,
    }

    const embeddingConfig: EmbeddingConfig = {
      provider: settings.embedding.provider,
      model: settings.embedding.model,
      api_key: (settings.apiKeys ?? {})[`emb_${settings.embedding.provider}`],
    }

    const rerankerConfig: RerankerConfig = {
      provider: settings.reranker.provider,
      api_key: (settings.apiKeys ?? {})[`rnk_${settings.reranker.provider}`],
    }

    stopRef.current = askStream(
      repo.repo_slug,
      q,
      scope,
      (step) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, thinking: [...(m.thinking ?? []), step] }
              : m
          )
        )
      },
      (token) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId ? { ...m, content: m.content + token } : m
          )
        )
      },
      (meta) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, streaming: false, iterations: meta.iterations, tokensUsed: meta.tokens_used, responseFormat: meta.response_format }
              : m
          )
        )
        setLoading(false)
      },
      (err) => {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: err, isError: true, streaming: false }
              : m
          )
        )
        setLoading(false)
      },
      llmConfig,
      embeddingConfig,
      rerankerConfig,
    )
  }, [input, loading, repo, scope])

  function stop() {
    stopRef.current?.()
    stopRef.current = null
    setLoading(false)
    // Mark the in-flight assistant message as stopped
    setMessages((prev) =>
      prev.map((m) =>
        m.streaming ? { ...m, streaming: false, content: m.content || "Stopped." } : m
      )
    )
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send() }
  }

  const displayName = repo ? repo.repo_url.replace("https://github.com/", "") : slug

  return (
    <div className="flex h-screen overflow-hidden" style={{ background: "var(--bg-base)" }}>
      {/* Sidebar */}
      <AnimatePresence initial={false}>
        {sidebarOpen && (
          <motion.aside
            initial={{ width: 0, opacity: 0 }} animate={{ width: 240, opacity: 1 }}
            exit={{ width: 0, opacity: 0 }}
            transition={{ duration: 0.2, ease: "easeInOut" }}
            className="flex flex-col overflow-hidden shrink-0"
            style={{ background: "var(--bg-surface)", borderRight: "1px solid var(--border)" }}
          >
            <div className="flex flex-col flex-1 overflow-y-auto p-4 gap-5 w-[240px]">
              {/* Logo */}
              <Link href="/" className="flex items-center gap-2 mb-1">
                <div
                  className="w-6 h-6 rounded flex items-center justify-center shrink-0"
                  style={{ background: "var(--accent)" }}
                >
                  <GitBranch size={12} className="text-white" />
                </div>
                <span className="text-xs font-semibold tracking-widest uppercase" style={{ color: "var(--text-muted)" }}>
                  CodeLens
                </span>
              </Link>

              {/* Repos */}
              <div>
                <p className="text-[10px] uppercase tracking-widest mb-2 font-semibold" style={{ color: "var(--text-muted)" }}>
                  Repositories
                </p>
                {allRepos.map((r) => (
                  <Link
                    key={r.repo_slug}
                    href={`/repo/${r.repo_slug}`}
                    className="flex items-center gap-2 px-2 py-1.5 rounded-md text-xs transition-colors"
                    style={{
                      background: r.repo_slug === slug ? "var(--accent-glow)" : "transparent",
                      color: r.repo_slug === slug ? "var(--text-primary)" : "var(--text-secondary)",
                    }}
                  >
                    <div
                      className="w-1.5 h-1.5 rounded-full shrink-0"
                      style={{ background: r.repo_slug === slug ? "var(--accent)" : "var(--text-muted)" }}
                    />
                    <span className="truncate">{r.repo_url.replace("https://github.com/", "")}</span>
                  </Link>
                ))}
              </div>

              {/* Services / scope */}
              {services.length > 1 && (
                <div>
                  <p className="text-[10px] uppercase tracking-widest mb-2 font-semibold" style={{ color: "var(--text-muted)" }}>
                    Scope
                  </p>
                  {[{ name: "All", root_path: null }, ...services].map((svc) => (
                    <button
                      key={svc.name}
                      onClick={() => setScope(svc.root_path ?? null)}
                      className="flex items-center gap-2 w-full px-2 py-1.5 rounded-md text-xs transition-colors text-left"
                      style={{
                        background: scope === (svc.root_path ?? null) ? "var(--accent-glow)" : "transparent",
                        color: scope === (svc.root_path ?? null) ? "var(--text-primary)" : "var(--text-secondary)",
                      }}
                    >
                      <div
                        className="w-1.5 h-1.5 rounded-full shrink-0"
                        style={{
                          background: scope === (svc.root_path ?? null) ? "var(--accent)" : "var(--bg-muted)",
                          border: scope === (svc.root_path ?? null) ? "none" : "1px solid var(--border-strong)"
                        }}
                      />
                      <span className="truncate">{svc.name}</span>
                    </button>
                  ))}
                </div>
              )}

              {/* Bottom actions */}
              <div className="mt-auto flex flex-col gap-1">
                <Link
                  href="/"
                  className="flex items-center gap-2 px-2 py-2 rounded-md text-xs transition-colors"
                  style={{ color: "var(--text-secondary)" }}
                >
                  <Plus size={12} />
                  New repo
                </Link>
                <Link
                  href="/settings"
                  className="flex items-center gap-2 px-2 py-2 rounded-md text-xs transition-colors"
                  style={{ color: "var(--text-secondary)" }}
                >
                  <Settings size={12} />
                  Settings
                </Link>
                {repo && (
                  <div
                    className="mt-2 px-2 py-1.5 rounded-md text-xs"
                    style={{ background: "var(--bg-elevated)", color: "var(--text-muted)" }}
                  >
                    {repo.total_chunks.toLocaleString()} chunks · {repo.total_symbols.toLocaleString()} symbols
                  </div>
                )}
              </div>
            </div>
          </motion.aside>
        )}
      </AnimatePresence>

      {/* Sidebar toggle */}
      <button
        onClick={() => setSidebarOpen((v) => !v)}
        className="absolute left-0 top-1/2 -translate-y-1/2 z-10 flex items-center justify-center w-5 h-10 rounded-r-md transition-all"
        style={{
          left: sidebarOpen ? 240 : 0,
          background: "var(--bg-elevated)",
          border: "1px solid var(--border)",
          borderLeft: "none",
          color: "var(--text-muted)",
        }}
      >
        {sidebarOpen ? <ChevronLeft size={12} /> : <ChevronRight size={12} />}
      </button>

      {/* Main content */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top bar */}
        <div
          className="flex items-center justify-between px-5 py-3 shrink-0"
          style={{ borderBottom: "1px solid var(--border)" }}
        >
          <div className="flex items-center gap-2">
            <span className="text-sm font-medium mono" style={{ color: "var(--text-primary)", fontSize: "0.85rem" }}>
              {displayName}
            </span>
            {scope && (
              <span
                className="flex items-center gap-1 px-2 py-0.5 rounded-full text-xs mono"
                style={{ background: "var(--accent-glow)", color: "var(--accent)", border: "1px solid #6366F130" }}
              >
                <Layers size={10} />
                {scope}
                <button onClick={() => setScope(null)} className="ml-0.5 opacity-60 hover:opacity-100">
                  <X size={9} />
                </button>
              </span>
            )}
          </div>
          {repo && (
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>
              indexed {timeAgo(repo.indexed_at)}
            </span>
          )}
        </div>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto px-6 py-6 flex flex-col gap-6">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center h-full gap-6">
              <div className="text-center">
                <h2
                  className="text-2xl mb-2"
                  style={{ fontFamily: "Instrument Serif, serif", color: "var(--text-primary)" }}
                >
                  Ask anything about {displayName}
                </h2>
                <p className="text-sm" style={{ color: "var(--text-muted)" }}>
                  The agent will search the indexed codebase and cite exact file locations.
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-2 max-w-lg">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => { setInput(s); textareaRef.current?.focus() }}
                    className="px-3 py-2 rounded-lg text-sm transition-colors hover:opacity-80"
                    style={{
                      background: "var(--bg-surface)",
                      border: "1px solid var(--border)",
                      color: "var(--text-secondary)",
                    }}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg) => (
            <motion.div
              key={msg.id}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25 }}
            >
              {msg.role === "user" ? (
                <div className="flex justify-end">
                  <div
                    className="max-w-[75%] px-4 py-3 rounded-2xl rounded-tr-sm"
                    style={{ background: "var(--bg-elevated)", border: "1px solid var(--border)" }}
                  >
                    {msg.scope && (
                      <span
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs mb-2 mono"
                        style={{ background: "var(--accent-glow)", color: "var(--accent)", border: "1px solid #6366F130" }}
                      >
                        <Layers size={9} />
                        {msg.scope}
                      </span>
                    )}
                    <p className="text-sm" style={{ color: "var(--text-primary)" }}>{msg.content}</p>
                  </div>
                </div>
              ) : (
                <div className="max-w-[85%]">
                  {/* Thinking indicator */}
                  {(msg.thinking?.length ?? 0) > 0 && (
                    <ThinkingIndicator
                      steps={msg.thinking!}
                      expanded={thinkingExpanded[msg.id] ?? false}
                      onToggle={() =>
                        setThinkingExpanded((p) => ({ ...p, [msg.id]: !p[msg.id] }))
                      }
                      done={!msg.streaming}
                    />
                  )}

                  {/* Answer */}
                  <div
                    className="rounded-2xl rounded-tl-sm px-5 py-4"
                    style={{
                      background: msg.isError ? "#FEF2F2" : "var(--bg-surface)",
                      border: `1px solid ${msg.isError ? "#FECACA" : "var(--border)"}`,
                    }}
                  >
                    {msg.isError ? (
                      <div className="flex gap-3 items-start">
                        <div
                          className="mt-0.5 shrink-0 w-7 h-7 rounded-full flex items-center justify-center"
                          style={{ background: "#EF444415" }}
                        >
                          <AlertTriangle size={14} style={{ color: "#EF4444" }} />
                        </div>
                        <div className="flex flex-col gap-1">
                          <p className="text-sm font-semibold" style={{ color: "#EF4444" }}>
                            Request failed
                          </p>
                          <p className="text-sm leading-relaxed" style={{ color: "#7F1D1D" }}>
                            {msg.content}
                          </p>
                          <p className="text-xs mt-1" style={{ color: "#B91C1C" }}>
                            Check your API key and model selection in{" "}
                            <Link href="/settings" className="underline underline-offset-2 hover:opacity-80">
                              Settings
                            </Link>
                            .
                          </p>
                        </div>
                      </div>
                    ) : msg.content ? (
                      <div className="prose text-sm">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          components={{
                            h1({ children }) {
                              return (
                                <h1 className="text-xl font-bold mt-6 mb-3"
                                  style={{ color: "var(--text-primary)", letterSpacing: "-0.01em" }}>
                                  {children}
                                </h1>
                              )
                            },
                            h2({ children }) {
                              return (
                                <h2 className="text-base font-bold mt-5 mb-2"
                                  style={{ color: "var(--text-primary)", letterSpacing: "-0.01em" }}>
                                  {children}
                                </h2>
                              )
                            },
                            h3({ children }) {
                              return (
                                <h3 className="text-sm font-bold mt-4 mb-1.5"
                                  style={{ color: "var(--accent)" }}>
                                  {children}
                                </h3>
                              )
                            },
                            ul({ children }) {
                              return (
                                <ul className="md-ul my-2.5 pl-5 flex flex-col gap-1.5">
                                  {children}
                                </ul>
                              )
                            },
                            ol({ children }) {
                              return (
                                <ol className="md-ol my-2.5 pl-6 flex flex-col gap-1.5">
                                  {children}
                                </ol>
                              )
                            },
                            li({ children }) {
                              return (
                                <li className="text-sm leading-6" style={{ color: "var(--text-secondary)" }}>
                                  {children}
                                </li>
                              )
                            },
                            table({ children }) {
                              return (
                                <div className="my-3 rounded-lg overflow-hidden"
                                  style={{ border: "1px solid var(--border)" }}>
                                  <table className="w-full text-sm border-collapse">{children}</table>
                                </div>
                              )
                            },
                            thead({ children }) {
                              return (
                                <thead style={{ background: "var(--bg-elevated)" }}>{children}</thead>
                              )
                            },
                            th({ children }) {
                              return (
                                <th className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wider"
                                  style={{ color: "var(--text-muted)", borderBottom: "1px solid var(--border-strong)" }}>
                                  {children}
                                </th>
                              )
                            },
                            td({ children }) {
                              return (
                                <td className="px-3 py-2 text-sm"
                                  style={{ color: "var(--text-secondary)", borderBottom: "1px solid var(--border)" }}>
                                  {children}
                                </td>
                              )
                            },
                            strong({ children }) {
                              return (
                                <strong className="font-bold" style={{ color: "var(--text-primary)" }}>
                                  {children}
                                </strong>
                              )
                            },
                            code({ className, children, ...props }) {
                              const match = /language-(\w+)/.exec(className || "")
                              const inline = !match
                              if (inline) {
                                return (
                                  <code
                                    className={className}
                                    style={{
                                      color: "#15803D",
                                      background: "#F0FDF4",
                                      border: "1px solid #BBF7D0",
                                      borderRadius: 4,
                                      padding: "0.1em 0.35em",
                                      fontSize: "0.82em",
                                      fontFamily: "monospace",
                                    }}
                                    {...props}
                                  >
                                    {children}
                                  </code>
                                )
                              }
                              if (match[1] === "mermaid") {
                                return <MermaidBlock code={String(children).trim()} />
                              }
                              return (
                                <SyntaxHighlighter
                                  style={oneDark as never}
                                  language={match[1]}
                                  PreTag="div"
                                  customStyle={{
                                    background: "#1C1917",
                                    border: "1px solid #44403C",
                                    borderRadius: 8,
                                    fontSize: "0.8rem",
                                    margin: "0.75em 0",
                                    padding: "1em",
                                  }}
                                >
                                  {String(children).replace(/\n$/, "")}
                                </SyntaxHighlighter>
                              )
                            },
                            p({ children }) {
                              function renderTextWithCitations(text: string, baseKey: string) {
                                // Strip 【...】 markers — sources shown below the answer instead
                                const cleaned = text.replace(/【[^】]*】/g, "")
                                // Split on (file.py:42) refs
                                const parts = cleaned.split(/(\([^\s()]+\.[a-z]+(?::\d+)?\))/g)
                                return parts.map((part, j) => {
                                  const fileRef = part.match(/^\(([^\s()]+\.[a-z]+)(?::(\d+))?\)$/)
                                  if (fileRef) {
                                    return (
                                      <FileRef
                                        key={`${baseKey}-${j}`}
                                        path={fileRef[1]}
                                        line={fileRef[2] ? parseInt(fileRef[2]) : undefined}
                                        onClick={(path, line) => setFileViewer({ path, line })}
                                      />
                                    )
                                  }
                                  return <span key={`${baseKey}-${j}`}>{part}</span>
                                })
                              }
                              return (
                                <p className="my-2.5 leading-7" style={{ color: "var(--text-secondary)" }}>
                                  {Array.isArray(children)
                                    ? children.map((child, i) =>
                                        typeof child === "string"
                                          ? renderTextWithCitations(child, String(i))
                                          : child
                                      )
                                    : children}
                                </p>
                              )
                            },
                          }}
                        >
                          {msg.content}
                        </ReactMarkdown>
                      </div>
                    ) : (
                      <div className="flex items-center gap-2">
                        <Loader2 size={13} className="animate-spin" style={{ color: "var(--accent)" }} />
                        <span className="text-sm" style={{ color: "var(--text-muted)" }}>Thinking...</span>
                      </div>
                    )}

                    {/* Sources — files read during agent loop */}
                    {!msg.isError && !msg.streaming && (() => {
                      const files = Array.from(new Set(
                        (msg.thinking ?? []).flatMap((s) => [
                          ...(s.files_found ?? []),
                          ...(s.path ? [s.path] : []),
                        ]).filter(Boolean)
                      ))
                      if (!files.length) return null
                      return (
                        <div className="mt-3 flex flex-wrap gap-1.5 items-center">
                          <span className="text-xs mr-1" style={{ color: "var(--text-muted)" }}>Sources</span>
                          {files.map((f) => (
                            <FileRef
                              key={f}
                              path={f}
                              onClick={(path) => setFileViewer({ path })}
                            />
                          ))}
                        </div>
                      )
                    })()}

                    {/* Meta footer */}
                    {!msg.isError && !msg.streaming && msg.iterations != null && (
                      <div className="flex items-center gap-3 mt-3 pt-3" style={{ borderTop: "1px solid var(--border)" }}>
                        {msg.responseFormat && msg.responseFormat !== "full" && (
                          <FormatBadge format={msg.responseFormat} />
                        )}
                        <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                          {msg.iterations} iteration{msg.iterations !== 1 ? "s" : ""}
                        </span>
                        {msg.tokensUsed && (
                          <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                            {msg.tokensUsed.toLocaleString()} tokens
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </motion.div>
          ))}
          <div ref={bottomRef} />
        </div>

        {/* Input bar */}
        <div
          className="px-5 py-4 shrink-0"
          style={{ borderTop: "1px solid var(--border)", background: "var(--bg-base)" }}
        >
          <div
            className="flex items-end gap-3 rounded-xl px-4 py-3"
            style={{ background: "var(--bg-surface)", border: "1px solid var(--border-strong)" }}
          >
            {/* Scope selector */}
            {services.length > 1 && (
              <select
                value={scope ?? ""}
                onChange={(e) => setScope(e.target.value || null)}
                className="text-xs rounded-md px-2 py-1.5 outline-none appearance-none shrink-0"
                style={{
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  color: "var(--text-secondary)",
                  cursor: "pointer",
                }}
              >
                <option value="">All</option>
                {services.map((s) => (
                  <option key={s.name} value={s.root_path}>{s.name}</option>
                ))}
              </select>
            )}

            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => { setInput(e.target.value); autoResize() }}
              onKeyDown={handleKeyDown}
              placeholder="Ask about this codebase..."
              rows={1}
              className="flex-1 bg-transparent outline-none resize-none text-sm py-0.5"
              style={{
                color: "var(--text-primary)",
                lineHeight: "1.5",
                maxHeight: 120,
              }}
            />

            {loading ? (
              <button
                onClick={stop}
                title="Stop"
                className="flex items-center justify-center w-8 h-8 rounded-lg transition-all shrink-0"
                style={{
                  background: "#EF444420",
                  color: "#EF4444",
                  cursor: "pointer",
                }}
              >
                <Square size={14} fill="currentColor" />
              </button>
            ) : (
              <button
                onClick={send}
                disabled={!input.trim()}
                className="flex items-center justify-center w-8 h-8 rounded-lg transition-all shrink-0"
                style={{
                  background: input.trim() ? "var(--accent)" : "var(--bg-elevated)",
                  color: input.trim() ? "white" : "var(--text-muted)",
                  cursor: input.trim() ? "pointer" : "not-allowed",
                }}
              >
                <Send size={14} />
              </button>
            )}
          </div>
          <p className="text-center mt-2 text-xs" style={{ color: "var(--text-muted)" }}>
            Enter to send · Shift+Enter for newline
          </p>
        </div>
      </div>

      {/* File viewer panel */}
      <AnimatePresence>
        {fileViewer && repo && (
          <>
            <div
              className="fixed inset-0 z-40"
              onClick={() => setFileViewer(null)}
            />
            <FileViewer
              path={fileViewer.path}
              line={fileViewer.line}
              repoUrl={repo.repo_url}
              onClose={() => setFileViewer(null)}
            />
          </>
        )}
      </AnimatePresence>
    </div>
  )
}
