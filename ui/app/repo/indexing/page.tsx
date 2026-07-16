"use client"
import { useEffect, useState, useRef, Suspense } from "react"
import { useRouter, useSearchParams } from "next/navigation"
import { motion, AnimatePresence } from "framer-motion"
import { CheckCircle2, Circle, Loader2, AlertCircle, GitBranch } from "lucide-react"
import { indexRepo, type IndexResponse } from "@/lib/api"
import { useSettingsStore } from "@/stores/settings-store"
import Link from "next/link"

interface Step {
  id: string
  label: string
  status: "pending" | "running" | "done" | "error"
  detail?: string
}

const INITIAL_STEPS: Step[] = [
  { id: "clone", label: "Cloning repository", status: "pending" },
  { id: "parse", label: "Parsing source files", status: "pending" },
  { id: "chunk", label: "Creating code chunks", status: "pending" },
  { id: "embed", label: "Generating embeddings", status: "pending" },
  { id: "graph", label: "Building symbol graph", status: "pending" },
  { id: "index", label: "Indexing for search", status: "pending" },
  { id: "summary", label: "Generating repo summary", status: "pending" },
]

function StepIcon({ status }: { status: Step["status"] }) {
  if (status === "done")
    return <CheckCircle2 size={16} style={{ color: "var(--success)", flexShrink: 0 }} />
  if (status === "running")
    return <Loader2 size={16} className="animate-spin" style={{ color: "var(--accent)", flexShrink: 0 }} />
  if (status === "error")
    return <AlertCircle size={16} style={{ color: "var(--error)", flexShrink: 0 }} />
  return <Circle size={16} style={{ color: "var(--text-muted)", flexShrink: 0 }} />
}

function IndexingContent() {
  const router = useRouter()
  const params = useSearchParams()
  const repoUrl = params.get("url") || ""
  const repoName = repoUrl.replace("https://github.com/", "").replace("https://gitlab.com/", "")
  const { settings } = useSettingsStore()

  const [steps, setSteps] = useState<Step[]>(INITIAL_STEPS)
  const [progress, setProgress] = useState(0)
  const [result, setResult] = useState<IndexResponse | null>(null)
  const [error, setError] = useState("")
  const started = useRef(false)

  function setStepStatus(id: string, status: Step["status"], detail?: string) {
    setSteps((prev) =>
      prev.map((s) => (s.id === id ? { ...s, status, detail: detail ?? s.detail } : s))
    )
  }

  useEffect(() => {
    if (!repoUrl || started.current) return
    started.current = true

    async function run() {
      // Simulate step progression while real indexing runs
      const stepIds = ["clone", "parse", "chunk", "embed", "graph", "index", "summary"]
      let stepIdx = 0

      setStepStatus("clone", "running")
      setProgress(5)

      const ticker = setInterval(() => {
        if (stepIdx < stepIds.length - 1) {
          setStepStatus(stepIds[stepIdx], "done")
          stepIdx++
          setStepStatus(stepIds[stepIdx], "running")
          setProgress(Math.min(95, 5 + stepIdx * 13))
        }
      }, 3200)

      try {
        const llmConfig = {
          provider: settings.llm.provider,
          model: settings.llm.model,
          api_key: (settings.apiKeys ?? {})[settings.llm.provider],
          base_url: settings.llm.baseUrl,
          aws_secret_key: (settings.apiKeys ?? {})[`${settings.llm.provider}_secret`],
          aws_region: settings.llm.awsRegion,
          aws_session_token: settings.llm.awsSessionToken,
        }
        const embeddingConfig = {
          provider: settings.embedding.provider,
          model: settings.embedding.model,
          api_key: (settings.apiKeys ?? {})[`emb_${settings.embedding.provider}`],
        }
        const rerankerConfig = {
          provider: settings.reranker.provider,
          api_key: (settings.apiKeys ?? {})[`rnk_${settings.reranker.provider}`],
        }
        const res = await indexRepo(repoUrl, "main", llmConfig, embeddingConfig, rerankerConfig)
        clearInterval(ticker)
        // Mark all remaining steps as done
        setSteps((prev) => prev.map((s) => ({ ...s, status: "done" })))
        setProgress(100)
        setResult(res)

        // Auto-navigate after brief celebration pause
        setTimeout(() => {
          router.push(`/repo/${res.repo_slug}`)
        }, 2000)
      } catch (e) {
        clearInterval(ticker)
        setStepStatus(stepIds[stepIdx], "error", (e as Error).message)
        setError((e as Error).message)
        setProgress(0)
      }
    }

    run()
  }, [repoUrl, router])

  const doneCount = steps.filter((s) => s.status === "done").length

  return (
    <div
      className="dot-grid min-h-screen flex flex-col items-center justify-center px-6 py-16"
      style={{ background: "var(--bg-base)" }}
    >
      <div className="w-full max-w-lg flex flex-col gap-8">
        {/* Header */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center gap-2 mb-1">
            <div
              className="w-7 h-7 rounded-lg flex items-center justify-center"
              style={{ background: "var(--accent)" }}
            >
              <GitBranch size={14} className="text-white" />
            </div>
            <Link href="/" className="text-xs tracking-widest uppercase" style={{ color: "var(--text-muted)" }}>
              CodeLens
            </Link>
          </div>
          <h1 className="text-2xl font-semibold" style={{ color: "var(--text-primary)" }}>
            {repoName}
          </h1>
          <p className="text-sm" style={{ color: "var(--text-secondary)" }}>
            {result ? "Indexing complete!" : error ? "Indexing failed." : "Indexing repository..."}
          </p>
        </div>

        {/* Progress bar */}
        <div className="w-full h-1.5 rounded-full overflow-hidden" style={{ background: "var(--bg-elevated)" }}>
          <motion.div
            className="h-full rounded-full shimmer-bar"
            style={{ background: "linear-gradient(90deg, var(--accent), #818cf8)" }}
            animate={{ width: `${progress}%` }}
            transition={{ duration: 0.5, ease: "easeOut" }}
          />
        </div>
        <p className="text-xs -mt-6" style={{ color: "var(--text-muted)" }}>
          {doneCount} / {steps.length} steps complete
        </p>

        {/* Steps list */}
        <div
          className="rounded-xl p-5 flex flex-col gap-3"
          style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
        >
          {steps.map((step, i) => (
            <motion.div
              key={step.id}
              initial={{ opacity: 0, x: -8 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.05 }}
              className="flex items-start gap-3"
            >
              <StepIcon status={step.status} />
              <div className="flex flex-col gap-0.5">
                <span
                  className="text-sm"
                  style={{
                    color: step.status === "running"
                      ? "var(--text-primary)"
                      : step.status === "done"
                        ? "var(--text-secondary)"
                        : step.status === "error"
                          ? "var(--error)"
                          : "var(--text-muted)",
                    fontWeight: step.status === "running" ? 500 : 400,
                  }}
                >
                  {step.label}
                </span>
                {step.detail && (
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    {step.detail}
                  </span>
                )}
              </div>
            </motion.div>
          ))}
        </div>

        {/* Result stats */}
        <AnimatePresence>
          {result && (
            <motion.div
              initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
              className="rounded-xl p-5 flex flex-wrap gap-6"
              style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
            >
              {[
                { label: "Files", value: result.total_files.toLocaleString() },
                { label: "Chunks", value: result.total_chunks.toLocaleString() },
                { label: "Symbols", value: result.total_symbols.toLocaleString() },
                { label: "Services", value: result.services.length.toString() },
              ].map(({ label, value }) => (
                <div key={label} className="flex flex-col gap-0.5">
                  <span className="text-xl font-semibold" style={{ color: "var(--text-primary)" }}>
                    {value}
                  </span>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    {label}
                  </span>
                </div>
              ))}
            </motion.div>
          )}

          {error && (
            <motion.div
              initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
              className="rounded-xl p-4 flex items-start gap-3"
              style={{ background: "#EF444410", border: "1px solid #EF444430" }}
            >
              <AlertCircle size={16} style={{ color: "var(--error)", flexShrink: 0, marginTop: 2 }} />
              <div className="flex flex-col gap-2">
                <p className="text-sm" style={{ color: "var(--error)" }}>{error}</p>
                <button
                  onClick={() => { started.current = false; setSteps(INITIAL_STEPS); setError("") }}
                  className="text-xs underline self-start"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Retry
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}

export default function IndexingPage() {
  return (
    <Suspense fallback={null}>
      <IndexingContent />
    </Suspense>
  )
}
