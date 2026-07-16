"use client"
import { useState, useEffect, useRef } from "react"
import { useRouter } from "next/navigation"
import { motion, AnimatePresence } from "framer-motion"
import { ArrowRight, Loader2, Settings, GitBranch, AlertCircle, Trash2, RefreshCw } from "lucide-react"
import Link from "next/link"
import { isGitHubUrl, repoUrlToSlug } from "@/lib/utils"
import { fetchRepos, deleteRepo, reindexRepo, type Repo } from "@/lib/api"

const SUGGESTIONS = [
  "pallets/flask",
  "fastapi/fastapi",
  "django/django",
  "expressjs/express",
  "vuejs/vue",
]

export default function LandingPage() {
  const router = useRouter()
  const inputRef = useRef<HTMLInputElement>(null)
  const [url, setUrl] = useState("")
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(false)
  const [repos, setRepos] = useState<Repo[]>([])
  const [repoAction, setRepoAction] = useState<Record<string, "deleting" | "reindexing">>({})

  useEffect(() => {
    fetchRepos().then(setRepos).catch(() => {})
    inputRef.current?.focus()
  }, [])

  async function handleDelete(e: React.MouseEvent, slug: string) {
    e.preventDefault()
    setRepoAction((p) => ({ ...p, [slug]: "deleting" }))
    try {
      await deleteRepo(slug)
      setRepos((p) => p.filter((r) => r.repo_slug !== slug))
    } finally {
      setRepoAction((p) => { const n = { ...p }; delete n[slug]; return n })
    }
  }

  async function handleReindex(e: React.MouseEvent, slug: string) {
    e.preventDefault()
    setRepoAction((p) => ({ ...p, [slug]: "reindexing" }))
    try {
      await reindexRepo(slug)
      const updated = await fetchRepos()
      setRepos(updated)
    } finally {
      setRepoAction((p) => { const n = { ...p }; delete n[slug]; return n })
    }
  }

  async function handleSubmit(e?: React.FormEvent) {
    e?.preventDefault()
    const val = url.trim()
    if (!val) return
    if (!isGitHubUrl(val)) {
      setError("Enter a GitHub repo URL (e.g. github.com/owner/repo) or owner/repo shorthand.")
      return
    }
    setError("")
    setLoading(true)

    // Normalise to full URL
    const fullUrl = val.startsWith("http") ? val : `https://github.com/${val}`
    const slug = repoUrlToSlug(fullUrl)

    // Check if already indexed
    const alreadyIndexed = repos.find(
      (r) => r.repo_url === fullUrl || r.repo_slug === slug
    )
    if (alreadyIndexed) {
      router.push(`/repo/${alreadyIndexed.repo_slug}`)
      return
    }

    // Navigate to indexing page
    const encoded = encodeURIComponent(fullUrl)
    router.push(`/repo/indexing?url=${encoded}`)
  }

  function fillSuggestion(s: string) {
    setUrl(s)
    setError("")
    inputRef.current?.focus()
  }

  const fadeUp = {
    hidden: { opacity: 0, y: 16 },
    visible: (i: number) => ({
      opacity: 1, y: 0,
      transition: { duration: 0.4, delay: i * 0.08, ease: "easeOut" as const },
    }),
  }

  return (
    <div
      className="dot-grid min-h-screen flex flex-col items-center justify-center px-6 py-16"
      style={{ background: "var(--bg-base)" }}
    >
      {/* Header nav */}
      <motion.div
        className="absolute top-5 right-6 flex items-center gap-3"
        initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.6 }}
      >
        {repos.length > 0 && (
          <span style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>
            {repos.length} repo{repos.length !== 1 ? "s" : ""} indexed
          </span>
        )}
        <Link
          href="/settings"
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm transition-colors"
          style={{
            background: "var(--bg-surface)",
            border: "1px solid var(--border)",
            color: "var(--text-secondary)",
          }}
        >
          <Settings size={13} />
          Settings
        </Link>
      </motion.div>

      <div className="w-full max-w-xl flex flex-col items-center gap-8">
        {/* Logo / Title */}
        <div className="text-center flex flex-col items-center gap-3">
          <motion.div
            custom={0} variants={fadeUp} initial="hidden" animate="visible"
            className="flex items-center gap-2 mb-1"
          >
            <div
              className="w-8 h-8 rounded-lg flex items-center justify-center"
              style={{ background: "var(--accent)", boxShadow: "0 0 20px #6366F140" }}
            >
              <GitBranch size={16} className="text-white" />
            </div>
            <span className="text-sm font-semibold tracking-wide" style={{ color: "var(--text-secondary)" }}>
              CODELENS
            </span>
          </motion.div>

          <motion.h1
            custom={1} variants={fadeUp} initial="hidden" animate="visible"
            className="text-5xl leading-tight tracking-tight"
            style={{ fontFamily: "Instrument Serif, serif", color: "var(--text-primary)" }}
          >
            Understand any codebase.
          </motion.h1>

          <motion.p
            custom={2} variants={fadeUp} initial="hidden" animate="visible"
            className="text-base"
            style={{ color: "var(--text-secondary)" }}
          >
            Paste a GitHub URL. Ask questions in plain English. Get cited, accurate answers.
          </motion.p>
        </div>

        {/* URL input */}
        <motion.form
          custom={3} variants={fadeUp} initial="hidden" animate="visible"
          onSubmit={handleSubmit}
          className="w-full"
        >
          <div
            className="relative flex items-center rounded-xl overflow-hidden accent-pulse"
            style={{
              background: "var(--bg-surface)",
              border: `1px solid ${error ? "var(--error)" : "var(--border-strong)"}`,
              transition: "border-color 0.2s",
            }}
          >
            <span
              className="absolute left-4 text-sm mono"
              style={{ color: "var(--text-muted)", userSelect: "none" }}
            >
              github.com/
            </span>
            <input
              ref={inputRef}
              value={url}
              onChange={(e) => { setUrl(e.target.value); setError("") }}
              placeholder="owner/repo or full URL"
              className="flex-1 bg-transparent pl-[108px] pr-4 py-4 text-base outline-none"
              style={{
                color: "var(--text-primary)",
                fontFamily: "JetBrains Mono, monospace",
                fontSize: "0.9rem",
              }}
              onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
            />
            <button
              type="submit"
              disabled={loading || !url.trim()}
              className="m-2 flex items-center gap-2 px-4 py-2.5 rounded-lg text-sm font-medium transition-all"
              style={{
                background: url.trim() ? "var(--accent)" : "var(--bg-elevated)",
                color: url.trim() ? "white" : "var(--text-muted)",
                cursor: url.trim() ? "pointer" : "not-allowed",
              }}
            >
              {loading ? <Loader2 size={15} className="animate-spin" /> : <ArrowRight size={15} />}
              {loading ? "Checking..." : "Go"}
            </button>
          </div>

          <AnimatePresence>
            {error && (
              <motion.div
                initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                className="flex items-center gap-2 mt-2 text-sm px-1"
                style={{ color: "var(--error)" }}
              >
                <AlertCircle size={13} />
                {error}
              </motion.div>
            )}
          </AnimatePresence>
        </motion.form>

        {/* Suggestions */}
        <motion.div
          custom={4} variants={fadeUp} initial="hidden" animate="visible"
          className="flex flex-col items-center gap-3 w-full"
        >
          <span className="text-xs uppercase tracking-widest" style={{ color: "var(--text-muted)" }}>
            Try
          </span>
          <div className="flex flex-wrap justify-center gap-2">
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                onClick={() => fillSuggestion(s)}
                className="px-3 py-1.5 rounded-full text-sm mono transition-all hover:scale-105"
                style={{
                  background: "var(--bg-surface)",
                  border: "1px solid var(--border)",
                  color: "var(--text-secondary)",
                  fontSize: "0.8rem",
                }}
              >
                {s}
              </button>
            ))}
          </div>
        </motion.div>

        {/* Previously indexed repos */}
        {repos.length > 0 && (
          <motion.div
            custom={5} variants={fadeUp} initial="hidden" animate="visible"
            className="w-full"
          >
            <div className="flex items-center gap-2 mb-3">
              <div className="h-px flex-1" style={{ background: "var(--border)" }} />
              <span className="text-xs uppercase tracking-widest" style={{ color: "var(--text-muted)" }}>
                Indexed repos
              </span>
              <div className="h-px flex-1" style={{ background: "var(--border)" }} />
            </div>
            <div className="flex flex-col gap-1.5">
              {repos.slice(0, 6).map((r) => {
                const action = repoAction[r.repo_slug]
                return (
                  <div
                    key={r.repo_slug}
                    className="flex items-center justify-between px-4 py-3 rounded-lg group"
                    style={{
                      background: "var(--bg-surface)",
                      border: "1px solid var(--border)",
                      opacity: action ? 0.6 : 1,
                      transition: "opacity 0.2s",
                    }}
                  >
                    <Link href={`/repo/${r.repo_slug}`} className="flex items-center gap-2 flex-1 min-w-0">
                      <div
                        className="w-1.5 h-1.5 rounded-full shrink-0"
                        style={{ background: r.status === "ready" ? "var(--success)" : "var(--warning)" }}
                      />
                      <span className="text-sm mono truncate" style={{ color: "var(--text-primary)", fontSize: "0.85rem" }}>
                        {r.repo_url.replace("https://github.com/", "")}
                      </span>
                    </Link>
                    <div className="flex items-center gap-2 shrink-0 ml-3">
                      <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                        {r.total_chunks.toLocaleString()} chunks
                      </span>
                      {/* Reindex button */}
                      <button
                        onClick={(e) => handleReindex(e, r.repo_slug)}
                        disabled={!!action}
                        title="Re-index"
                        className="p-1.5 rounded-md opacity-0 group-hover:opacity-100 transition-opacity hover:opacity-80"
                        style={{ background: "var(--bg-elevated)", color: "var(--text-muted)" }}
                      >
                        {action === "reindexing"
                          ? <Loader2 size={12} className="animate-spin" />
                          : <RefreshCw size={12} />}
                      </button>
                      {/* Delete button */}
                      <button
                        onClick={(e) => handleDelete(e, r.repo_slug)}
                        disabled={!!action}
                        title="Delete"
                        className="p-1.5 rounded-md opacity-0 group-hover:opacity-100 transition-opacity hover:opacity-80"
                        style={{ background: "var(--bg-elevated)", color: "var(--error)" }}
                      >
                        {action === "deleting"
                          ? <Loader2 size={12} className="animate-spin" />
                          : <Trash2 size={12} />}
                      </button>
                    </div>
                  </div>
                )
              })}
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}
