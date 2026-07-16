"use client"
import { useState, useEffect } from "react"
import { motion, AnimatePresence } from "framer-motion"
import {
  ChevronLeft, Check, Loader2, Wifi, WifiOff, Eye, EyeOff,
  GitBranch, RefreshCw, AlertCircle, CheckCircle2
} from "lucide-react"
import Link from "next/link"
import { useSettingsStore } from "@/stores/settings-store"
import { LLM_PROVIDERS, EMBEDDING_PROVIDERS, RERANKER_PROVIDERS, type ProviderInfo } from "@/lib/providers"
import { fetchProviderModels, type LiveModel } from "@/lib/api"

type Tab = "llm" | "embedding" | "reranker" | "advanced"

// Connection status indicator
function StatusBadge({ status }: { status: "idle" | "checking" | "ok" | "error" }) {
  if (status === "idle") return null
  return (
    <span
      className="flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full"
      style={{
        background: status === "ok" ? "#22C55E15" : status === "error" ? "#EF444415" : "var(--bg-elevated)",
        color: status === "ok" ? "var(--success)" : status === "error" ? "var(--error)" : "var(--text-muted)",
        border: `1px solid ${status === "ok" ? "#22C55E30" : status === "error" ? "#EF444430" : "var(--border)"}`,
      }}
    >
      {status === "checking" && <Loader2 size={11} className="animate-spin" />}
      {status === "ok" && <CheckCircle2 size={11} />}
      {status === "error" && <AlertCircle size={11} />}
      {status === "checking" ? "Checking..." : status === "ok" ? "Connected" : "Failed"}
    </span>
  )
}

// Provider selection card
function ProviderCard({
  provider, selected, onClick
}: { provider: ProviderInfo; selected: boolean; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="relative flex flex-col gap-1.5 p-4 rounded-xl text-left transition-all"
      style={{
        background: selected ? "var(--accent-glow)" : "var(--bg-elevated)",
        border: `1px solid ${selected ? "var(--accent)" : "var(--border)"}`,
        cursor: "pointer",
      }}
    >
      {selected && (
        <div
          className="absolute top-3 right-3 w-5 h-5 rounded-full flex items-center justify-center"
          style={{ background: "var(--accent)" }}
        >
          <Check size={11} className="text-white" />
        </div>
      )}
      <div className="flex items-center gap-2">
        <span
          className="text-xs px-2 py-0.5 rounded-full uppercase font-semibold tracking-wide"
          style={{
            background: provider.type === "cloud" ? "#6366F115" : "#22C55E15",
            color: provider.type === "cloud" ? "var(--accent)" : "var(--success)",
          }}
        >
          {provider.type}
        </span>
      </div>
      <span className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
        {provider.name}
      </span>
      <span className="text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
        {provider.description}
      </span>
    </button>
  )
}

// Masked API key input
function ApiKeyInput({
  value, onChange, placeholder
}: { value: string; onChange: (v: string) => void; placeholder?: string }) {
  const [show, setShow] = useState(false)
  return (
    <div className="flex items-center gap-2">
      <div
        className="flex-1 flex items-center rounded-lg overflow-hidden"
        style={{ background: "var(--bg-elevated)", border: "1px solid var(--border-strong)" }}
      >
        <input
          type={show ? "text" : "password"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder ?? "sk-..."}
          className="flex-1 bg-transparent px-3 py-2.5 text-sm outline-none mono"
          style={{ color: "var(--text-primary)", fontFamily: "JetBrains Mono, monospace", fontSize: "0.82rem" }}
        />
        <button
          type="button"
          onClick={() => setShow((v) => !v)}
          className="px-3 py-2.5 transition-opacity hover:opacity-70"
          style={{ color: "var(--text-muted)" }}
        >
          {show ? <EyeOff size={14} /> : <Eye size={14} />}
        </button>
      </div>
    </div>
  )
}

// Text input helper
function FieldInput({
  label, value, onChange, placeholder, hint
}: { label: string; value: string; onChange: (v: string) => void; placeholder?: string; hint?: string }) {
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>{label}</label>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className="px-3 py-2.5 rounded-lg text-sm outline-none mono"
        style={{
          background: "var(--bg-elevated)",
          border: "1px solid var(--border-strong)",
          color: "var(--text-primary)",
          fontFamily: "JetBrains Mono, monospace",
          fontSize: "0.82rem",
        }}
      />
      {hint && <p className="text-xs" style={{ color: "var(--text-muted)" }}>{hint}</p>}
    </div>
  )
}

// Number input helper
function NumberInput({
  label, value, onChange, min, max, hint
}: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; hint?: string }) {
  return (
    <div className="flex items-center justify-between gap-4 py-2">
      <div>
        <p className="text-sm" style={{ color: "var(--text-primary)" }}>{label}</p>
        {hint && <p className="text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>{hint}</p>}
      </div>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        onChange={(e) => onChange(parseInt(e.target.value) || value)}
        className="w-24 px-3 py-1.5 rounded-lg text-sm outline-none text-right mono"
        style={{
          background: "var(--bg-elevated)",
          border: "1px solid var(--border-strong)",
          color: "var(--text-primary)",
          fontFamily: "JetBrains Mono, monospace",
        }}
      />
    </div>
  )
}

// Detected Ollama models
function OllamaDetector({ baseUrl, onSelect }: { baseUrl: string; onSelect: (model: string) => void }) {
  const [models, setModels] = useState<{ name: string; size: number }[]>([])
  const [status, setStatus] = useState<"idle" | "checking" | "ok" | "error">("idle")
  const [selected, setSelected] = useState("")

  async function detect() {
    setStatus("checking")
    try {
      const url = baseUrl.replace(/\/$/, "")
      const res = await fetch(`${url}/api/tags`)
      const data = await res.json()
      const ms = (data.models || []).map((m: { name: string; size: number }) => ({
        name: m.name, size: m.size,
      }))
      setModels(ms)
      setStatus("ok")
      if (ms.length > 0 && !selected) {
        setSelected(ms[0].name)
        onSelect(ms[0].name)
      }
    } catch {
      setStatus("error")
      setModels([])
    }
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <button
          onClick={detect}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs transition-all"
          style={{
            background: "var(--bg-elevated)",
            border: "1px solid var(--border)",
            color: "var(--text-secondary)",
          }}
        >
          {status === "checking" ? <Loader2 size={12} className="animate-spin" /> : <RefreshCw size={12} />}
          Detect models
        </button>
        <StatusBadge status={status} />
      </div>

      {models.length > 0 && (
        <div
          className="rounded-lg overflow-hidden"
          style={{ border: "1px solid var(--border)" }}
        >
          {models.map((m) => (
            <button
              key={m.name}
              onClick={() => { setSelected(m.name); onSelect(m.name) }}
              className="flex items-center justify-between w-full px-4 py-2.5 text-sm transition-colors hover:opacity-80"
              style={{
                background: selected === m.name ? "var(--accent-glow)" : "var(--bg-elevated)",
                borderBottom: "1px solid var(--border)",
                color: selected === m.name ? "var(--text-primary)" : "var(--text-secondary)",
              }}
            >
              <div className="flex items-center gap-2">
                <div
                  className="w-3 h-3 rounded-full border-2 flex items-center justify-center"
                  style={{
                    borderColor: selected === m.name ? "var(--accent)" : "var(--text-muted)",
                    background: selected === m.name ? "var(--accent)" : "transparent",
                  }}
                >
                  {selected === m.name && <div className="w-1.5 h-1.5 rounded-full bg-white" />}
                </div>
                <span className="mono text-xs">{m.name}</span>
              </div>
              <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                {(m.size / 1e9).toFixed(1)} GB
              </span>
            </button>
          ))}
        </div>
      )}

      {status === "error" && (
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          Could not connect to Ollama at {baseUrl}. Make sure Ollama is running.
        </p>
      )}
    </div>
  )
}

// Model selector with live-fetch capability
function ModelSelector({
  provider,
  apiKey,
  baseUrl,
  value,
  onChange,
  extra,
}: {
  provider: ProviderInfo
  apiKey?: string
  baseUrl?: string
  value: string
  onChange: (v: string) => void
  extra?: { awsSecretKey?: string; awsRegion?: string; awsSessionToken?: string }
}) {
  const [liveModels, setLiveModels] = useState<LiveModel[] | null>(null)
  const [fetchStatus, setFetchStatus] = useState<"idle" | "loading" | "ok" | "error">("idle")
  const [errorMsg, setErrorMsg] = useState("")

  const models = liveModels ?? provider.models
  // Bedrock: can fetch with IAM role (no keys) or with explicit keys
  const canFetch = provider.id !== "custom" && (
    provider.type === "local" || !!apiKey || provider.id === "bedrock"
  )

  async function fetchLive() {
    setFetchStatus("loading")
    setErrorMsg("")
    try {
      const result = await fetchProviderModels(provider.id, apiKey, baseUrl, extra)
      if (result.error || result.models.length === 0) {
        setFetchStatus("error")
        setErrorMsg(result.error ?? "No models returned")
      } else {
        setLiveModels(result.models)
        setFetchStatus("ok")
        if (!result.models.find((m) => m.id === value)) {
          onChange(result.models[0].id)
        }
      }
    } catch (e) {
      setFetchStatus("error")
      setErrorMsg(String(e))
    }
  }

  if (models.length === 0) return null

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between">
        <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
          Model
        </label>
        {canFetch && (
          <button
            onClick={fetchLive}
            disabled={fetchStatus === "loading"}
            title={!apiKey && provider.type === "cloud" ? "Enter API key to fetch live models" : "Fetch live model list from provider"}
            className="flex items-center gap-1 text-xs px-2 py-1 rounded-lg transition-all disabled:opacity-50"
            style={{
              background: fetchStatus === "ok" ? "#22C55E15" : "var(--bg-elevated)",
              border: `1px solid ${fetchStatus === "ok" ? "#22C55E40" : "var(--border)"}`,
              color: fetchStatus === "ok" ? "var(--success)" : fetchStatus === "error" ? "var(--error)" : "var(--text-muted)",
            }}
          >
            {fetchStatus === "loading"
              ? <Loader2 size={10} className="animate-spin" />
              : fetchStatus === "ok"
              ? <CheckCircle2 size={10} />
              : <RefreshCw size={10} />}
            {fetchStatus === "ok"
              ? `${liveModels!.length} live`
              : fetchStatus === "error"
              ? "Retry"
              : "Fetch live"}
          </button>
        )}
      </div>

      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="px-3 py-2.5 rounded-lg text-sm outline-none mono"
        style={{
          background: "var(--bg-elevated)",
          border: "1px solid var(--border-strong)",
          color: "var(--text-primary)",
        }}
      >
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name ?? m.id}{"note" in m && m.note ? ` — ${m.note}` : ""}
          </option>
        ))}
      </select>

      {fetchStatus === "error" && (
        <p className="text-xs" style={{ color: "var(--error)" }}>{errorMsg}</p>
      )}
    </div>
  )
}

export default function SettingsPage() {
  const { settings, updateLlm, updateEmbedding, updateReranker, setApiKey, updateAgent, reset } = useSettingsStore()
  const [tab, setTab] = useState<Tab>("llm")
  const [saved, setSaved] = useState(false)

  function save() {
    setSaved(true)
    setTimeout(() => setSaved(false), 2000)
  }

  const tabs: { id: Tab; label: string }[] = [
    { id: "llm", label: "LLM Provider" },
    { id: "embedding", label: "Embeddings" },
    { id: "reranker", label: "Reranker" },
    { id: "advanced", label: "Advanced" },
  ]

  const selectedLlm = LLM_PROVIDERS.find((p) => p.id === settings.llm.provider) ?? LLM_PROVIDERS[0]
  const selectedEmb = EMBEDDING_PROVIDERS.find((p) => p.id === settings.embedding.provider) ?? EMBEDDING_PROVIDERS[0]

  return (
    <div className="dot-grid min-h-screen" style={{ background: "var(--bg-base)" }}>
      <div className="max-w-3xl mx-auto px-6 py-10">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="flex items-center gap-1.5 text-sm transition-opacity hover:opacity-70"
              style={{ color: "var(--text-muted)" }}
            >
              <ChevronLeft size={14} />
              Back
            </Link>
            <div className="w-px h-4" style={{ background: "var(--border)" }} />
            <div className="flex items-center gap-2">
              <div
                className="w-6 h-6 rounded flex items-center justify-center"
                style={{ background: "var(--accent)" }}
              >
                <GitBranch size={12} className="text-white" />
              </div>
              <span className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>Settings</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={reset}
              className="px-3 py-1.5 rounded-lg text-xs transition-colors"
              style={{
                background: "var(--bg-surface)",
                border: "1px solid var(--border)",
                color: "var(--text-muted)",
              }}
            >
              Reset defaults
            </button>
            <button
              onClick={save}
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-sm font-medium transition-all"
              style={{ background: "var(--accent)", color: "white" }}
            >
              {saved ? <Check size={13} /> : null}
              {saved ? "Saved!" : "Save"}
            </button>
          </div>
        </div>

        {/* Tabs */}
        <div
          className="flex gap-1 p-1 rounded-xl mb-8"
          style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
        >
          {tabs.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              className="flex-1 py-2 rounded-lg text-sm font-medium transition-all"
              style={{
                background: tab === t.id ? "var(--bg-elevated)" : "transparent",
                color: tab === t.id ? "var(--text-primary)" : "var(--text-muted)",
                border: tab === t.id ? "1px solid var(--border)" : "1px solid transparent",
              }}
            >
              {t.label}
            </button>
          ))}
        </div>

        <AnimatePresence mode="wait">
          <motion.div
            key={tab}
            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.15 }}
          >
            {/* LLM Provider tab */}
            {tab === "llm" && (
              <div className="flex flex-col gap-6">
                <div>
                  <h2 className="text-sm font-semibold mb-1" style={{ color: "var(--text-secondary)" }}>
                    CLOUD PROVIDERS
                  </h2>
                  <div className="grid grid-cols-3 gap-3 mt-3">
                    {LLM_PROVIDERS.filter(p => p.type === "cloud").map((p) => (
                      <ProviderCard
                        key={p.id}
                        provider={p}
                        selected={settings.llm.provider === p.id}
                        onClick={() => {
                          updateLlm({
                            provider: p.id,
                            model: p.models.find(m => m.isDefault)?.id ?? p.models[0]?.id ?? "",
                            baseUrl: undefined,
                          })
                        }}
                      />
                    ))}
                  </div>
                </div>

                <div>
                  <h2 className="text-sm font-semibold mb-1" style={{ color: "var(--text-secondary)" }}>
                    LOCAL PROVIDERS
                  </h2>
                  <div className="grid grid-cols-3 gap-3 mt-3">
                    {LLM_PROVIDERS.filter(p => p.type === "local").map((p) => (
                      <ProviderCard
                        key={p.id}
                        provider={p}
                        selected={settings.llm.provider === p.id}
                        onClick={() => {
                          updateLlm({
                            provider: p.id,
                            model: "",
                            baseUrl: p.defaultBaseUrl,
                          })
                        }}
                      />
                    ))}
                  </div>
                </div>

                {/* Configuration panel */}
                <div
                  className="rounded-xl p-5 flex flex-col gap-4"
                  style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
                >
                  <h3 className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
                    Configuration — {selectedLlm.name}
                  </h3>

                  {selectedLlm.requiresApiKey && (
                    <div className="flex flex-col gap-1.5">
                      <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                        API Key
                      </label>
                      <ApiKeyInput
                        value={(settings.apiKeys ?? {})[selectedLlm.id] ?? ""}
                        onChange={(v) => setApiKey(selectedLlm.id, v)}
                      />
                    </div>
                  )}

                  {selectedLlm.id === "bedrock" && (
                    <div className="flex flex-col gap-4">
                      <div
                        className="rounded-lg px-3 py-2.5 text-xs"
                        style={{ background: "var(--bg-elevated)", color: "var(--text-muted)", border: "1px solid var(--border)" }}
                      >
                        AWS uses a <strong>key pair</strong> instead of a single API key — Access Key ID (username) + Secret Access Key (password). Leave both blank to use an IAM role or <code>AWS_*</code> environment variables.
                      </div>
                      <div className="flex flex-col gap-1.5">
                        <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                          Access Key ID
                        </label>
                        <ApiKeyInput
                          value={(settings.apiKeys ?? {})["bedrock"] ?? ""}
                          onChange={(v) => setApiKey("bedrock", v)}
                          placeholder="AKIAIOSFODNN7EXAMPLE"
                        />
                      </div>
                      <div className="flex flex-col gap-1.5">
                        <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                          Secret Access Key
                        </label>
                        <ApiKeyInput
                          value={(settings.apiKeys ?? {})["bedrock_secret"] ?? ""}
                          onChange={(v) => setApiKey("bedrock_secret", v)}
                          placeholder="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
                        />
                      </div>
                      <FieldInput
                        label="Region"
                        value={settings.llm.awsRegion ?? "us-east-1"}
                        onChange={(v) => updateLlm({ awsRegion: v })}
                        placeholder="us-east-1"
                        hint="us-east-1 · us-west-2 · eu-central-1 · ap-southeast-1"
                      />
                      <div className="flex flex-col gap-1.5">
                        <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                          Session Token <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>(optional — for temporary STS credentials)</span>
                        </label>
                        <ApiKeyInput
                          value={settings.llm.awsSessionToken ?? ""}
                          onChange={(v) => updateLlm({ awsSessionToken: v })}
                          placeholder="Leave blank unless using STS / AWS SSO"
                        />
                      </div>
                    </div>
                  )}

                  {selectedLlm.type === "local" && (
                    <>
                      <FieldInput
                        label="Base URL"
                        value={settings.llm.baseUrl ?? selectedLlm.defaultBaseUrl ?? ""}
                        onChange={(v) => updateLlm({ baseUrl: v })}
                        placeholder={selectedLlm.defaultBaseUrl}
                      />
                      {selectedLlm.id === "ollama" && (
                        <OllamaDetector
                          baseUrl={settings.llm.baseUrl ?? selectedLlm.defaultBaseUrl ?? "http://localhost:11434"}
                          onSelect={(model) => updateLlm({ model })}
                        />
                      )}
                    </>
                  )}

                  <ModelSelector
                    provider={selectedLlm}
                    apiKey={(settings.apiKeys ?? {})[selectedLlm.id]}
                    baseUrl={settings.llm.baseUrl}
                    value={settings.llm.model}
                    onChange={(model) => updateLlm({ model })}
                    extra={selectedLlm.id === "bedrock" ? {
                      awsSecretKey: (settings.apiKeys ?? {})["bedrock_secret"],
                      awsRegion: settings.llm.awsRegion ?? "us-east-1",
                      awsSessionToken: settings.llm.awsSessionToken,
                    } : undefined}
                  />

                  {(selectedLlm.type === "local" || selectedLlm.id === "custom") && (
                    <div className="flex flex-col gap-1.5">
                      <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                        Model name (if not auto-detected)
                      </label>
                      <input
                        value={settings.llm.model}
                        onChange={(e) => updateLlm({ model: e.target.value })}
                        placeholder="e.g. llama3.1:latest"
                        className="px-3 py-2.5 rounded-lg text-sm outline-none mono"
                        style={{
                          background: "var(--bg-elevated)",
                          border: "1px solid var(--border-strong)",
                          color: "var(--text-primary)",
                          fontFamily: "JetBrains Mono, monospace",
                          fontSize: "0.82rem",
                        }}
                      />
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Embedding tab */}
            {tab === "embedding" && (
              <div className="flex flex-col gap-6">
                <div className="grid grid-cols-3 gap-3">
                  {EMBEDDING_PROVIDERS.map((p) => (
                    <ProviderCard
                      key={p.id}
                      provider={p}
                      selected={settings.embedding.provider === p.id}
                      onClick={() => {
                        updateEmbedding({
                          provider: p.id,
                          model: p.models.find(m => m.isDefault)?.id ?? p.models[0]?.id ?? "",
                          baseUrl: p.defaultBaseUrl,
                        })
                      }}
                    />
                  ))}
                </div>

                <div
                  className="rounded-xl p-5 flex flex-col gap-4"
                  style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
                >
                  <h3 className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
                    Configuration — {selectedEmb.name}
                  </h3>

                  {selectedEmb.requiresApiKey && (
                    <div className="flex flex-col gap-1.5">
                      <label className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>API Key</label>
                      <ApiKeyInput
                        value={(settings.apiKeys ?? {})[`emb_${selectedEmb.id}`] ?? ""}
                        onChange={(v) => setApiKey(`emb_${selectedEmb.id}`, v)}
                      />
                    </div>
                  )}

                  <ModelSelector
                    provider={selectedEmb}
                    apiKey={(settings.apiKeys ?? {})[`emb_${selectedEmb.id}`]}
                    value={settings.embedding.model}
                    onChange={(model) => updateEmbedding({ model })}
                  />
                </div>
              </div>
            )}

            {/* Reranker tab */}
            {tab === "reranker" && (
              <div className="flex flex-col gap-6">
                <div className="flex flex-col gap-3">
                  {RERANKER_PROVIDERS.map((p) => (
                    <div
                      key={p.id}
                      onClick={() => updateReranker({ provider: p.id })}
                      className="flex items-start gap-4 p-4 rounded-xl text-left transition-all cursor-pointer"
                      style={{
                        background: settings.reranker.provider === p.id ? "var(--accent-glow)" : "var(--bg-surface)",
                        border: `1px solid ${settings.reranker.provider === p.id ? "var(--accent)" : "var(--border)"}`,
                      }}
                    >
                      <div
                        className="mt-0.5 w-4 h-4 rounded-full border-2 flex items-center justify-center shrink-0"
                        style={{
                          borderColor: settings.reranker.provider === p.id ? "var(--accent)" : "var(--text-muted)",
                          background: settings.reranker.provider === p.id ? "var(--accent)" : "transparent",
                        }}
                      >
                        {settings.reranker.provider === p.id && (
                          <div className="w-1.5 h-1.5 rounded-full bg-white" />
                        )}
                      </div>
                      <div className="flex flex-col gap-1">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
                            {p.name}
                          </span>
                          {p.type === "local" && p.id !== "none" && (
                            <span
                              className="text-xs px-2 py-0.5 rounded-full"
                              style={{ background: "#22C55E15", color: "var(--success)" }}
                            >
                              local
                            </span>
                          )}
                        </div>
                        <span className="text-xs" style={{ color: "var(--text-muted)" }}>{p.description}</span>
                        {p.requiresApiKey && settings.reranker.provider === p.id && (
                          <div className="mt-2">
                            <ApiKeyInput
                              value={(settings.apiKeys ?? {})[`rnk_${p.id}`] ?? ""}
                              onChange={(v) => setApiKey(`rnk_${p.id}`, v)}
                              placeholder="API key..."
                            />
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Advanced tab */}
            {tab === "advanced" && (
              <div className="flex flex-col gap-6">
                <div
                  className="rounded-xl p-5 flex flex-col"
                  style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
                >
                  <h3 className="text-sm font-semibold mb-4" style={{ color: "var(--text-secondary)" }}>
                    Agent Behavior
                  </h3>
                  <div style={{ borderTop: "1px solid var(--border)" }}>
                    <NumberInput
                      label="Max iterations"
                      hint="How many search-then-answer loops before giving up"
                      value={settings.agent.maxIterations}
                      onChange={(v) => updateAgent({ maxIterations: v })}
                      min={1} max={20}
                    />
                    <div style={{ borderTop: "1px solid var(--border)" }}>
                      <NumberInput
                        label="Code context budget"
                        hint="Max tokens of code context passed to the LLM"
                        value={settings.agent.codeContextBudget}
                        onChange={(v) => updateAgent({ codeContextBudget: v })}
                        min={4000} max={50000}
                      />
                    </div>
                    <div style={{ borderTop: "1px solid var(--border)" }}>
                      <NumberInput
                        label="Response budget"
                        hint="Max tokens for the final answer"
                        value={settings.agent.responseBudget}
                        onChange={(v) => updateAgent({ responseBudget: v })}
                        min={500} max={8000}
                      />
                    </div>
                  </div>
                </div>

                <div
                  className="rounded-xl p-5"
                  style={{ background: "var(--bg-surface)", border: "1px solid var(--border)" }}
                >
                  <h3 className="text-sm font-semibold mb-1" style={{ color: "var(--text-secondary)" }}>
                    Current Configuration
                  </h3>
                  <p className="text-xs mb-4" style={{ color: "var(--text-muted)" }}>
                    Set environment variables in the backend .env file to match:
                  </p>
                  <pre
                    className="text-xs p-4 rounded-lg overflow-x-auto"
                    style={{
                      background: "var(--bg-base)",
                      border: "1px solid var(--border)",
                      color: "var(--text-secondary)",
                      fontFamily: "JetBrains Mono, monospace",
                    }}
                  >
{`CODE_AGENT_LLM_PROVIDER=${settings.llm.provider}
CODE_AGENT_LLM_MODEL=${settings.llm.model}
${settings.llm.baseUrl ? `CODE_AGENT_LLM_BASE_URL=${settings.llm.baseUrl}` : ""}
${(settings.apiKeys ?? {})[settings.llm.provider] && settings.llm.provider !== "ollama" ? `CODE_AGENT_${settings.llm.provider.toUpperCase()}_API_KEY=<your-key>` : ""}
CODE_AGENT_EMBEDDING_PROVIDER=${settings.embedding.provider}
CODE_AGENT_EMBEDDING_MODEL=${settings.embedding.model}
CODE_AGENT_RERANKER_PROVIDER=${settings.reranker.provider}`}
                  </pre>
                </div>
              </div>
            )}
          </motion.div>
        </AnimatePresence>
      </div>
    </div>
  )
}
