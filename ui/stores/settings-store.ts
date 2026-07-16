"use client"
import { create } from "zustand"
import { persist } from "zustand/middleware"

export interface AppSettings {
  llm: {
    provider: string
    baseUrl?: string
    model: string
    awsRegion?: string
    awsSessionToken?: string
  }
  embedding: {
    provider: string
    baseUrl?: string
    model: string
  }
  reranker: {
    provider: string
  }
  /** API keys stored per-provider so switching providers never leaks keys. */
  apiKeys: Record<string, string>
  agent: {
    maxIterations: number
    codeContextBudget: number
    responseBudget: number
  }
  ui: {
    theme: "dark" | "light" | "system"
    showAgentThinking: boolean
    sidebarCollapsed: boolean
  }
}

const DEFAULT_SETTINGS: AppSettings = {
  llm: { provider: "google", model: "gemini-2.0-flash" },
  embedding: { provider: "local", model: "sentence-transformers/all-MiniLM-L6-v2" },
  reranker: { provider: "none" },
  apiKeys: {},
  agent: { maxIterations: 8, codeContextBudget: 12000, responseBudget: 4000 },
  ui: { theme: "dark", showAgentThinking: true, sidebarCollapsed: false },
}

interface SettingsStore {
  settings: AppSettings
  updateLlm: (patch: Partial<AppSettings["llm"]>) => void
  updateEmbedding: (patch: Partial<AppSettings["embedding"]>) => void
  updateReranker: (patch: Partial<AppSettings["reranker"]>) => void
  setApiKey: (provider: string, key: string) => void
  updateAgent: (patch: Partial<AppSettings["agent"]>) => void
  updateUi: (patch: Partial<AppSettings["ui"]>) => void
  reset: () => void
}

export const useSettingsStore = create<SettingsStore>()(
  persist(
    (set) => ({
      settings: DEFAULT_SETTINGS,
      updateLlm: (patch) =>
        set((s) => ({ settings: { ...s.settings, llm: { ...s.settings.llm, ...patch } } })),
      updateEmbedding: (patch) =>
        set((s) => ({ settings: { ...s.settings, embedding: { ...s.settings.embedding, ...patch } } })),
      updateReranker: (patch) =>
        set((s) => ({ settings: { ...s.settings, reranker: { ...s.settings.reranker, ...patch } } })),
      setApiKey: (provider, key) =>
        set((s) => ({ settings: { ...s.settings, apiKeys: { ...(s.settings.apiKeys ?? {}), [provider]: key } } })),
      updateAgent: (patch) =>
        set((s) => ({ settings: { ...s.settings, agent: { ...s.settings.agent, ...patch } } })),
      updateUi: (patch) =>
        set((s) => ({ settings: { ...s.settings, ui: { ...s.settings.ui, ...patch } } })),
      reset: () => set({ settings: DEFAULT_SETTINGS }),
    }),
    {
      name: "codelens-settings",
      version: 1,
      migrate: (persisted: unknown, version: number) => {
        const s = persisted as AppSettings & { apiKeys?: Record<string, string> }
        if (version < 1) {
          // Migrate old schema: apiKey was stored on llm/embedding/reranker objects
          const keys: Record<string, string> = {}
          const old = s as unknown as {
            llm?: { apiKey?: string }
            embedding?: { apiKey?: string }
            reranker?: { apiKey?: string }
          }
          if (old.llm?.apiKey) keys[s.llm?.provider ?? ""] = old.llm.apiKey
          if (old.embedding?.apiKey) keys[`emb_${s.embedding?.provider ?? ""}`] = old.embedding.apiKey
          if (old.reranker?.apiKey) keys[`rnk_${s.reranker?.provider ?? ""}`] = old.reranker.apiKey
          return { ...s, apiKeys: keys }
        }
        return { ...s, apiKeys: s.apiKeys ?? {} }
      },
    }
  )
)
