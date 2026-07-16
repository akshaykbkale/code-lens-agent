import { type ClassValue, clsx } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function slugToDisplayName(slug: string): string {
  // github.com_pallets_flask → pallets/flask
  return slug
    .replace(/^github\.com_/, "")
    .replace(/^gitlab\.com_/, "")
    .replace(/_/g, "/")
}

export function repoUrlToSlug(url: string): string {
  try {
    const parsed = new URL(url)
    const path = parsed.pathname.replace(/^\//, "").replace(/\.git$/, "")
    return `${parsed.hostname}_${path.replace(/\//g, "_")}`
  } catch {
    return url.replace(/[^a-zA-Z0-9-]/g, "_")
  }
}

export function formatNumber(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`
  return n.toString()
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`
  return `${bytes} B`
}

export function timeAgo(isoDate: string): string {
  const diff = Date.now() - new Date(isoDate).getTime()
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return "just now"
  if (mins < 60) return `${mins}m ago`
  const hrs = Math.floor(mins / 60)
  if (hrs < 24) return `${hrs}h ago`
  const days = Math.floor(hrs / 24)
  return `${days}d ago`
}

export function isGitHubUrl(str: string): boolean {
  return /^https?:\/\/(www\.)?(github|gitlab)\.com\/[\w.-]+\/[\w.-]+/.test(str) ||
    /^[\w.-]+\/[\w.-]+$/.test(str)
}
