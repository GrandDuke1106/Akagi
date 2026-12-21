import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Cpu, FolderOpen, RefreshCw, Sparkles, AlertTriangle, CheckCircle2 } from 'lucide-react'
import { open as openFileDialog } from '@tauri-apps/plugin-dialog'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { toast } from '@/components/ui/sonner'
import { JANRI_4P, NATIVE_3P, NATIVE_4P } from '@/lib/nativeBots'
import { invoke } from '@/lib/tauri'
import { useConfigStore } from '@/stores/configStore'
import {
  DEFAULT_JANRI_CONFIG,
  type JanriBackend,
  type JanriConfig,
  type JanriEngineStatus,
} from '@/types'

const RULESET_OPTIONS = [
  'auto',
  'mahjong-soul',
  'mahjong-soul-tonpu',
  'mahjong-soul-tournament',
  'mahjong-soul-sanma',
  'mahjong-soul-sanma-tonpu',
  'mahjong-soul-sanma-marudori',
  'tenhou-hanchan',
  'tenhou-tonpu',
  'tenhou-sanma-hanchan',
  'tenhou-sanma-tonpu',
  'riichi-dev-openskill',
  'sanma-openskill',
  'm-league',
] as const

const BACKEND_OPTIONS: { value: JanriBackend; labelKey: string }[] = [
  { value: 'cuda_bf16', labelKey: 'janri.backend.cuda_bf16' },
  { value: 'cuda_fp32', labelKey: 'janri.backend.cuda_fp32' },
  { value: 'torch_cpu', labelKey: 'janri.backend.torch_cpu' },
  { value: 'pure_cpu', labelKey: 'janri.backend.pure_cpu' },
]

function formatBytes(bytes: number | null): string {
  if (bytes == null || !Number.isFinite(bytes)) return ''
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
}

export function JanriSettingsCard({ onActiveChanged }: { onActiveChanged?: () => void }) {
  const { t } = useTranslation()
  const config = useConfigStore((s) => s.config)
  const setConfig = useConfigStore((s) => s.setConfig)

  const storedJanri = config?.bot.janri ?? DEFAULT_JANRI_CONFIG
  const [editedDraft, setEditedDraft] = useState<JanriConfig | null>(null)
  const [status, setStatus] = useState<JanriEngineStatus | null>(null)
  const [probing, setProbing] = useState(false)
  const [saving, setSaving] = useState(false)
  const [toggling, setToggling] = useState(false)

  const draft = editedDraft ?? storedJanri
  const setDraft = (
    next: JanriConfig | ((cur: JanriConfig) => JanriConfig),
  ) => {
    setEditedDraft((cur) => {
      const base = cur ?? storedJanri
      return typeof next === 'function' ? next(base) : next
    })
  }

  const probe = async () => {
    setProbing(true)
    try {
      const s = await invoke<JanriEngineStatus>('janri_engine_status')
      setStatus(s)
    } catch (e) {
      toast.error(t('janri.settings.probe_failed'), { description: String(e) })
    } finally {
      setProbing(false)
    }
  }

  useEffect(() => {
    let cancelled = false
    invoke<JanriEngineStatus>('janri_engine_status')
      .then((s) => {
        if (!cancelled) setStatus(s)
      })
      .catch(() => {
        /* surfaced when user clicks Probe */
      })
    return () => {
      cancelled = true
    }
  }, [])

  if (!config) return null

  const isActive4p = config.bot.active_4p === JANRI_4P
  const isActive3p = config.bot.active_3p === JANRI_4P
  const dirty = JSON.stringify(draft) !== JSON.stringify(storedJanri)

  const browseWeights = async (field: 'weights_path' | 'weights_path_3p') => {
    try {
      const picked = await openFileDialog({
        multiple: false,
        directory: false,
        filters: [{ name: 'Safetensors weights', extensions: ['safetensors'] }],
      })
      if (typeof picked === 'string') {
        setDraft((cur) => ({ ...cur, [field]: picked }))
      }
    } catch (e) {
      toast.error(String(e))
    }
  }

  const save = async () => {
    setSaving(true)
    try {
      const next = {
        ...config,
        bot: {
          ...config.bot,
          janri: draft,
        },
      }
      await invoke('update_config', { newConfig: next })
      setConfig(next)
      setEditedDraft(null)
      toast.success(t('janri.settings.saved'))
      await probe()
    } catch (e) {
      toast.error(t('janri.settings.save_failed'), { description: String(e) })
    } finally {
      setSaving(false)
    }
  }

  const toggleActive = async (mode: '4p' | '3p', checked: boolean) => {
    setToggling(true)
    try {
      const fallback = mode === '3p' ? NATIVE_3P : NATIVE_4P
      const target = checked ? JANRI_4P : fallback
      await invoke('set_active_bot', { mode, name: target })
      setConfig({
        ...config,
        bot: {
          ...config.bot,
          [mode === '3p' ? 'active_3p' : 'active_4p']: target,
        },
      })
      onActiveChanged?.()
    } catch (e) {
      toast.error(t('bots.activate_failed'), { description: String(e) })
    } finally {
      setToggling(false)
    }
  }

  const numField = (
    key: keyof JanriConfig,
    raw: string,
    opts?: { float?: boolean; min?: number; max?: number },
  ) => {
    const parsed = opts?.float ? Number.parseFloat(raw) : Number.parseInt(raw, 10)
    if (Number.isNaN(parsed)) return
    let val = parsed
    if (opts?.min !== undefined) val = Math.max(opts.min, val)
    if (opts?.max !== undefined) val = Math.min(opts.max, val)
    setDraft((cur) => ({ ...cur, [key]: val }))
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div className="space-y-1">
            <CardTitle className="flex items-center gap-2">
              <Sparkles className="h-5 w-5 text-violet-400" />
              {t('janri.settings.title')}
              <Badge variant="outline" className="font-mono text-xs">
                v1 / v2 FTT
              </Badge>
              {status?.loaded && status.generation && (
                <Badge
                  variant="secondary"
                  className={
                    status.generation === 'v2'
                      ? 'bg-violet-500/20 text-violet-300'
                      : 'bg-sky-500/20 text-sky-300'
                  }
                >
                  4P: {status.generation === 'v2' ? 'v2 FTT' : 'v1'} · d{status.d_model}×L{status.num_layers}
                </Badge>
              )}
              {status?.configured_3p && status.loaded_3p && status.generation_3p && (
                <Badge
                  variant="secondary"
                  className="bg-emerald-500/20 text-emerald-300"
                >
                  3P: {status.generation_3p === 'v2' ? 'v2 FTT' : status.generation_3p} · d{status.d_model_3p}×L{status.num_layers_3p}
                </Badge>
              )}
            </CardTitle>
            <CardDescription>{t('janri.settings.description')}</CardDescription>
          </div>

          <div className="flex items-center gap-3 flex-wrap">
            <div className="flex items-center gap-2">
              <Label htmlFor="janri-active-4p" className="text-xs text-muted-foreground">
                {t('janri.settings.use_4p')}
              </Label>
              <Switch
                id="janri-active-4p"
                checked={isActive4p}
                disabled={toggling}
                onCheckedChange={(v) => void toggleActive('4p', v)}
              />
            </div>
            <div className="flex items-center gap-2">
              <Label htmlFor="janri-active-3p" className="text-xs text-muted-foreground">
                {t('janri.settings.use_3p')}
              </Label>
              <Switch
                id="janri-active-3p"
                checked={isActive3p}
                disabled={toggling}
                onCheckedChange={(v) => void toggleActive('3p', v)}
              />
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={() => void probe()}
              disabled={probing}
              className="gap-1.5"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${probing ? 'animate-spin' : ''}`} />
              {t('janri.settings.probe_btn')}
            </Button>
          </div>
        </div>
      </CardHeader>

      <CardContent className="grid gap-4">
        {/* Live engine status strip */}
        {status && (
          <div className="rounded-lg border border-border bg-muted/20 p-3 text-xs space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              {status.loaded ? (
                <span className="inline-flex items-center gap-1.5 font-medium text-emerald-400">
                  <CheckCircle2 className="h-4 w-4" />
                  {t('janri.settings.status_ready')}
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 font-medium text-amber-400">
                  <AlertTriangle className="h-4 w-4" />
                  {t('janri.settings.status_not_loaded')}
                </span>
              )}
              {status.active_backend && (
                <Badge variant="outline" className="font-mono text-[11px] gap-1">
                  <Cpu className="h-3 w-3" />
                  {status.active_backend}
                </Badge>
              )}
              <Badge variant="outline" className="font-mono text-[11px]">
                {status.libtorch_compiled
                  ? t('janri.settings.libtorch_yes')
                  : t('janri.settings.libtorch_no')}
              </Badge>
              {status.file_size_bytes != null && (
                <span className="text-muted-foreground font-mono">
                  {formatBytes(status.file_size_bytes)}
                </span>
              )}
            </div>
            {status.fallback_reason && (
              <div className="text-amber-400">{status.fallback_reason}</div>
            )}
            {status.error && (
              <div className="text-rose-400 break-all">{status.error}</div>
            )}
            {status.error_3p && (
              <div className="text-rose-400 break-all">{status.error_3p}</div>
            )}
          </div>
        )}

        {/* 4P & 3P Weights file pickers */}
        <div className="grid gap-1.5">
          <Label>{t('janri.settings.weights_path')}</Label>
          <div className="flex gap-2">
            <Input
              value={draft.weights_path}
              onChange={(e) => setDraft({ ...draft, weights_path: e.target.value })}
              placeholder="/home/john/Janri/models/janri_v2_soup.safetensors"
              className="font-mono text-xs"
            />
            <Button
              type="button"
              variant="outline"
              onClick={() => void browseWeights('weights_path')}
              className="shrink-0 gap-1.5"
            >
              <FolderOpen className="h-4 w-4" />
              {t('janri.settings.browse')}
            </Button>
          </div>
          <span className="text-xs text-muted-foreground">
            {t('janri.settings.weights_hint')}
          </span>
        </div>

        <div className="grid gap-1.5">
          <Label>{t('janri.settings.weights_path_3p')}</Label>
          <div className="flex gap-2">
            <Input
              value={draft.weights_path_3p ?? ''}
              onChange={(e) => setDraft({ ...draft, weights_path_3p: e.target.value })}
              placeholder="/home/john/Janri/models/janri_v2_sanma.safetensors"
              className="font-mono text-xs"
            />
            <Button
              type="button"
              variant="outline"
              onClick={() => void browseWeights('weights_path_3p')}
              className="shrink-0 gap-1.5"
            >
              <FolderOpen className="h-4 w-4" />
              {t('janri.settings.browse')}
            </Button>
          </div>
          <span className="text-xs text-muted-foreground">
            {t('janri.settings.weights_3p_hint')}
          </span>
        </div>

        {/* Backend, CUDA device, Ruleset */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="grid gap-1.5">
            <Label>{t('janri.settings.backend')}</Label>
            <Select
              value={draft.backend}
              onValueChange={(v) => setDraft({ ...draft, backend: v as JanriBackend })}
            >
              <SelectTrigger className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {BACKEND_OPTIONS.map((opt) => (
                  <SelectItem key={opt.value} value={opt.value}>
                    {t(opt.labelKey)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="grid gap-1.5">
            <Label>{t('janri.settings.ruleset')}</Label>
            <Select
              value={draft.ruleset}
              onValueChange={(v) => setDraft({ ...draft, ruleset: v })}
            >
              <SelectTrigger className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {RULESET_OPTIONS.map((r) => (
                  <SelectItem key={r} value={r}>
                    {r === 'auto' ? t('janri.settings.ruleset_auto') : r}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="grid gap-1.5">
            <Label>{t('janri.settings.cuda_device')}</Label>
            <Input
              type="number"
              min={0}
              max={15}
              disabled={draft.backend !== 'cuda_bf16' && draft.backend !== 'cuda_fp32'}
              value={draft.cuda_device}
              onChange={(e) => numField('cuda_device', e.target.value, { min: 0, max: 15 })}
            />
          </div>
        </div>

        {/* Search & Tactical Gating */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 pt-1">
          <div className="grid gap-1">
            <Label className="text-xs">{t('janri.settings.search_worlds')}</Label>
            <Input
              type="number"
              min={0}
              max={256}
              value={draft.search_worlds}
              onChange={(e) => numField('search_worlds', e.target.value, { min: 0, max: 256 })}
            />
          </div>
          <div className="grid gap-1">
            <Label className="text-xs">{t('janri.settings.search_depth')}</Label>
            <Input
              type="number"
              min={1}
              max={8}
              value={draft.search_depth}
              onChange={(e) => numField('search_depth', e.target.value, { min: 1, max: 8 })}
            />
          </div>
          <div className="grid gap-1">
            <Label className="text-xs">{t('janri.settings.search_budget_ms')}</Label>
            <Input
              type="number"
              min={20}
              max={5000}
              step={50}
              value={draft.search_budget_ms}
              onChange={(e) =>
                numField('search_budget_ms', e.target.value, { min: 20, max: 5000 })
              }
            />
          </div>
          <div className="grid gap-1">
            <Label className="text-xs">{t('janri.settings.search_top_k')}</Label>
            <Input
              type="number"
              min={2}
              max={12}
              value={draft.search_top_k}
              onChange={(e) => numField('search_top_k', e.target.value, { min: 2, max: 12 })}
            />
          </div>
          <div className="grid gap-1">
            <Label className="text-xs">{t('janri.settings.deal_in_penalty')}</Label>
            <Input
              type="number"
              min={0}
              max={5}
              step={0.05}
              value={draft.deal_in_penalty}
              onChange={(e) =>
                numField('deal_in_penalty', e.target.value, { float: true, min: 0, max: 5 })
              }
            />
          </div>
          <div className="grid gap-1">
            <Label className="text-xs">{t('janri.settings.top_k_show')}</Label>
            <Input
              type="number"
              min={1}
              max={10}
              value={draft.top_k_show}
              onChange={(e) => numField('top_k_show', e.target.value, { min: 1, max: 10 })}
            />
          </div>
          <div className="flex items-center justify-between rounded-md border border-border px-2.5 py-2">
            <Label htmlFor="janri-minogashi" className="text-xs cursor-pointer">
              {t('janri.settings.minogashi_gate')}
            </Label>
            <Switch
              id="janri-minogashi"
              checked={draft.minogashi_gate}
              onCheckedChange={(v) => setDraft({ ...draft, minogashi_gate: v })}
            />
          </div>
          <div className="flex items-center justify-between rounded-md border border-border px-2.5 py-2">
            <Label htmlFor="janri-search-force" className="text-xs cursor-pointer">
              {t('janri.settings.search_force')}
            </Label>
            <Switch
              id="janri-search-force"
              checked={draft.search_force}
              onCheckedChange={(v) => setDraft({ ...draft, search_force: v })}
            />
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-border pt-3">
          <span className="text-xs text-muted-foreground">
            {t('janri.settings.hot_reload_note')}
          </span>
          <Button onClick={() => void save()} disabled={saving || !dirty}>
            {saving ? t('common.saving') : t('common.save')}
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
