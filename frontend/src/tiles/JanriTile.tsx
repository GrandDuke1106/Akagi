import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui/badge'
import { Mahgen } from '@/components/Mahgen'
import { TileFrame } from '@/components/TileFrame'
import { TILE_LABELS_34, mjaiToMahgen } from '@/lib/tileIdx'
import { useNotifyStore } from '@/stores/notifyStore'
import type { Breakpoint } from '@/tiles/defaults'
import type { JanriHudMeta } from '@/types'

type AuxTab = 'danger' | 'waits' | 'owns'

const RANK_COLORS = [
  'bg-emerald-500',
  'bg-sky-500',
  'bg-amber-500',
  'bg-rose-500',
] as const

const ENDING_KEYS = [
  'janri.ending.self_tsumo',
  'janri.ending.self_ron',
  'janri.ending.self_deal_in',
  'janri.ending.opp_tsumo',
  'janri.ending.lateral_ron',
  'janri.ending.draw_tenpai',
  'janri.ending.draw_noten',
  'janri.ending.abortive',
] as const

const ENDING_COLORS = [
  'bg-emerald-500',
  'bg-teal-500',
  'bg-rose-500',
  'bg-orange-500',
  'bg-amber-500',
  'bg-sky-500',
  'bg-slate-400',
  'bg-zinc-500',
] as const

const OPP_KEYS = [
  'janri.opp.shimocha',
  'janri.opp.toimen',
  'janri.opp.kamicha',
] as const

function pickJanriMeta(meta: Record<string, unknown> | undefined): JanriHudMeta | null {
  if (!meta || typeof meta !== 'object') return null
  const j = (meta as Record<string, unknown>).janri
  if (!j || typeof j !== 'object') return null
  const rec = j as Partial<JanriHudMeta>
  if (!Array.isArray(rec.rank_probs) || rec.rank_probs.length !== 4) return null
  return rec as JanriHudMeta
}

function isInHand(mask: number, tileIdx: number): boolean {
  if (!Number.isFinite(mask) || tileIdx < 0 || tileIdx >= 34) return false
  // Use BigInt because JavaScript bitwise shifts truncate to 32 bits and tiles 32..33 exceed 32 bits.
  return (BigInt(Math.trunc(mask)) & (1n << BigInt(tileIdx))) !== 0n
}

export function JanriTile({ bp }: { bp: Breakpoint }) {
  const { t } = useTranslation()
  const responses = useNotifyStore((s) => s.responses)
  const [auxTab, setAuxTab] = useState<AuxTab>('danger')

  const hud = useMemo(() => {
    for (let i = responses.length - 1; i >= 0; i--) {
      const m = pickJanriMeta(responses[i].meta)
      if (m) return m
    }
    return null
  }, [responses])

  const auxMatrix = useMemo(() => {
    if (!hud) return null
    if (auxTab === 'danger') return hud.opp_danger_probs
    if (auxTab === 'waits') return hud.opp_wait_probs
    return hud.opp_owns_probs
  }, [hud, auxTab])

  const isV2 = hud?.generation === 'v2'
  const numPlayers = hud?.num_players === 3 ? 3 : 4
  const activeRankProbs = hud ? hud.rank_probs.slice(0, numPlayers) : []
  const oppIndices = numPlayers === 3 ? ([0, 1] as const) : ([0, 1, 2] as const)
  const oppLabelKeys =
    numPlayers === 3
      ? (['janri.opp.shimocha', 'janri.opp.kamicha'] as const)
      : OPP_KEYS
  const endingProbs =
    hud?.ending_probs && hud.ending_probs.length === 8 ? hud.ending_probs : null

  return (
    <TileFrame
      id="janri"
      title={t('tile.janri')}
      bp={bp}
      contentClassName="p-2.5 overflow-y-auto"
    >
      {!hud ? (
        <div className="flex h-full items-center justify-center text-center text-xs text-muted-foreground px-2">
          {t('janri.hud_empty')}
        </div>
      ) : (
        <div className="flex flex-col gap-2.5 text-xs">
          {/* Header badges */}
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge
              variant="secondary"
              className={
                isV2
                  ? 'bg-violet-500/20 text-violet-300 border-violet-500/40'
                  : 'bg-sky-500/20 text-sky-300 border-sky-500/40'
              }
            >
              {isV2 ? 'Janri v2 FTT' : 'Janri v1'}
            </Badge>
            <Badge variant="outline" className="font-mono text-[10px]">
              {hud.ruleset}
            </Badge>
            <Badge variant="outline" className="font-mono text-[10px]">
              {hud.shanten < 0
                ? t('janri.agari')
                : hud.shanten === 0
                  ? t('janri.tenpai')
                  : t('janri.shanten_n', { n: hud.shanten })}
            </Badge>
            <Badge variant="outline" className="font-mono text-[10px]">
              {hud.backend}
            </Badge>
            {hud.search?.triggered && (
              <Badge
                variant="outline"
                className={
                  hud.search.overrode_greedy
                    ? 'border-amber-500/60 text-amber-400 font-mono text-[10px]'
                    : 'border-emerald-500/60 text-emerald-400 font-mono text-[10px]'
                }
              >
                {t('janri.search_pill', {
                  worlds: hud.search.worlds,
                  ms: hud.search.elapsed_ms,
                })}
              </Badge>
            )}
            <span className="ml-auto font-mono text-[10px] text-muted-foreground">
              {hud.kyoku_label} · T{hud.turn}
            </span>
          </div>

          {/* Rank probabilities + E[U] + H */}
          <div className="rounded-md border border-border/70 bg-muted/20 p-2 space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-medium text-foreground/90">
                {t('janri.rank_probs_title')}
              </span>
              <span className="font-mono text-muted-foreground">
                E[U] {hud.expected_utility >= 0 ? '+' : ''}
                {hud.expected_utility.toFixed(3)} · H {hud.policy_entropy.toFixed(2)}
              </span>
            </div>
            <div className={`grid ${numPlayers === 3 ? 'grid-cols-3' : 'grid-cols-4'} gap-1.5`}>
              {activeRankProbs.map((p, idx) => {
                const pct = Math.max(0, Math.min(100, p * 100))
                return (
                  <div key={idx} className="space-y-0.5">
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-muted-foreground">
                        {t(`history.stat.rank${idx + 1}`)}
                      </span>
                      <span className="font-mono tabular-nums">
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                      <div
                        className={`h-full rounded-full ${RANK_COLORS[idx]}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          </div>

          {/* v2 8-class Kyoku Ending Distribution */}
          {endingProbs && (
            <div className="rounded-md border border-border/70 bg-muted/20 p-2 space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-medium text-foreground/90">
                  {t('janri.ending_title')}
                </span>
                <span className="text-[10px] text-muted-foreground">
                  v2 FTT
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                {endingProbs.map((p, idx) => {
                  const pct = Math.max(0, Math.min(100, p * 100))
                  return (
                    <div key={idx} className="space-y-0.5">
                      <div className="flex items-center justify-between text-[10px]">
                        <span className="truncate text-muted-foreground">
                          {t(ENDING_KEYS[idx])}
                        </span>
                        <span className="font-mono tabular-nums">
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1 w-full overflow-hidden rounded-full bg-muted">
                        <div
                          className={`h-full rounded-full ${ENDING_COLORS[idx]}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* AuxHidden 3-opponent neural reads */}
          {auxMatrix && (
            <div className="rounded-md border border-border/70 bg-muted/20 p-2 space-y-2">
              <div className="flex items-center justify-between gap-2 flex-wrap">
                <span className="font-medium text-[11px] text-foreground/90">
                  {t('janri.aux_title')}
                </span>
                <div className="inline-flex rounded-md border border-border bg-background/60 p-0.5 text-[10px]">
                  {(['danger', 'waits', 'owns'] as const).map((tab) => (
                    <button
                      key={tab}
                      type="button"
                      onClick={() => setAuxTab(tab)}
                      className={
                        'px-2 py-0.5 rounded transition-colors ' +
                        (auxTab === tab
                          ? 'bg-primary text-primary-foreground font-medium'
                          : 'text-muted-foreground hover:text-foreground')
                      }
                    >
                      {t(`janri.aux.${tab}`)}
                    </button>
                  ))}
                </div>
              </div>

              {auxTab === 'danger' && (
                <div className="text-[10px] text-muted-foreground">
                  {hud.danger_is_direct
                    ? t('janri.danger_mode_direct')
                    : t('janri.danger_mode_masked')}
                </div>
              )}

              <div className="space-y-1.5">
                {oppIndices.map((oppIdx) => {
                  const row = auxMatrix[oppIdx] ?? []
                  const ranked = row
                    .map((prob, tile) => ({ tile, prob }))
                    .filter((x) => x.prob >= 0.015)
                    .sort((a, b) => b.prob - a.prob)
                    .slice(0, 6)
                  const peak = ranked[0]?.prob ?? 0
                  return (
                    <div
                      key={oppIdx}
                      className="rounded border border-border/50 bg-background/40 px-2 py-1.5 space-y-1"
                    >
                      <div className="flex items-center justify-between text-[10px]">
                        <span className="font-medium">
                          {t(oppLabelKeys[oppIdx] ?? OPP_KEYS[oppIdx])} (P{hud.opp_seats[oppIdx] ?? oppIdx})
                        </span>
                        <span className="font-mono text-muted-foreground">
                          max {(peak * 100).toFixed(1)}%
                        </span>
                      </div>
                      {ranked.length === 0 ? (
                        <div className="text-[10px] text-muted-foreground">
                          {t('janri.aux_none')}
                        </div>
                      ) : (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {ranked.map(({ tile, prob }) => {
                            const label = TILE_LABELS_34[tile] ?? ''
                            const inHand = isInHand(hud.hand_tile34_mask, tile)
                            const pct = prob * 100
                            return (
                              <div
                                key={tile}
                                title={
                                  inHand
                                    ? t('janri.tile_in_hand_hint', {
                                        tile: label,
                                        pct: pct.toFixed(1),
                                      })
                                    : `${label} ${pct.toFixed(1)}%`
                                }
                                className={
                                  'flex flex-col items-center rounded px-1 py-0.5 border ' +
                                  (inHand
                                    ? 'border-amber-500/80 bg-amber-500/15'
                                    : 'border-border/50 bg-muted/20')
                                }
                              >
                                <Mahgen
                                  seq={mjaiToMahgen([label])}
                                  kind="dora"
                                />
                                <span
                                  className={
                                    'font-mono text-[9px] tabular-nums ' +
                                    (auxTab === 'danger' && pct >= 10
                                      ? 'text-rose-400 font-semibold'
                                      : 'text-muted-foreground')
                                  }
                                >
                                  {pct.toFixed(0)}%
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </TileFrame>
  )
}
