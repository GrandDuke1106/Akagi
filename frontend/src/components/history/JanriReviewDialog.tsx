import { Fragment, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Loader2,
  Play,
  Sparkles,
} from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { toast } from '@/components/ui/sonner'
import { Mahgen } from '@/components/Mahgen'
import { invoke } from '@/lib/tauri'
import { mjaiToMahgen } from '@/lib/tileIdx'
import type {
  GameRecord,
  JanriBlunderSeverity,
  JanriReviewReport,
} from '@/types'

type SeverityFilter = 'all' | 'non_optimal' | JanriBlunderSeverity

const SEVERITY_BADGE: Record<JanriBlunderSeverity, string> = {
  optimal: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
  inaccuracy: 'bg-sky-500/15 text-sky-400 border-sky-500/30',
  mistake: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
  blunder: 'bg-rose-500/15 text-rose-400 border-rose-500/30',
}

export function JanriReviewDialog({
  record,
  onOpenChange,
}: {
  record: GameRecord | null
  onOpenChange: (open: boolean) => void
}) {
  const { t } = useTranslation()
  const open = record !== null

  const [prevRecordId, setPrevRecordId] = useState<string | null>(null)
  const [seatStr, setSeatStr] = useState<string>('0')
  const [worldsStr, setWorldsStr] = useState<string>('0')
  const [loading, setLoading] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [report, setReport] = useState<JanriReviewReport | null>(null)
  const [severityFilter, setSeverityFilter] = useState<SeverityFilter>('all')
  const [kyokuFilter, setKyokuFilter] = useState<string>('all')
  const [expanded, setExpanded] = useState<number | null>(null)

  if (record && record.id !== prevRecordId) {
    setPrevRecordId(record.id)
    setSeatStr(record.our_seat != null ? String(record.our_seat) : 'all')
    setReport(null)
    setError(null)
    setSeverityFilter('all')
    setKyokuFilter('all')
    setExpanded(null)
  }

  const parsedSeat = seatStr === 'all' ? null : Number.parseInt(seatStr, 10)
  const parsedWorlds = Number.parseInt(worldsStr, 10) || 0

  const runAnalysis = async () => {
    if (!record) return
    setLoading(true)
    setError(null)
    setExpanded(null)
    try {
      const res = await invoke<JanriReviewReport>('janri_review_history_game', {
        historyId: record.id,
        seat: parsedSeat,
        searchWorlds: parsedWorlds,
      })
      setReport(res)
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  const exportHtml = async () => {
    if (!record) return
    setExporting(true)
    try {
      const path = await invoke<string>('janri_export_review_html', {
        historyId: record.id,
        seat: parsedSeat,
        searchWorlds: parsedWorlds,
        openInBrowser: true,
      })
      toast.success(t('janri.review.exported'), { description: path })
    } catch (e) {
      toast.error(t('janri.review.export_failed'), { description: String(e) })
    } finally {
      setExporting(false)
    }
  }

  const filteredDecisions = useMemo(() => {
    if (!report) return []
    return report.decisions.filter((d) => {
      if (severityFilter === 'non_optimal' && d.severity === 'optimal') return false
      if (
        severityFilter !== 'all' &&
        severityFilter !== 'non_optimal' &&
        d.severity !== severityFilter
      ) {
        return false
      }
      if (kyokuFilter !== 'all' && String(d.kyoku_index) !== kyokuFilter) {
        return false
      }
      return true
    })
  }, [report, severityFilter, kyokuFilter])

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-5xl max-h-[88vh] flex flex-col">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-violet-400" />
            {t('janri.review.dialog_title')}
          </DialogTitle>
          {record && (
            <DialogDescription className="text-xs font-mono">
              {new Date(record.started_at).toLocaleString()} · {t(`platform.${record.platform}`)} · {record.id}
            </DialogDescription>
          )}
        </DialogHeader>

        {record && (
          <div className="flex flex-col gap-4 min-h-0 flex-1 overflow-y-auto pr-1">
            {/* Controls bar */}
            <div className="flex flex-wrap items-end gap-3 rounded-lg border border-border bg-muted/20 p-3">
              <div className="grid gap-1">
                <span className="text-xs text-muted-foreground">
                  {t('janri.review.seat_label')}
                </span>
                <Select value={seatStr} onValueChange={setSeatStr}>
                  <SelectTrigger className="w-44">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {Array.from(
                      { length: record.num_players === 3 ? 3 : 4 },
                      (_, s) => s,
                    ).map((s) => (
                      <SelectItem key={s} value={String(s)}>
                        P{s} · {record.names[s] || t('history.detail.seat_fallback', { seat: s })}
                        {record.our_seat === s ? ` ${t('history.detail.you_marker')}` : ''}
                      </SelectItem>
                    ))}
                    <SelectItem value="all">{t('janri.review.all_seats')}</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="grid gap-1">
                <span className="text-xs text-muted-foreground">
                  {t('janri.review.search_worlds')}
                </span>
                <Select value={worldsStr} onValueChange={setWorldsStr}>
                  <SelectTrigger className="w-36">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="0">{t('janri.review.worlds_greedy')}</SelectItem>
                    <SelectItem value="8">8 worlds</SelectItem>
                    <SelectItem value="16">16 worlds</SelectItem>
                    <SelectItem value="32">32 worlds</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="flex items-center gap-2 ml-auto">
                <Button
                  onClick={() => void runAnalysis()}
                  disabled={loading || exporting}
                  className="gap-1.5"
                >
                  {loading ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Play className="h-4 w-4" />
                  )}
                  {loading ? t('janri.review.running') : t('janri.review.run_btn')}
                </Button>
                <Button
                  variant="outline"
                  onClick={() => void exportHtml()}
                  disabled={loading || exporting}
                  className="gap-1.5"
                >
                  {exporting ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <ExternalLink className="h-4 w-4" />
                  )}
                  {t('janri.review.export_html')}
                </Button>
              </div>
            </div>

            {error && (
              <div className="rounded-md border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300 break-all">
                {error}
              </div>
            )}

            {report && (
              <>
                {/* Engine metadata */}
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <Badge variant="secondary">
                    Janri {report.generation === 'v2' ? 'v2 FTT' : 'v1'}
                  </Badge>
                  <Badge variant="outline" className="font-mono">
                    {report.weights_name}
                  </Badge>
                  <Badge variant="outline" className="font-mono">
                    {report.backend}
                  </Badge>
                  <Badge variant="outline" className="font-mono">
                    {report.ruleset_name}
                  </Badge>
                </div>

                {/* Summary cards */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <SummaryBox
                    label={t('janri.review.rating')}
                    value={`${report.summary.rating_score.toFixed(1)}`}
                    sub={`${report.summary.total_decisions} ${t('janri.review.decisions')}`}
                  />
                  <SummaryBox
                    label={t('janri.review.match_rate')}
                    value={`${(report.summary.top1_match_rate * 100).toFixed(1)}%`}
                    sub={`Top-2 ${(report.summary.top2_match_rate * 100).toFixed(1)}%`}
                  />
                  <SummaryBox
                    label={t('janri.review.mean_ev_loss')}
                    value={report.summary.mean_ev_loss.toFixed(4)}
                    sub={`${report.total_kyokus} ${t('mahjong.round')}`}
                  />
                  <SummaryBox
                    label={t('janri.review.blunders')}
                    value={`${report.summary.blunder_count}`}
                    sub={`M:${report.summary.mistake_count} · I:${report.summary.inaccuracy_count}`}
                  />
                </div>

                {/* Filters */}
                <div className="flex flex-wrap items-center gap-2">
                  <Select
                    value={severityFilter}
                    onValueChange={(v) => setSeverityFilter(v as SeverityFilter)}
                  >
                    <SelectTrigger className="w-44">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="all">{t('janri.review.filter_all')}</SelectItem>
                      <SelectItem value="non_optimal">
                        {t('janri.review.filter_non_optimal')}
                      </SelectItem>
                      <SelectItem value="blunder">{t('janri.review.sev.blunder')}</SelectItem>
                      <SelectItem value="mistake">{t('janri.review.sev.mistake')}</SelectItem>
                      <SelectItem value="inaccuracy">{t('janri.review.sev.inaccuracy')}</SelectItem>
                      <SelectItem value="optimal">{t('janri.review.sev.optimal')}</SelectItem>
                    </SelectContent>
                  </Select>

                  <Select value={kyokuFilter} onValueChange={setKyokuFilter}>
                    <SelectTrigger className="w-40">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="all">{t('janri.review.all_kyokus')}</SelectItem>
                      {report.kyokus.map((k) => (
                        <SelectItem key={k.kyoku_index} value={String(k.kyoku_index)}>
                          {k.kyoku_label} ({k.decisions})
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>

                  <span className="ml-auto text-xs text-muted-foreground font-mono">
                    {filteredDecisions.length} / {report.decisions.length}
                  </span>
                </div>

                {/* Decisions table */}
                <div className="rounded-md border border-border overflow-hidden">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead className="w-8" />
                        <TableHead>{t('janri.review.col_kyoku')}</TableHead>
                        <TableHead>{t('janri.review.col_player')}</TableHead>
                        <TableHead>{t('janri.review.col_ai')}</TableHead>
                        <TableHead className="text-right">
                          {t('janri.review.col_ev_loss')}
                        </TableHead>
                        <TableHead>{t('janri.review.col_severity')}</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {filteredDecisions.length === 0 ? (
                        <TableRow>
                          <TableCell
                            colSpan={6}
                            className="text-center text-xs text-muted-foreground py-6"
                          >
                            {t('janri.review.no_matching_decisions')}
                          </TableCell>
                        </TableRow>
                      ) : (
                        filteredDecisions.map((d) => {
                          const isOpen = expanded === d.decision_index
                          return (
                            <Fragment key={d.decision_index}>
                              <TableRow
                                className="cursor-pointer"
                                onClick={() =>
                                  setExpanded(isOpen ? null : d.decision_index)
                                }
                              >
                                <TableCell>
                                  {isOpen ? (
                                    <ChevronDown className="h-3.5 w-3.5" />
                                  ) : (
                                    <ChevronRight className="h-3.5 w-3.5" />
                                  )}
                                </TableCell>
                                <TableCell className="font-mono text-xs whitespace-nowrap">
                                  {d.kyoku_label} · T{d.turn}
                                  {report.reviewed_seat == null && (
                                    <span className="ml-1 text-muted-foreground">
                                      P{d.seat}
                                    </span>
                                  )}
                                </TableCell>
                                <TableCell>
                                  <div className="flex items-center gap-1.5">
                                    {d.player_action_pais.length > 0 && (
                                      <Mahgen
                                        seq={mjaiToMahgen(d.player_action_pais)}
                                        kind="dora"
                                      />
                                    )}
                                    <span className="text-xs">{d.player_action_label}</span>
                                    <span className="font-mono text-[11px] text-muted-foreground">
                                      {(d.player_prob * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                </TableCell>
                                <TableCell>
                                  <div className="flex items-center gap-1.5">
                                    {d.top_ai_action_pais.length > 0 && (
                                      <Mahgen
                                        seq={mjaiToMahgen(d.top_ai_action_pais)}
                                        kind="dora"
                                      />
                                    )}
                                    <span className="text-xs">{d.top_ai_action_label}</span>
                                    <span className="font-mono text-[11px] text-muted-foreground">
                                      {(d.top_ai_prob * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                </TableCell>
                                <TableCell className="text-right font-mono text-xs">
                                  {d.ev_loss > 0.0005 ? `-${d.ev_loss.toFixed(3)}` : '0.000'}
                                </TableCell>
                                <TableCell>
                                  <Badge
                                    variant="outline"
                                    className={`text-[10px] ${SEVERITY_BADGE[d.severity]}`}
                                  >
                                    {t(`janri.review.sev.${d.severity}`)}
                                  </Badge>
                                </TableCell>
                              </TableRow>
                              {isOpen && (
                                <TableRow className="bg-muted/20 hover:bg-muted/20">
                                  <TableCell colSpan={6} className="p-3 space-y-2">
                                    <div className="flex flex-wrap items-center gap-2">
                                      <span className="text-xs text-muted-foreground">
                                        {t('janri.review.hand')}:
                                      </span>
                                      <Mahgen
                                        seq={mjaiToMahgen(d.hand_tiles)}
                                        kind="dora"
                                      />
                                      {d.melds_str && (
                                        <span className="font-mono text-xs text-muted-foreground">
                                          [{d.melds_str}]
                                        </span>
                                      )}
                                      {d.dora_indicators.length > 0 && (
                                        <span className="ml-auto inline-flex items-center gap-1 text-xs text-muted-foreground">
                                          Dora:
                                          <Mahgen
                                            seq={mjaiToMahgen(d.dora_indicators)}
                                            kind="dora"
                                          />
                                        </span>
                                      )}
                                    </div>
                                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                                      {d.candidates.map((c, idx) => (
                                        <div
                                          key={c.action_id}
                                          className="flex items-center gap-2 rounded border border-border/70 bg-background/60 px-2 py-1.5 text-xs"
                                        >
                                          <span className="font-mono text-muted-foreground w-4">
                                            #{idx + 1}
                                          </span>
                                          {c.pais.length > 0 && (
                                            <Mahgen
                                              seq={mjaiToMahgen(c.pais)}
                                              kind="dora"
                                            />
                                          )}
                                          <div className="flex flex-col min-w-0">
                                            <span className="font-medium truncate">
                                              {c.label}
                                            </span>
                                            <span className="font-mono text-[10px] text-muted-foreground">
                                              P {(c.prob * 100).toFixed(1)}% · Δ{' '}
                                              {c.advantage >= 0 ? '+' : ''}
                                              {c.advantage.toFixed(3)}
                                              {c.deal_in_risk >= 0.005
                                                ? ` · R ${(c.deal_in_risk * 100).toFixed(1)}%`
                                                : ''}
                                            </span>
                                          </div>
                                        </div>
                                      ))}
                                    </div>
                                  </TableCell>
                                </TableRow>
                              )}
                            </Fragment>
                          )
                        })
                      )}
                    </TableBody>
                  </Table>
                </div>
              </>
            )}
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}

function SummaryBox({
  label,
  value,
  sub,
}: {
  label: string
  value: string
  sub: string
}) {
  return (
    <div className="rounded-lg border border-border bg-muted/20 p-3">
      <div className="text-[11px] text-muted-foreground">{label}</div>
      <div className="text-xl font-semibold font-mono tabular-nums mt-0.5">{value}</div>
      <div className="text-[11px] text-muted-foreground font-mono">{sub}</div>
    </div>
  )
}
