import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

import {
  JANRI_4P,
  NATIVE_3P,
  NATIVE_4P,
  isBuiltinBot,
  isJanriBot,
  isNativeBot,
} from '@/lib/nativeBots'
import { useNotifyStore } from '@/stores/notifyStore'
import type { JanriHudMeta } from '@/types'
import { JanriTile } from './JanriTile'

vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, params?: Record<string, unknown>) =>
      params ? `${key}:${JSON.stringify(params)}` : key,
  }),
}))

vi.mock('@/components/Mahgen', () => ({
  Mahgen: ({ seq }: { seq: string }) => <span data-testid="mahgen">{seq}</span>,
}))

function zeros34(): number[] {
  return Array.from({ length: 34 }, () => 0)
}

function makeHud(overrides?: Partial<JanriHudMeta>): JanriHudMeta {
  const danger0 = zeros34()
  danger0[0] = 0.24 // 1m
  danger0[27] = 0.08 // E
  return {
    generation: 'v1',
    weights_name: 'janri_v1_ppo.safetensors',
    backend: 'pure-cpu',
    ruleset: 'mahjong-soul',
    rank_weights: [90, 45, 0, -135],
    hero_seat: 0,
    kyoku_label: 'E1',
    turn: 5,
    shanten: 1,
    expected_utility: 0.125,
    rank_probs: [0.35, 0.28, 0.22, 0.15],
    v_dp: [0.1, 0.03, -0.03, -0.1],
    policy_entropy: 0.74,
    search: null,
    opp_seats: [1, 2, 3],
    opp_wait_probs: [danger0, zeros34(), zeros34()],
    opp_owns_probs: [zeros34(), zeros34(), zeros34()],
    opp_danger_probs: [danger0, zeros34(), zeros34()],
    danger_is_direct: false,
    ending_probs: null,
    hand_tile34_mask: 1, // holds 1m (bit 0)
    ...overrides,
  }
}

describe('nativeBots helpers', () => {
  it('keeps isNativeBot strictly for akagi-native bots and separates Janri', () => {
    expect(isNativeBot(NATIVE_4P)).toBe(true)
    expect(isNativeBot(NATIVE_3P)).toBe(true)
    expect(isNativeBot(JANRI_4P)).toBe(false)
    expect(isJanriBot(JANRI_4P)).toBe(true)
    expect(isJanriBot(NATIVE_4P)).toBe(false)
    expect(isBuiltinBot(NATIVE_4P)).toBe(true)
    expect(isBuiltinBot(NATIVE_3P)).toBe(true)
    expect(isBuiltinBot(JANRI_4P)).toBe(true)
    expect(isBuiltinBot('mortal')).toBe(false)
  })
})

describe('JanriTile', () => {
  beforeEach(() => {
    useNotifyStore.setState({ events: [], responses: [], notifications: [] })
  })

  afterEach(() => {
    cleanup()
  })

  it('renders empty hint when no Janri response telemetry is present', () => {
    render(<JanriTile bp="lg" />)
    expect(screen.getByText('janri.hud_empty')).toBeTruthy()
  })

  it('renders v1 telemetry without the v2 8-class ending section', () => {
    useNotifyStore.getState().pushResponse({
      type: 'dahai',
      actor: 0,
      pai: '1m',
      tsumogiri: false,
      meta: { janri: makeHud({ generation: 'v1', ending_probs: null }) },
    })

    render(<JanriTile bp="lg" />)
    expect(screen.getByText('Janri v1')).toBeTruthy()
    expect(screen.getByText('mahjong-soul')).toBeTruthy()
    expect(screen.getByText('35.0%')).toBeTruthy()
    expect(screen.getByText('janri.danger_mode_masked')).toBeTruthy()
    expect(screen.queryByText('janri.ending_title')).toBeNull()
    expect(screen.getAllByTestId('mahgen').length).toBeGreaterThan(0)
  })

  it('renders v2 FTT telemetry, 8-class ending distribution and search badge', () => {
    useNotifyStore.getState().pushResponse({
      type: 'dahai',
      actor: 0,
      pai: '4m',
      tsumogiri: false,
      meta: {
        janri: makeHud({
          generation: 'v2',
          backend: 'cuda:0 (bf16)',
          danger_is_direct: true,
          ending_probs: [0.18, 0.14, 0.11, 0.12, 0.15, 0.13, 0.14, 0.03],
          search: {
            triggered: true,
            reason: 'HighPolicyEntropy',
            worlds: 16,
            elapsed_ms: 42,
            overrode_greedy: true,
          },
        }),
      },
    })

    render(<JanriTile bp="lg" />)
    expect(screen.getByText('Janri v2 FTT')).toBeTruthy()
    expect(screen.getByText('cuda:0 (bf16)')).toBeTruthy()
    expect(screen.getByText('janri.ending_title')).toBeTruthy()
    expect(screen.getByText('janri.ending.self_tsumo')).toBeTruthy()
    expect(screen.getByText('janri.ending.abortive')).toBeTruthy()
    expect(screen.getByText('janri.danger_mode_direct')).toBeTruthy()
    expect(
      screen.getByText('janri.search_pill:{"worlds":16,"ms":42}'),
    ).toBeTruthy()
  })

  it('renders 3 placement bars and 2 opponents (Shimocha & Kamicha) in 3-player Sanma mode', () => {
    useNotifyStore.getState().pushResponse({
      type: 'kita',
      actor: 0,
      pai: 'N',
      meta: {
        janri: makeHud({
          generation: 'v2',
          num_players: 3,
          ruleset: 'mahjong-soul-sanma',
          rank_probs: [0.42, 0.33, 0.25, 0.0],
          opp_seats: [1, 2, 3],
          danger_is_direct: true,
        }),
      },
    })

    render(<JanriTile bp="lg" />)
    expect(screen.getByText('mahjong-soul-sanma')).toBeTruthy()
    expect(screen.getByText('history.stat.rank1')).toBeTruthy()
    expect(screen.getByText('history.stat.rank3')).toBeTruthy()
    expect(screen.queryByText('history.stat.rank4')).toBeNull()
    expect(screen.getByText('janri.opp.shimocha (P1)')).toBeTruthy()
    expect(screen.getByText('janri.opp.kamicha (P2)')).toBeTruthy()
    expect(screen.queryByText(/janri\.opp\.toimen/)).toBeNull()
  })
})
