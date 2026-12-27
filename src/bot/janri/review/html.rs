//! Self-contained dark-theme HTML report exporter for [`super::JanriReviewReport`].

use super::{JanriBlunderSeverity, JanriReviewReport};
use std::fmt::Write as _;

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Render a self-contained dark-theme HTML report from [`JanriReviewReport`].
pub fn render_janri_review_html(report: &JanriReviewReport) -> String {
    let mut html = String::with_capacity(16 * 1024);
    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Janri Review — {gen} ({ruleset})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#0b0f17; color:#e5e7eb; margin:0; padding:24px; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  .sub {{ color:#9ca3af; font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:24px; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:14px; }}
  .card .k {{ color:#9ca3af; font-size:11px; text-transform:uppercase; letter-spacing:.06em; }}
  .card .v {{ font-size:22px; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  table {{ width:100%; border-collapse:collapse; background:#111827; border:1px solid #1f2937; border-radius:10px; overflow:hidden; margin-bottom:24px; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1f2937; text-align:left; vertical-align:top; }}
  th {{ background:#161e2e; color:#9ca3af; font-size:11px; text-transform:uppercase; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .optimal {{ background:#064e3b; color:#6ee7b7; }}
  .inaccuracy {{ background:#78350f; color:#fcd34d; }}
  .mistake {{ background:#7c2d12; color:#fdba74; }}
  .blunder {{ background:#7f1d1d; color:#fca5a5; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Janri Local Review Report</h1>
  <div class="sub">Model: <span class="mono">Janri {gen}</span> ({weights}) · Backend: <span class="mono">{backend}</span> · Ruleset: <span class="mono">{ruleset}</span></div>
  <div class="grid">
    <div class="card"><div class="k">Rating</div><div class="v">{rating:.1}</div></div>
    <div class="card"><div class="k">Top-1 Match</div><div class="v">{top1:.1}%</div></div>
    <div class="card"><div class="k">Top-2 Match</div><div class="v">{top2:.1}%</div></div>
    <div class="card"><div class="k">Mean EV Loss</div><div class="v">{ev:.4}</div></div>
    <div class="card"><div class="k">Decisions</div><div class="v">{n}</div></div>
    <div class="card"><div class="k">Mistakes / Blunders</div><div class="v">{m} / {b}</div></div>
  </div>
  <h2>Decisions</h2>
  <table>
    <thead>
      <tr>
        <th>Kyoku</th>
        <th>Turn</th>
        <th>Hand</th>
        <th>Your Move</th>
        <th>Janri Top-1</th>
        <th>-ΔEV</th>
        <th>Severity</th>
      </tr>
    </thead>
    <tbody>
"#,
        gen = escape_html(&report.generation),
        weights = escape_html(&report.weights_name),
        backend = escape_html(&report.backend),
        ruleset = escape_html(&report.ruleset_name),
        rating = report.summary.rating_score,
        top1 = report.summary.top1_match_rate * 100.0,
        top2 = report.summary.top2_match_rate * 100.0,
        ev = report.summary.mean_ev_loss,
        n = report.summary.total_decisions,
        m = report.summary.mistake_count,
        b = report.summary.blunder_count,
    );

    for d in &report.decisions {
        let sev_cls = match d.severity {
            JanriBlunderSeverity::Optimal => "optimal",
            JanriBlunderSeverity::Inaccuracy => "inaccuracy",
            JanriBlunderSeverity::Mistake => "mistake",
            JanriBlunderSeverity::Blunder => "blunder",
        };
        let hand_joined = d.hand_tiles.join("");
        let _ = writeln!(
            html,
            r#"      <tr>
        <td class="mono">{kyoku}</td>
        <td class="mono">{turn}</td>
        <td class="mono">{hand} {melds}</td>
        <td>{player} <span class="mono">({pp:.1}%)</span></td>
        <td>{ai} <span class="mono">({ap:.1}%)</span></td>
        <td class="mono">-{ev:.3}</td>
        <td><span class="badge {cls}">{sev}</span></td>
      </tr>"#,
            kyoku = escape_html(&d.kyoku_label),
            turn = d.turn,
            hand = escape_html(&hand_joined),
            melds = escape_html(&d.melds_str),
            player = escape_html(&d.player_action_label),
            pp = d.player_prob * 100.0,
            ai = escape_html(&d.top_ai_action_label),
            ap = d.top_ai_prob * 100.0,
            ev = d.ev_loss,
            cls = sev_cls,
            sev = d.severity.as_label(),
        );
    }

    html.push_str("    </tbody>\n  </table>\n</div>\n</body>\n</html>\n");
    html
}
