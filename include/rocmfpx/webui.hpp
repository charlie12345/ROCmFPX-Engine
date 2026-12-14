#pragma once

namespace rocmfpx {

// Embedded zero-dependency ROCmFPX Studio v2 Web Console (MIT):
// - Live AMD GPU Telemetry + Continuous-Batching & Paged KV Analytics + Dual-Series Throughput Sparklines
// - One-Click Model Hot-Swap Modal (GPU selection, --ctx, --parallel, KV type, Spec mode)
// - Multi-Chat Streaming Playground with Reasoning Timer, Syntax Highlighting, Tool-Call Viewer & Concurrency Burst Test
// - Local Model Vault with ACTIVE badge, Smart VRAM-Fit badges & In-Process / Subprocess Quick Bench
// - Hugging Face Hub Downloader with VRAM-Fit Estimator + Drag-and-Drop ROCmFPX Quantizer Studio (--lm-head-q4)
// - Persistent Background Jobs Drawer (auto-reattach SSE across reloads), Connect Client Modal, Light/Dark Theme & Mobile Drawer
static constexpr const char * ROCMFPX_WEBUI_HTML = R"ROCMFPX_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ROCmFPX Studio v2 — AMD GPU Inference &amp; Quantizer</title>
<style>
:root {
  --bg: #07090e;
  --bg-elev: #0c1018;
  --sidebar-bg: rgba(10, 14, 22, 0.94);
  --topbar-bg: rgba(9, 12, 19, 0.78);
  --surface: #111622;
  --surface-2: #161d2c;
  --surface-hover: #1b2436;
  --card-bg: linear-gradient(180deg, rgba(19, 25, 39, 0.92) 0%, rgba(14, 19, 30, 0.94) 100%);
  --kpi-bg: linear-gradient(180deg, rgba(20, 27, 42, 0.9) 0%, rgba(13, 18, 28, 0.95) 100%);
  --inset-bg: rgba(7, 10, 16, 0.62);
  --code-bg: #080b12;
  --console-bg: #05070c;
  --modal-bg: #0e131f;
  --border: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.15);
  --text: #f1f5f9;
  --text-2: #cbd5e1;
  --muted: #8494ab;
  --muted-2: #5d6c82;
  --crimson: #ef4444;
  --ember: #f97316;
  --amber: #f59e0b;
  --emerald: #10b981;
  --cyan: #38bdf8;
  --violet: #a78bfa;
  --radius-sm: 8px;
  --radius: 12px;
  --radius-lg: 16px;
  --shadow: 0 12px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, sans-serif;
  --font-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

[data-theme="light"] {
  --bg: #f1f5f9;
  --bg-elev: #ffffff;
  --sidebar-bg: rgba(255, 255, 255, 0.95);
  --topbar-bg: rgba(255, 255, 255, 0.86);
  --surface: #ffffff;
  --surface-2: #f8fafc;
  --surface-hover: #e2e8f0;
  --card-bg: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  --kpi-bg: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
  --inset-bg: #f1f5f9;
  --code-bg: #0f172a;
  --console-bg: #0f172a;
  --modal-bg: #ffffff;
  --border: rgba(15, 23, 42, 0.1);
  --border-strong: rgba(15, 23, 42, 0.18);
  --text: #0f172a;
  --text-2: #334155;
  --muted: #64748b;
  --muted-2: #94a3b8;
  --shadow: 0 8px 24px rgba(15, 23, 42, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.8);
}

* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  font-family: var(--font-sans);
  background-color: var(--bg);
  background-image:
    radial-gradient(ellipse 75% 45% at 18% -10%, rgba(239, 68, 68, 0.08), transparent 65%),
    radial-gradient(ellipse 60% 45% at 88% 110%, rgba(56, 189, 248, 0.06), transparent 60%);
  background-attachment: fixed;
  color: var(--text);
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}

.tnum { font-variant-numeric: tabular-nums; }
.mono { font-family: var(--font-mono); font-size: 12.5px; }
.muted { color: var(--muted); font-size: 13px; }
.truncate { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.45); }

/* App Shell */
.app-shell {
  display: grid;
  grid-template-columns: 248px 1fr;
  height: 100vh;
  width: 100vw;
}

.drawer-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 14, 0.62);
  backdrop-filter: blur(4px);
  z-index: 55;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.2s ease;
}
.drawer-backdrop.show { opacity: 1; pointer-events: auto; }

/* Sidebar */
.sidebar {
  background: var(--sidebar-bg);
  backdrop-filter: blur(16px);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 18px 14px 14px;
  min-height: 0;
  z-index: 60;
}

.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 4px 8px 16px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 14px;
}
.brand-mark {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
  box-shadow: 0 4px 18px rgba(239, 68, 68, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.3);
  display: grid;
  place-items: center;
  flex-shrink: 0;
}
.brand-title { font-weight: 700; font-size: 15px; letter-spacing: -0.02em; line-height: 1.15; }
.brand-sub { font-size: 11px; color: var(--muted); letter-spacing: 0.02em; margin-top: 2px; }

.nav-section-label {
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted-2);
  padding: 6px 10px 6px;
}

.nav-list { display: flex; flex-direction: column; gap: 3px; }
.nav-btn {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  background: transparent;
  border: 1px solid transparent;
  color: var(--muted);
  padding: 9px 11px;
  border-radius: 9px;
  cursor: pointer;
  font-size: 13.5px;
  font-weight: 500;
  text-align: left;
  transition: all 0.14s ease;
}
.nav-btn svg { width: 17px; height: 17px; opacity: 0.78; flex-shrink: 0; }
.nav-btn:hover { background: rgba(148, 163, 184, 0.1); color: var(--text); }
.nav-btn:hover svg { opacity: 1; }
.nav-btn.active {
  background: linear-gradient(90deg, rgba(239, 68, 68, 0.16), rgba(249, 115, 22, 0.07));
  border-color: rgba(239, 68, 68, 0.32);
  color: var(--text);
  font-weight: 600;
}
.nav-btn.active svg { color: #f97316; opacity: 1; }
.nav-count {
  margin-left: auto;
  font-size: 11px;
  padding: 1px 7px;
  border-radius: 99px;
  background: rgba(148, 163, 184, 0.14);
  color: var(--muted);
}

.sidebar-spacer { flex: 1; }

.sidebar-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.sec-badge {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 11.5px;
  font-weight: 600;
  color: #10b981;
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.28);
  border-radius: 8px;
  padding: 6px 9px;
}
.sec-badge.warn {
  color: #d97706;
  background: rgba(245, 158, 11, 0.12);
  border-color: rgba(245, 158, 11, 0.32);
}
.sec-badge svg { width: 14px; height: 14px; flex-shrink: 0; }

.pool-head { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); }
.pool-val { color: var(--text); font-weight: 600; }

.copy-api-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  width: 100%;
  padding: 7px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text-2);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.14s ease;
}
.copy-api-btn:hover { background: var(--surface-hover); border-color: var(--border-strong); color: var(--text); }
.copy-api-btn svg { width: 13px; height: 13px; }

/* Main Column */
.main-col {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  height: 100vh;
}

/* Top Bar */
.topbar {
  height: 60px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 22px;
  background: var(--topbar-bg);
  backdrop-filter: blur(14px);
  border-bottom: 1px solid var(--border);
}
.topbar-left { display: flex; align-items: center; gap: 11px; min-width: 0; }
.topbar-titles { display: flex; align-items: baseline; gap: 10px; min-width: 0; }
.page-title { font-size: 16px; font-weight: 700; letter-spacing: -0.02em; margin: 0; white-space: nowrap; }
.page-sub { font-size: 12.5px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.topbar-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

.menu-btn {
  display: none;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 8px;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--text);
  cursor: pointer;
  flex-shrink: 0;
}
.icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  height: 32px;
  padding: 0 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-2);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s ease;
}
.icon-btn:hover { background: var(--surface-hover); border-color: var(--border-strong); color: var(--text); }
.icon-btn svg { width: 15px; height: 15px; }
.jobs-pill-cnt {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 18px;
  height: 18px;
  padding: 0 5px;
  border-radius: 99px;
  font-size: 10.5px;
  background: rgba(148, 163, 184, 0.18);
  color: var(--text-2);
}
.jobs-pill-cnt.active { background: var(--ember); color: #fff; }

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 99px;
  font-size: 12px;
  font-weight: 600;
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text-2);
  max-width: 280px;
}
.status-pill.live { border-color: rgba(16, 185, 129, 0.35); color: #10b981; }
.status-pill.reloading { border-color: rgba(245, 158, 11, 0.45); color: #f59e0b; }
.status-pill.offline { border-color: rgba(239, 68, 68, 0.4); color: #ef4444; }
.pulse-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--emerald);
  flex-shrink: 0;
  box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
  animation: pulse 2.2s infinite;
}
.status-pill.reloading .pulse-dot { background: var(--amber); animation: pulse 1.1s infinite; }
.status-pill.offline .pulse-dot { background: var(--crimson); animation: none; }
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
  70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
  100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

/* Workspace Content */
.workspace {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 20px 24px 32px;
}
.workspace.chat-mode {
  overflow: hidden;
  padding: 14px 18px 16px;
}

.tab-view { display: none; max-width: 1400px; margin: 0 auto; }
.tab-view.active { display: block; }
#view-chat.active { display: flex; height: 100%; max-width: 1580px; gap: 12px; }

/* Cards & Grids */
.grid { display: grid; gap: 14px; }
.grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }

.card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 17px 19px;
  box-shadow: var(--shadow);
}
.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 13px;
  flex-wrap: wrap;
}
.card-title {
  margin: 0;
  font-size: 14px;
  font-weight: 650;
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 8px;
}
.card-title svg { width: 16px; height: 16px; color: var(--muted); }

/* KPI Tiles */
.kpi-card {
  background: var(--kpi-bg);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 16px;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
}
.kpi-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--kpi-accent, var(--crimson)), transparent 85%);
  opacity: 0.8;
}
.kpi-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.kpi-value { font-size: 21px; font-weight: 700; letter-spacing: -0.025em; margin-top: 5px; line-height: 1.15; }
.kpi-sub { font-size: 12px; color: var(--muted); margin-top: 5px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

/* Badges & Pills */
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  font-weight: 600;
  padding: 2.5px 8px;
  border-radius: 6px;
  background: rgba(148, 163, 184, 0.12);
  border: 1px solid var(--border);
  color: var(--text-2);
  white-space: nowrap;
}
.badge.amd { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.36); color: #f87171; }
.badge.st  { background: rgba(16, 185, 129, 0.14); border-color: rgba(16, 185, 129, 0.36); color: #10b981; }
.badge.gg  { background: rgba(56, 189, 248, 0.14); border-color: rgba(56, 189, 248, 0.36); color: #0ea5e9; }
.badge.vio { background: rgba(167, 139, 250, 0.14); border-color: rgba(167, 139, 250, 0.36); color: #8b5cf6; }
.badge.amb { background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.36); color: #d97706; }

/* Batch Telemetry Strip */
.batch-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr)) 1.5fr;
  gap: 12px;
  align-items: stretch;
}
.batch-stat {
  background: var(--inset-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 11px 12px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 6px;
}
.batch-stat .k { font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.batch-stat .v { font-size: 17px; font-weight: 700; letter-spacing: -0.02em; }
.batch-stat .sub { font-size: 11.5px; color: var(--muted); }

.dual-spark-wrap {
  background: var(--inset-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 9px 12px 7px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.legend-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
.legend-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }

/* GPU Cards with Rings & Sparklines */
.gpu-card { display: flex; flex-direction: column; gap: 13px; }
.gpu-body { display: grid; grid-template-columns: auto 1fr; gap: 16px; align-items: center; }
.rings-pair { display: flex; gap: 12px; }
.ring-box { display: flex; flex-direction: column; align-items: center; gap: 5px; }
.ring-svg { width: 76px; height: 76px; transform: rotate(-90deg); }
.ring-bg { fill: none; stroke: rgba(148, 163, 184, 0.16); stroke-width: 7; }
.ring-fg { fill: none; stroke-width: 7; stroke-linecap: round; transition: stroke-dashoffset 0.55s cubic-bezier(0.22, 1, 0.36, 1); }
.ring-wrap { position: relative; width: 76px; height: 76px; }
.ring-center {
  position: absolute; inset: 0;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  line-height: 1.1;
}
.ring-num { font-size: 14.5px; font-weight: 700; letter-spacing: -0.02em; }
.ring-unit { font-size: 10px; color: var(--muted); }
.ring-lbl { font-size: 11px; color: var(--muted); font-weight: 500; }

.gpu-stats-col { display: flex; flex-direction: column; gap: 9px; min-width: 0; }
.gpu-metrics-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.mini-stat {
  background: var(--inset-bg);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 7px 10px;
}
.mini-stat .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
.mini-stat .v { font-size: 14px; font-weight: 700; margin-top: 2px; }

.spark-wrap {
  background: var(--inset-bg);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 7px 10px 5px;
}
.spark-head { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); margin-bottom: 3px; }
.spark-svg { width: 100%; height: 36px; display: block; }

/* Progress Bars */
.bar-track {
  width: 100%;
  height: 7px;
  background: rgba(148, 163, 184, 0.16);
  border-radius: 99px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  width: 0%;
  border-radius: 99px;
  background: linear-gradient(90deg, var(--crimson), var(--ember));
  transition: width 0.35s ease;
}
.bar-fill.cyan { background: linear-gradient(90deg, #0284c7, var(--cyan)); }
.bar-fill.emerald { background: linear-gradient(90deg, #059669, var(--emerald)); }
.bar-fill.violet { background: linear-gradient(90deg, #7c3aed, var(--violet)); }

/* Spec Key-Value Table */
.spec-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 14px; }
.spec-item {
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--inset-bg);
  border: 1px solid var(--border);
}
.spec-item.full { grid-column: 1 / -1; }
.spec-item .k { font-size: 11px; color: var(--muted); }
.spec-item .v { font-size: 13px; font-weight: 600; color: var(--text); margin-top: 2px; word-break: break-all; }

/* Buttons & Inputs */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 8px 13px;
  border-radius: 9px;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--text);
  font-family: var(--font-sans);
  font-weight: 600;
  font-size: 12.5px;
  cursor: pointer;
  transition: all 0.14s ease;
  white-space: nowrap;
}
.btn svg { width: 14px; height: 14px; }
.btn:hover:not(:disabled) { background: var(--surface-hover); border-color: var(--border-strong); }
.btn.primary {
  background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
  border-color: transparent;
  color: #fff;
  box-shadow: 0 4px 14px rgba(239, 68, 68, 0.28);
}
.btn.primary:hover:not(:disabled) { filter: brightness(1.08); }
.btn.emerald {
  background: rgba(16, 185, 129, 0.14);
  border-color: rgba(16, 185, 129, 0.42);
  color: #10b981;
}
.btn.emerald:hover:not(:disabled) { background: rgba(16, 185, 129, 0.24); }
.btn.danger { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.42); color: #ef4444; }
.btn.danger:hover:not(:disabled) { background: rgba(239, 68, 68, 0.24); }
.btn.ghost { background: transparent; border-color: var(--border); color: var(--muted); }
.btn.ghost:hover:not(:disabled) { color: var(--text); background: rgba(148, 163, 184, 0.1); }
.btn.sm { padding: 5px 9px; font-size: 11.5px; border-radius: 7px; }
.btn.xs { padding: 3px 7px; font-size: 11px; border-radius: 6px; }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }

input[type=text], input[type=password], input[type=number], select, textarea {
  width: 100%;
  background: var(--inset-bg);
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: 9px;
  padding: 8px 11px;
  font-family: var(--font-sans);
  font-size: 13px;
  outline: none;
  transition: border-color 0.15s, box-shadow 0.15s;
}
input:focus, select:focus, textarea:focus {
  border-color: rgba(249, 115, 22, 0.72);
  box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.13);
}
input[type=range] { width: 100%; accent-color: var(--ember); cursor: pointer; }

/* Tables */
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 9px 11px; border-bottom: 1px solid var(--border); }
th {
  color: var(--muted);
  font-weight: 600;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  background: var(--inset-bg);
}
tbody tr { transition: background 0.12s; }
tbody tr:hover { background: rgba(148, 163, 184, 0.05); }
tbody tr:last-child td { border-bottom: none; }

/* Chat Playground 3-Column */
.chat-sessions {
  width: 218px;
  flex-shrink: 0;
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  box-shadow: var(--shadow);
  min-height: 0;
}
.chat-sessions.collapsed { display: none; }
.chat-sess-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; min-height: 0; }
.sess-item {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 9px;
  border-radius: 8px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-2);
  cursor: pointer;
  font-size: 12.5px;
  text-align: left;
  transition: all 0.13s;
}
.sess-item:hover { background: rgba(148, 163, 184, 0.09); }
.sess-item.active { background: rgba(239, 68, 68, 0.13); border-color: rgba(239, 68, 68, 0.34); color: var(--text); font-weight: 600; }
.sess-meta { font-size: 10.5px; color: var(--muted); }
.sess-del {
  margin-left: auto;
  border: none;
  background: transparent;
  color: var(--muted);
  cursor: pointer;
  padding: 2px 5px;
  border-radius: 4px;
  font-size: 13px;
  line-height: 1;
}
.sess-del:hover { color: #ef4444; background: rgba(239, 68, 68, 0.14); }

.chat-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow);
  overflow: hidden;
}
.chat-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 9px 14px;
  border-bottom: 1px solid var(--border);
  background: var(--inset-bg);
  flex-wrap: wrap;
}
.burst-result {
  padding: 8px 14px;
  border-bottom: 1px solid var(--border);
  background: rgba(16, 185, 129, 0.08);
  font-size: 12px;
  display: none;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.burst-result.show { display: flex; }

.chat-stream {
  flex: 1;
  overflow-y: auto;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  gap: 15px;
}
.chat-empty {
  margin: auto;
  text-align: center;
  max-width: 560px;
  padding: 20px;
}
.chat-empty h2 { margin: 0 0 8px; font-size: 19px; letter-spacing: -0.02em; }
.starter-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-top: 16px;
}
.starter-chip {
  text-align: left;
  padding: 11px 13px;
  border-radius: 11px;
  background: var(--inset-bg);
  border: 1px solid var(--border);
  color: var(--text-2);
  font-size: 12.5px;
  line-height: 1.4;
  cursor: pointer;
  transition: all 0.14s ease;
}
.starter-chip:hover {
  background: rgba(239, 68, 68, 0.09);
  border-color: rgba(239, 68, 68, 0.34);
  transform: translateY(-1px);
}
.starter-chip strong { display: block; font-size: 13px; color: var(--text); margin-bottom: 3px; }

.msg-row { display: flex; flex-direction: column; gap: 4px; max-width: 88%; }
.msg-row.user { align-self: flex-end; align-items: flex-end; }
.msg-row.asst { align-self: flex-start; align-items: flex-start; width: 100%; max-width: 94%; }
.msg-role { font-size: 11px; font-weight: 600; color: var(--muted); padding: 0 4px; display: flex; align-items: center; gap: 8px; }
.msg-bubble {
  padding: 12px 15px;
  border-radius: 13px;
  font-size: 14px;
  line-height: 1.62;
  word-wrap: break-word;
  max-width: 100%;
}
.msg-row.user .msg-bubble {
  background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(249, 115, 22, 0.16));
  border: 1px solid rgba(239, 68, 68, 0.36);
  color: var(--text);
  white-space: pre-wrap;
}
.msg-row.asst .msg-bubble {
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text);
  width: 100%;
}
.msg-meta {
  font-size: 11px;
  color: var(--muted);
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  padding: 2px 4px;
}
.msg-act-btn {
  border: 1px solid var(--border);
  background: transparent;
  color: var(--muted);
  font-size: 10.5px;
  padding: 1px 6px;
  border-radius: 5px;
  cursor: pointer;
}
.msg-act-btn:hover { color: var(--text); background: var(--surface-hover); }

/* Reasoning Accordion */
.think-details {
  margin-bottom: 10px;
  border-radius: 9px;
  background: rgba(139, 92, 246, 0.08);
  border: 1px solid rgba(139, 92, 246, 0.24);
  overflow: hidden;
}
.think-details summary {
  cursor: pointer;
  padding: 7px 11px;
  font-size: 12px;
  font-weight: 600;
  color: #a78bfa;
  user-select: none;
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.think-details summary::-webkit-details-marker { display: none; }
.think-body {
  padding: 8px 12px 10px;
  border-top: 1px solid rgba(139, 92, 246, 0.16);
  font-family: var(--font-mono);
  font-size: 12px;
  color: var(--text-2);
  white-space: pre-wrap;
  max-height: 250px;
  overflow-y: auto;
}

/* Tool-Call Viewer Card */
.tc-wrap { display: flex; flex-direction: column; gap: 8px; margin: 10px 0; }
.tc-card {
  border-radius: 10px;
  border: 1px solid rgba(56, 189, 248, 0.34);
  background: rgba(56, 189, 248, 0.07);
  overflow: hidden;
}
.tc-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 11px;
  border-bottom: 1px solid rgba(56, 189, 248, 0.18);
  font-size: 12px;
  font-weight: 600;
}
.tc-pre {
  margin: 0;
  padding: 10px 12px;
  font-family: var(--font-mono);
  font-size: 12px;
  background: var(--code-bg);
  color: #e2e8f0;
  overflow-x: auto;
  max-height: 220px;
}

/* Markdown & Syntax Highlighting */
.md-body p { margin: 0 0 10px; }
.md-body p:last-child { margin-bottom: 0; }
.md-body ul, .md-body ol { margin: 6px 0 10px 20px; padding: 0; }
.md-body li { margin: 3px 0; }
.md-body h1, .md-body h2, .md-body h3 { margin: 12px 0 6px; font-weight: 700; letter-spacing: -0.015em; }
.md-body h1 { font-size: 17px; }
.md-body h2 { font-size: 15.5px; }
.md-body h3 { font-size: 14px; }
.md-body code {
  font-family: var(--font-mono);
  font-size: 12.5px;
  background: rgba(148, 163, 184, 0.16);
  padding: 1.5px 5px;
  border-radius: 5px;
  color: #f43f5e;
}
.code-block {
  margin: 10px 0;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.18);
  background: var(--code-bg);
}
.code-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  background: rgba(255, 255, 255, 0.05);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  font-family: var(--font-mono);
  font-size: 11px;
  color: #94a3b8;
}
.code-copy {
  background: transparent;
  border: 1px solid rgba(148, 163, 184, 0.25);
  color: #cbd5e1;
  font-size: 11px;
  padding: 2px 8px;
  border-radius: 5px;
  cursor: pointer;
}
.code-copy:hover { background: rgba(255, 255, 255, 0.1); color: #fff; }
.code-block pre {
  margin: 0;
  padding: 12px 14px;
  overflow-x: auto;
  font-family: var(--font-mono);
  font-size: 12.5px;
  line-height: 1.55;
  color: #e2e8f0;
}
.code-block pre code { background: none; padding: 0; color: inherit; }
.hl-cm { color: #64748b; font-style: italic; }
.hl-str { color: #86efac; }
.hl-kw { color: #c084fc; font-weight: 600; }
.hl-ty { color: #38bdf8; }
.hl-num { color: #fb923c; }

/* Composer */
.composer-wrap {
  padding: 11px 15px 13px;
  border-top: 1px solid var(--border);
  background: var(--inset-bg);
}
.composer-box {
  display: flex;
  align-items: flex-end;
  gap: 9px;
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  padding: 8px 10px 8px 13px;
}
.composer-box:focus-within {
  border-color: rgba(249, 115, 22, 0.65);
  box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.12);
}
.composer-box textarea {
  border: none;
  background: transparent;
  padding: 4px 0;
  resize: none;
  max-height: 140px;
  min-height: 24px;
  line-height: 1.45;
  box-shadow: none !important;
}
.composer-hint { font-size: 11px; color: var(--muted-2); margin-top: 5px; display: flex; justify-content: space-between; }

/* Chat Right Parameters Rail */
.chat-rail {
  width: 268px;
  flex-shrink: 0;
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 13px;
  overflow-y: auto;
  box-shadow: var(--shadow);
}
.param-group { display: flex; flex-direction: column; gap: 5px; }
.param-head { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; font-weight: 600; color: var(--text-2); }

/* Toggle Switch */
.switch { position: relative; display: inline-block; width: 38px; height: 21px; flex-shrink: 0; }
.switch input { opacity: 0; width: 0; height: 0; }
.slider {
  position: absolute; cursor: pointer; inset: 0;
  background: rgba(148, 163, 184, 0.28);
  border-radius: 99px;
  transition: 0.18s;
}
.slider::before {
  content: ""; position: absolute; height: 15px; width: 15px; left: 3px; bottom: 3px;
  background: #fff; border-radius: 50%; transition: 0.18s;
}
.switch input:checked + .slider { background: linear-gradient(135deg, var(--crimson), var(--ember)); }
.switch input:checked + .slider::before { transform: translateX(17px); }

/* Quantizer Studio */
.dropzone {
  border: 1.5px dashed rgba(148, 163, 184, 0.36);
  border-radius: var(--radius-lg);
  padding: 28px 20px;
  text-align: center;
  background: radial-gradient(circle at 50% 0%, rgba(249, 115, 22, 0.08), var(--inset-bg) 72%);
  cursor: pointer;
  transition: all 0.18s ease;
}
.dropzone:hover, .dropzone.over {
  border-color: var(--ember);
  background: radial-gradient(circle at 50% 0%, rgba(249, 115, 22, 0.16), var(--surface) 72%);
}
.dropzone-icon {
  width: 44px; height: 44px; margin: 0 auto 8px;
  border-radius: 12px;
  background: rgba(249, 115, 22, 0.12);
  border: 1px solid rgba(249, 115, 22, 0.32);
  color: #f97316;
  display: grid; place-items: center;
}

.fmt-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 10px; margin: 12px 0; }
.fmt-card {
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 12px 13px;
  cursor: pointer;
  background: var(--inset-bg);
  transition: all 0.15s ease;
}
.fmt-card:hover { border-color: var(--border-strong); background: var(--surface-2); }
.fmt-card.selected {
  border-color: rgba(249, 115, 22, 0.78);
  background: linear-gradient(135deg, rgba(239, 68, 68, 0.13), rgba(249, 115, 22, 0.08));
  box-shadow: 0 0 0 1px rgba(249, 115, 22, 0.3);
}
.fmt-card .title { font-weight: 700; font-size: 13px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.fmt-card .desc { font-size: 12px; color: var(--muted); margin-top: 5px; line-height: 1.4; }
.fmt-fit { margin-top: 7px; font-size: 11px; display: flex; align-items: center; justify-content: space-between; gap: 6px; }

.prog-box {
  margin-top: 14px;
  padding: 13px 15px;
  border-radius: 12px;
  background: var(--surface);
  border: 1px solid var(--border-strong);
  display: none;
}
.prog-box.show { display: block; }
.console-out {
  margin-top: 9px;
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--console-bg);
  border: 1px solid rgba(148, 163, 184, 0.14);
  font-family: var(--font-mono);
  font-size: 12px;
  color: #cbd5e1;
  white-space: pre-wrap;
  word-break: break-all;
}

.row { display: flex; gap: 9px; align-items: center; flex-wrap: wrap; }
.preset-chips { display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 12px; }
.chip-btn {
  padding: 4px 10px;
  border-radius: 99px;
  border: 1px solid var(--border);
  background: var(--inset-bg);
  color: var(--muted);
  font-size: 11.5px;
  cursor: pointer;
  transition: all 0.13s;
}
.chip-btn:hover { color: var(--text); border-color: var(--border-strong); background: var(--surface-2); }

/* Modals & Slide-Over Jobs Drawer */
.modal-overlay {
  position: fixed;
  inset: 0;
  background: rgba(2, 6, 14, 0.68);
  backdrop-filter: blur(5px);
  z-index: 80;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 18px;
}
.modal-overlay.show { display: flex; }
.modal-card {
  width: 100%;
  max-width: 660px;
  max-height: 90vh;
  overflow-y: auto;
  background: var(--modal-bg);
  border: 1px solid var(--border-strong);
  border-radius: 16px;
  padding: 20px 22px;
  box-shadow: 0 24px 64px rgba(0, 0, 0, 0.55);
}
.modal-hdr { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 14px; }
.modal-hdr h3 { margin: 0; font-size: 16px; font-weight: 700; }

.code-tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 9px; margin-bottom: 12px; flex-wrap: wrap; }
.code-tab {
  padding: 5px 11px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: transparent;
  color: var(--muted);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.code-tab.active { background: rgba(239, 68, 68, 0.15); border-color: rgba(239, 68, 68, 0.42); color: var(--text); }

.gpu-check-grid { display: flex; flex-direction: column; gap: 7px; margin-top: 6px; }
.gpu-check-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 8px 11px;
  border-radius: 9px;
  background: var(--inset-bg);
  border: 1px solid var(--border);
  cursor: pointer;
  font-size: 12.5px;
}

.jobs-drawer {
  position: fixed;
  top: 0; right: 0; bottom: 0;
  width: 410px;
  max-width: 94vw;
  background: var(--modal-bg);
  border-left: 1px solid var(--border-strong);
  box-shadow: -16px 0 48px rgba(0, 0, 0, 0.48);
  z-index: 85;
  transform: translateX(105%);
  transition: transform 0.22s ease;
  display: flex;
  flex-direction: column;
  padding: 18px;
}
.jobs-drawer.open { transform: translateX(0); }
.jobs-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; margin-top: 12px; }
.job-card {
  background: var(--inset-bg);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 11px 12px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.spinner {
  width: 14px; height: 14px;
  border: 2px solid rgba(255, 255, 255, 0.25);
  border-top-color: #fff;
  border-radius: 50%;
  animation: spin 0.7s linear infinite;
  display: inline-block;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* Toast */
.toast {
  position: fixed;
  bottom: 20px;
  right: 22px;
  padding: 10px 15px;
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.96);
  border: 1px solid rgba(16, 185, 129, 0.5);
  color: #ecfdf5;
  font-size: 13px;
  font-weight: 500;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
  opacity: 0;
  transform: translateY(10px);
  pointer-events: none;
  transition: all 0.2s ease;
  z-index: 120;
}
.toast.show { opacity: 1; transform: translateY(0); }
.toast.err { border-color: rgba(239, 68, 68, 0.6); color: #fee2e2; }

@media (max-width: 1240px) {
  .batch-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .dual-spark-wrap { grid-column: 1 / -1; }
  .chat-sessions { width: 190px; }
}
@media (max-width: 1080px) {
  .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .chat-rail { display: none; }
}
@media (max-width: 960px) {
  .app-shell { grid-template-columns: 1fr; }
  .menu-btn { display: inline-flex; }
  .sidebar {
    position: fixed;
    top: 0; bottom: 0; left: 0;
    width: 262px;
    transform: translateX(-105%);
    transition: transform 0.22s ease;
  }
  .sidebar.open { transform: translateX(0); }
  .page-sub { display: none; }
  .chat-sessions { display: none; }
  .grid-2, .grid-4, .batch-grid { grid-template-columns: 1fr; }
  .gpu-body { grid-template-columns: 1fr; }
  .starter-grid { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div id="drawer-backdrop" class="drawer-backdrop"></div>

<div class="app-shell">
  <!-- LEFT SIDEBAR -->
  <aside id="sidebar" class="sidebar">
    <div class="brand">
      <div class="brand-mark">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="12 2 22 8.5 22 15.5 12 22 2 15.5 2 8.5 12 2"/>
          <line x1="12" y1="22" x2="12" y2="15.5"/>
          <polyline points="22 8.5 12 15.5 2 8.5"/>
        </svg>
      </div>
      <div>
        <div class="brand-title">ROCmFPX Studio <span class="badge amd" style="font-size:9.5px; padding:1px 5px;">v2</span></div>
        <div class="brand-sub">Native AMD HIP Engine</div>
      </div>
    </div>

    <div class="nav-section-label">Console</div>
    <nav class="nav-list">
      <button class="nav-btn active" data-view="overview">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg>
        Overview
      </button>
      <button class="nav-btn" data-view="chat">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        Playground
      </button>
      <button class="nav-btn" data-view="models">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>
        Local Models
        <span id="nav-model-cnt" class="nav-count tnum">—</span>
      </button>
      <button class="nav-btn" data-view="hf">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        Hugging Face Hub
      </button>
      <button class="nav-btn" data-view="quantize">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
        Quantizer Studio
      </button>
    </nav>

    <div class="sidebar-spacer"></div>

    <div class="sidebar-card">
      <div id="sec-badge" class="sec-badge">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>
        <span id="sec-text">LAN &amp; Tailscale Only</span>
      </div>
      <div>
        <div class="pool-head">
          <span>VRAM Pool</span>
          <span id="sb-vram-val" class="pool-val tnum">—</span>
        </div>
        <div class="bar-track" style="margin-top:6px;">
          <div id="sb-vram-bar" class="bar-fill"></div>
        </div>
      </div>
      <button id="btn-sb-connect" class="copy-api-btn">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
        Connect Client / API
      </button>
    </div>
  </aside>

  <!-- MAIN WORKSPACE -->
  <div class="main-col">
    <header class="topbar">
      <div class="topbar-left">
        <button id="btn-menu" class="menu-btn" aria-label="Menu">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
        </button>
        <div class="topbar-titles">
          <h1 id="top-title" class="page-title">System Overview</h1>
          <span id="top-sub" class="page-sub">Real-time AMD Radeon telemetry, paged batching &amp; speculative engine</span>
        </div>
      </div>
      <div class="topbar-right">
        <span id="hdr-live" class="status-pill live"><span class="pulse-dot"></span><span id="hdr-live-text" class="truncate">Connecting...</span></span>
        <button id="btn-jobs-open" class="icon-btn" title="Background Jobs">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4"/></svg>
          <span>Jobs</span>
          <span id="jobs-badge" class="jobs-pill-cnt tnum">0</span>
        </button>
        <button id="btn-connect-open" class="icon-btn" title="Connect OpenWebUI, pi, curl, or Python">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>
          <span>Connect</span>
        </button>
        <button id="btn-theme" class="icon-btn" title="Toggle Dark / Light Theme" aria-label="Toggle Theme">
          <span id="theme-icon">☀</span>
        </button>
        <button id="top-cta" class="btn primary sm">Playground</button>
      </div>
    </header>

    <main id="workspace" class="workspace">
      <!-- VIEW 1: OVERVIEW -->
      <section id="view-overview" class="tab-view active">
        <div class="grid grid-4" style="margin-bottom:14px;">
          <div class="kpi-card" style="--kpi-accent:#ef4444;">
            <div class="kpi-label">Active Model</div>
            <div id="kpi-model" class="kpi-value truncate">—</div>
            <div id="kpi-model-sub" class="kpi-sub">Loading...</div>
          </div>
          <div class="kpi-card" style="--kpi-accent:#a78bfa;">
            <div class="kpi-label">Serving &amp; Speculative</div>
            <div id="kpi-spec" class="kpi-value truncate">—</div>
            <div id="kpi-spec-sub" class="kpi-sub">—</div>
          </div>
          <div class="kpi-card" style="--kpi-accent:#38bdf8;">
            <div class="kpi-label">GPU Memory Pool</div>
            <div id="kpi-vram" class="kpi-value tnum">—</div>
            <div id="kpi-vram-sub" class="kpi-sub tnum">—</div>
          </div>
          <div class="kpi-card" style="--kpi-accent:#10b981;">
            <div class="kpi-label">Throughput</div>
            <div id="kpi-tps" class="kpi-value tnum">Ready</div>
            <div id="kpi-tps-sub" class="kpi-sub">Run a prompt or quick bench</div>
          </div>
        </div>

        <!-- LIVE CONTINUOUS BATCHING & PAGED KV CARD -->
        <div class="card" style="margin-bottom:14px;">
          <div class="card-head">
            <h2 class="card-title">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 3v18h18"/><path d="M18 9l-5 5-4-4-3 3"/></svg>
              Continuous Batching &amp; Paged KV Telemetry
            </h2>
            <div class="row" style="gap:7px;">
              <span id="batch-mode-badge" class="badge vio">Single Stream</span>
              <span id="batch-queue-badge" class="badge">Queued: 0</span>
              <button id="btn-ov-bench" class="btn sm">Quick Bench Active</button>
              <button id="btn-ov-swap" class="btn primary sm">Hot-Swap Model</button>
            </div>
          </div>
          <div class="batch-grid">
            <div class="batch-stat tnum">
              <div class="k">Active Slots</div>
              <div id="bm-slots" class="v">0 / 1</div>
              <div class="bar-track"><div id="bm-slots-bar" class="bar-fill emerald"></div></div>
              <div id="bm-steps" class="sub">0 steps · TTFT —</div>
            </div>
            <div class="batch-stat tnum">
              <div class="k">Paged KV Pool</div>
              <div id="bm-kv" class="v">0 / 0 pages</div>
              <div class="bar-track"><div id="bm-kv-bar" class="bar-fill cyan"></div></div>
              <div id="bm-kv-toks" class="sub">0 / 0 tokens</div>
            </div>
            <div class="batch-stat tnum">
              <div class="k">Lazy Exact-FP32 State</div>
              <div id="bm-lazy" class="v">0.0 MiB</div>
              <div id="bm-lazy-sub" class="sub">0 slots allocated</div>
            </div>
            <div class="batch-stat tnum">
              <div class="k">Solo-Spec Acceptance</div>
              <div id="bm-spec" class="v">—</div>
              <div id="bm-spec-sub" class="sub">0 / 0 drafted tokens</div>
            </div>
            <div class="dual-spark-wrap">
              <div class="legend-row tnum">
                <span><span class="legend-dot" style="background:#10b981;"></span>Agg: <strong id="sp-agg-val">0.0</strong> tok/s</span>
                <span><span class="legend-dot" style="background:#38bdf8;"></span>Stream: <strong id="sp-str-val">0.0</strong> tok/s</span>
                <span id="sp-peak-val" class="muted">Peak 0.0</span>
              </div>
              <div id="dual-spark-box"></div>
            </div>
          </div>
        </div>

        <div id="gpu-cards" class="grid grid-2" style="margin-bottom:14px;"></div>

        <div class="grid grid-2">
          <div class="card">
            <div class="card-head">
              <h2 class="card-title">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>
                Engine Configuration
              </h2>
              <span id="active-fmt" class="badge st">ROCmFPX</span>
            </div>
            <div id="model-specs" class="spec-grid"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <h2 class="card-title">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                Recent Inference Runs
              </h2>
              <span id="runs-count" class="badge tnum">0 runs</span>
            </div>
            <div id="recent-runs-wrap" style="overflow-x:auto;"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: CHAT PLAYGROUND -->
      <section id="view-chat" class="tab-view">
        <!-- Multi-Chat Session Sidebar -->
        <aside id="chat-sessions" class="chat-sessions">
          <div class="row" style="justify-content:space-between;">
            <button id="btn-new-chat" class="btn primary sm" style="flex:1;">+ New Chat</button>
            <button id="btn-export-chat" class="btn ghost sm" title="Export conversation JSON">Export</button>
          </div>
          <div id="chat-sess-list" class="chat-sess-list"></div>
        </aside>

        <div class="chat-main">
          <div class="chat-toolbar">
            <div class="row" style="gap:7px;">
              <button id="btn-toggle-sess" class="btn ghost xs" title="Toggle chat history panel">Chats</button>
              <strong id="chat-sess-title" style="font-size:13px;" class="truncate">New Chat</strong>
            </div>
            <div class="row" style="gap:6px;">
              <span class="muted" style="font-size:11.5px;">Burst Test:</span>
              <select id="burst-c" style="width:auto; padding:3px 7px; font-size:11.5px;">
                <option value="4">C=4</option>
                <option value="16" selected>C=16</option>
                <option value="32">C=32</option>
              </select>
              <select id="burst-tok" style="width:auto; padding:3px 7px; font-size:11.5px;">
                <option value="48">48 tok</option>
                <option value="64" selected>64 tok</option>
                <option value="128">128 tok</option>
              </select>
              <button id="btn-burst-run" class="btn emerald xs">Run Burst</button>
              <button id="btn-burst-stop" class="btn danger xs" style="display:none;">Abort</button>
            </div>
          </div>
          <div id="burst-result" class="burst-result mono tnum">
            <span id="burst-text"></span>
            <button id="btn-burst-close" class="msg-act-btn">Dismiss</button>
          </div>

          <div id="chat-stream" class="chat-stream">
            <div id="chat-empty" class="chat-empty">
              <h2>ROCmFPX Studio v2 Playground</h2>
              <p class="muted">Streaming directly from your local AMD GPU engine over SSE with syntax highlighting, live reasoning timers, tool-call inspection &amp; burst testing.</p>
              <div class="starter-grid">
                <button class="starter-chip" data-prompt="Write a concise, idiomatic Python quicksort function and state its average and worst-case time complexity.">
                  <strong>Python Quicksort</strong>
                  Test coding accuracy &amp; speculative speed
                </button>
                <button class="starter-chip" data-prompt="Write a minimal C++20 single-producer single-consumer lock-free ring buffer using std::atomic.">
                  <strong>C++20 Lock-Free Ring Buffer</strong>
                  Systems programming generation test
                </button>
                <button class="starter-chip" data-prompt="Compare Gated DeltaNet recurrent attention vs FlashAttention-2 in 4 concise bullet points.">
                  <strong>GDN vs FlashAttention-2</strong>
                  Architecture explanation benchmark
                </button>
                <button class="starter-chip" data-prompt="Explain how paged continuous batching and block-diffusion speculative decoding preserve token-for-token exact outputs.">
                  <strong>Bit-Exact Batching &amp; Speculation</strong>
                  Technical prose &amp; math reasoning
                </button>
              </div>
            </div>
          </div>

          <div class="composer-wrap">
            <div class="composer-box">
              <textarea id="chat-input" rows="1" placeholder="Send a message to the loaded ROCmFPX model..."></textarea>
              <button id="chat-stop" class="btn danger sm" style="display:none;">Stop</button>
              <button id="chat-send" class="btn primary sm">Send</button>
            </div>
            <div class="composer-hint">
              <span>Enter to send · Shift+Enter for new line</span>
              <span id="chat-speed-pill" class="mono tnum">Ready</span>
            </div>
          </div>
        </div>

        <aside class="chat-rail">
          <div class="card-head" style="margin-bottom:2px;">
            <span class="card-title" style="font-size:13px;">Generation Controls</span>
            <button id="chat-clear" class="btn ghost sm">Clear</button>
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Thinking Mode</span>
              <label class="switch">
                <input id="p-think" type="checkbox" checked>
                <span class="slider"></span>
              </label>
            </div>
            <div class="muted" style="font-size:11.5px;">Streams <code>&lt;think&gt;</code> trace with live elapsed timer.</div>
          </div>

          <div class="param-group">
            <div class="param-head"><span>Reasoning Effort</span></div>
            <select id="p-effort" style="padding:7px 10px; font-size:12.5px;">
              <option value="low">Low (brief, fastest)</option>
              <option value="medium" selected>Medium (balanced)</option>
              <option value="xhigh">High / xhigh (deep)</option>
            </select>
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Temperature</span>
              <span id="p-temp-val" class="mono tnum">0.70</span>
            </div>
            <input id="p-temp" type="range" min="0" max="1.2" step="0.05" value="0.7">
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Presence Penalty</span>
              <span id="p-pres-val" class="mono tnum">1.20</span>
            </div>
            <input id="p-pres" type="range" min="0" max="2.0" step="0.1" value="1.2">
            <div class="muted" style="font-size:11px;">Prevents repetition loops on 2-bit quants (0 = off).</div>
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Max Tokens</span>
              <span id="p-max-val" class="mono tnum">4096</span>
            </div>
            <input id="p-max" type="range" min="256" max="16384" step="256" value="4096">
          </div>

          <div class="param-group">
            <div class="param-head"><span>System Prompt</span></div>
            <textarea id="p-sys" rows="3" placeholder="Optional system instruction..." style="font-size:12.5px;"></textarea>
          </div>

          <div style="border-top:1px solid var(--border); padding-top:11px;">
            <div class="param-head" style="margin-bottom:8px;">
              <span>Live GPU Telemetry</span>
              <span class="badge amd" style="font-size:10px;">2s poll</span>
            </div>
            <div id="rail-gpus" style="display:flex; flex-direction:column; gap:9px;"></div>
          </div>
        </aside>
      </section>

      <!-- VIEW 3: LOCAL MODELS -->
      <section id="view-models" class="tab-view">
        <div id="bench-prog" class="prog-box" style="margin-top:0; margin-bottom:14px;">
          <div class="row" style="justify-content:space-between; margin-bottom:8px;">
            <strong id="bench-prog-title">Quick Benchmark Running...</strong>
            <div class="row" style="gap:7px;">
              <span id="bench-prog-pct" class="mono tnum">0%</span>
              <button id="btn-bench-cancel" class="btn danger xs">Cancel</button>
            </div>
          </div>
          <div class="bar-track" style="height:8px;"><div id="bench-bar" class="bar-fill cyan"></div></div>
          <div id="bench-prog-meta" class="console-out tnum"></div>
        </div>

        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Local Model Vault</h2>
              <div id="models-dir-label" class="muted mono" style="margin-top:3px; font-size:12px;">Scanning configured directories...</div>
            </div>
            <div class="row">
              <input id="models-search" type="text" placeholder="Filter models..." style="width:220px; padding:7px 11px;">
              <button id="btn-manual-load" class="btn primary sm">Load Custom Path</button>
              <button id="btn-refresh-models" class="btn sm">Refresh</button>
            </div>
          </div>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Model File</th><th>Container</th><th>Size &amp; VRAM Fit</th><th style="text-align:right;">Actions</th></tr></thead>
              <tbody id="models-tbody"><tr><td colspan="4" class="muted">Scanning...</td></tr></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 4: HUGGING FACE HUB -->
      <section id="view-hf" class="tab-view">
        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Hugging Face Model &amp; Quant Downloader</h2>
              <div class="muted" style="margin-top:3px;">Inspect any repository with live GPU VRAM-fit estimation and stream <code>.safetensors</code> or <code>.gguf</code> weights directly to local storage.</div>
            </div>
          </div>
          <div class="preset-chips">
            <span class="muted" style="font-size:11.5px; align-self:center;">Quick inspect:</span>
            <button class="chip-btn" data-repo="Qwen/Qwen3-30B-A3B">Qwen/Qwen3-30B-A3B</button>
            <button class="chip-btn" data-repo="zai-org/GLM-4.7-Flash">zai-org/GLM-4.7-Flash</button>
            <button class="chip-btn" data-repo="google/gemma-4-26B-A4B-it">google/gemma-4-26B-A4B-it</button>
            <button class="chip-btn" data-repo="unsloth/Qwen3.8-Flash-Next-GGUF">unsloth/Qwen3.8-Flash-Next-GGUF</button>
          </div>
          <div class="row" style="margin-bottom:11px;">
            <input id="hf-repo" type="text" placeholder="org/repository (e.g. zai-org/GLM-4.7-Flash)" style="flex:2; min-width:240px;">
            <input id="hf-token" type="password" placeholder="Optional HF token (hf_...)" style="flex:1; min-width:170px;">
            <button id="btn-hf-inspect" class="btn primary">Inspect Repo</button>
          </div>
          <div class="row" style="margin-bottom:13px;">
            <span class="muted" style="white-space:nowrap;">Destination folder:</span>
            <input id="hf-dest" type="text" placeholder="/path/to/models" style="flex:1; min-width:220px;">
          </div>
          <div id="hf-vram-summary" style="margin-bottom:10px;"></div>
          <div id="hf-files-wrap" style="overflow-x:auto;"></div>
          <div id="hf-prog" class="prog-box">
            <div class="row" style="justify-content:space-between; margin-bottom:8px;">
              <strong id="hf-prog-title">Downloading...</strong>
              <button id="btn-hf-cancel" class="btn danger sm">Cancel</button>
            </div>
            <div class="bar-track" style="height:9px;"><div id="hf-bar" class="bar-fill cyan"></div></div>
            <div id="hf-prog-meta" class="console-out tnum"></div>
            <div id="hf-done-actions" class="row" style="margin-top:10px; display:none;"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 5: QUANTIZER STUDIO -->
      <section id="view-quantize" class="tab-view">
        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">ROCmFPX Pre-Swizzle &amp; Quantizer Studio</h2>
              <div class="muted" style="margin-top:3px;">Drop a <code>.safetensors</code> or <code>.gguf</code> checkpoint to quantize or repack into AMD Tile-16 pre-swizzled <code>rocmfpx_v1</code> <code>.safetensors</code> (2.6× faster startup, zero speed loss).</div>
            </div>
            <span id="q-vram-cap" class="badge gg tnum">Detecting GPUs...</span>
          </div>

          <div id="dropzone" class="dropzone">
            <div class="dropzone-icon">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            </div>
            <div style="font-weight:700; font-size:14.5px;">Drop a <code>.safetensors</code> or <code>.gguf</code> checkpoint here</div>
            <div class="muted" style="margin-top:4px;">or click to browse — streams directly to disk with constant 256 KiB RAM</div>
            <input id="file-picker" type="file" accept=".safetensors,.gguf" style="display:none;">
          </div>

          <div id="upload-prog" class="prog-box">
            <div class="row" style="justify-content:space-between; margin-bottom:8px;">
              <strong id="upload-title">Uploading...</strong>
              <span id="upload-pct" class="mono tnum">0%</span>
            </div>
            <div class="bar-track" style="height:9px;"><div id="upload-bar" class="bar-fill cyan"></div></div>
          </div>

          <div class="grid grid-2" style="margin-top:16px;">
            <div>
              <label class="muted" style="display:block; margin-bottom:5px; font-weight:600;">Input Model Path (.safetensors, HF dir, or .gguf)</label>
              <input id="q-input" type="text" placeholder="/path/to/model.safetensors or HF directory">
            </div>
            <div>
              <label class="muted" style="display:block; margin-bottom:5px; font-weight:600;">Output Pre-Swizzled .safetensors Path</label>
              <input id="q-output" type="text" placeholder="Auto-generated from input path">
            </div>
          </div>

          <div style="margin-top:16px; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted);">Target ROCmFPX Format</div>
          <div class="fmt-grid" id="fmt-grid">
            <div class="fmt-card selected" data-fmt="Q4_T_ROCMFPX" data-bpw="4.30">
              <div class="title">Q4_T_ROCMFPX <span class="badge st">4.3 bpw</span></div>
              <div class="desc">Near-lossless 4-bit ROCmTrellis codebook quantization.</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="Q4_0_ROCMI4" data-bpw="4.25">
              <div class="title">Q4_0_ROCMI4 <span class="badge amd">4.25 bpw</span></div>
              <div class="desc">Maximum decode &amp; WMMA speed native AMD INT4.</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="HYBRID_I4_E8" data-bpw="3.05">
              <div class="title">HYBRID_I4_E8 <span class="badge amd">~3.05 bpw</span></div>
              <div class="desc">Mixed Q2_0_ROCME8 gate/up + Q4_0_ROCMI4 down/shexp/GDN (DP-ready).</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="Q3_T_ROCMFPX" data-bpw="3.30">
              <div class="title">Q3_T_ROCMFPX <span class="badge vio">3.3 bpw</span></div>
              <div class="desc">Compact 3-bit ROCmTrellis (~25% smaller VRAM).</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="Q2_0_ROCME8" data-bpw="2.25">
              <div class="title">Q2_0_ROCME8 <span class="badge amb">2.25 bpw</span></div>
              <div class="desc">Fast native 2-bit E8 lattice (ideal for huge MoEs).</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="Q2_T_ROCMFPX" data-bpw="2.30">
              <div class="title">Q2_T_ROCMFPX <span class="badge amb">2.3 bpw</span></div>
              <div class="desc">Ultra-compact 2-bit ROCmTrellis codebook quant.</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="Q6_0_ROCMFPX" data-bpw="6.25">
              <div class="title">Q6_0_ROCMFPX <span class="badge gg">6.25 bpw</span></div>
              <div class="desc">High-precision 6-bit ROCmFPX for sensitive layers.</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="Q8_0" data-bpw="8.50">
              <div class="title">Q8_0 <span class="badge gg">8.5 bpw</span></div>
              <div class="desc">Reference-grade 8-bit quantization for drafters / heads.</div>
              <div class="fmt-fit"></div>
            </div>
            <div class="fmt-card" data-fmt="copy" data-bpw="0">
              <div class="title">Pre-Swizzle Repack <span class="badge st">Lossless</span></div>
              <div class="desc">Zero-loss GGUF &rarr; AMD_TILE16_SWIZ .safetensors.</div>
              <div class="fmt-fit"></div>
            </div>
          </div>

          <div class="row" style="margin:14px 0 16px; gap:20px;">
            <label class="row" style="cursor:pointer; font-size:13px;">
              <span class="switch"><input id="q-preswiz" type="checkbox" checked><span class="slider"></span></span>
              Pre-swizzle on disk (<code>AMD_TILE16_SWIZ</code>)
            </label>
            <label class="row" style="cursor:pointer; font-size:13px;">
              <span class="switch"><input id="q-hadamard" type="checkbox"><span class="slider"></span></span>
              Prism Hadamard-256 rotation (BF16/F16 sources)
            </label>
            <label class="row" style="cursor:pointer; font-size:13px;">
              <span class="switch"><input id="q-lmhead-q4" type="checkbox"><span class="slider"></span></span>
              Quantize <code>lm_head</code> to Q4_0_ROCMI4 (<code>--lm-head-q4</code>)
            </label>
          </div>

          <div class="row">
            <button id="btn-start-quant" class="btn primary">Start Quantization Job</button>
            <button id="btn-cancel-quant" class="btn danger" style="display:none;">Cancel Job</button>
          </div>

          <div id="q-prog" class="prog-box">
            <div class="row" style="justify-content:space-between; margin-bottom:8px;">
              <strong id="q-prog-title">Quantizing...</strong>
              <span id="q-prog-pct" class="mono tnum">0.0%</span>
            </div>
            <div class="bar-track" style="height:9px;"><div id="q-bar" class="bar-fill"></div></div>
            <div id="q-prog-meta" class="console-out tnum"></div>
            <div id="q-done-actions" class="row" style="margin-top:10px; display:none;"></div>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<!-- CONNECT CLIENT MODAL -->
<div id="modal-connect" class="modal-overlay">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Connect Client to ROCmFPX API</h3>
      <button class="btn ghost sm" onclick="closeModal('modal-connect')">Close</button>
    </div>
    <div class="code-tabs" id="connect-tabs">
      <button class="code-tab active" data-ctab="openwebui">OpenWebUI</button>
      <button class="code-tab" data-ctab="pi">pi (models.json)</button>
      <button class="code-tab" data-ctab="curl">curl</button>
      <button class="code-tab" data-ctab="python">Python (openai)</button>
    </div>
    <div id="connect-desc" class="muted" style="margin-bottom:9px; font-size:12.5px;"></div>
    <div class="code-block" style="margin-top:0;">
      <div class="code-hdr">
        <span id="connect-lang">config</span>
        <button id="btn-copy-snippet" class="code-copy">Copy Snippet</button>
      </div>
      <pre><code id="connect-code"></code></pre>
    </div>
    <div class="row" style="justify-content:space-between; margin-top:12px;">
      <span id="connect-endpoint" class="mono muted"></span>
      <button id="btn-copy-v1" class="btn sm">Copy /v1 Base URL</button>
    </div>
  </div>
</div>

<!-- MODEL HOT-SWAP MODAL -->
<div id="modal-load" class="modal-overlay">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3>Hot-Swap Active Model</h3>
      <button id="btn-load-close" class="btn ghost sm" onclick="closeModal('modal-load')">Close</button>
    </div>
    <div class="muted" style="margin-bottom:12px; font-size:12.5px;">
      Drains in-flight inference requests cleanly, releases current VRAM, and loads the selected checkpoint without restarting the server.
    </div>
    <div style="display:flex; flex-direction:column; gap:11px;">
      <div>
        <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Checkpoint Path (.safetensors or .gguf)</label>
        <input id="ld-path" type="text" placeholder="/path/to/model.safetensors">
      </div>
      <div class="grid grid-2">
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Model Alias (OpenAI /v1 ID)</label>
          <input id="ld-alias" type="text" placeholder="Auto from filename">
        </div>
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Optional Draft Model Path (DFlash2)</label>
          <input id="ld-draft" type="text" placeholder="Leave blank if unused">
        </div>
      </div>
      <div>
        <label class="muted" style="display:block; font-weight:600;">Target AMD GPUs (select 2+ for Tensor Parallelism)</label>
        <div id="ld-gpu-list" class="gpu-check-grid"></div>
      </div>
      <div class="grid grid-3">
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Context (--ctx)</label>
          <input id="ld-ctx" type="number" min="512" max="262144" step="512" value="16384">
        </div>
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Parallel Slots (1–64)</label>
          <input id="ld-par" type="number" min="1" max="64" step="1" value="16">
        </div>
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">KV Pool MiB (0 = auto)</label>
          <input id="ld-kvmb" type="number" min="0" max="65536" step="256" value="0">
        </div>
      </div>
      <div class="grid grid-3">
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Multi-GPU Mode</label>
          <select id="ld-mgpu">
            <option value="tp">Tensor Parallel (TP)</option>
            <option value="dp">Data Parallel (DP — Zero AllReduce)</option>
          </select>
        </div>
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">KV Cache Precision</label>
          <select id="ld-kv">
            <option value="F16">F16 (Default)</option>
            <option value="Q8_0">Q8_0 (2× Context / Concurrency)</option>
          </select>
        </div>
        <div>
          <label class="muted" style="display:block; margin-bottom:4px; font-weight:600;">Speculative Mode</label>
          <select id="ld-spec">
            <option value="none">none (Plain Decode)</option>
            <option value="ngram">ngram (Prompt-Aware Spec)</option>
            <option value="hybrid">hybrid (MTP + N-gram)</option>
            <option value="mtp-greedy">mtp-greedy (Batched Native MTP)</option>
            <option value="dflash2">dflash2 (Block-Diffusion Draft)</option>
          </select>
        </div>
      </div>
      <div id="ld-err" style="display:none; color:#ef4444; font-size:12.5px; padding:8px 10px; border-radius:8px; background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.3);"></div>
      <div class="row" style="justify-content:flex-end; margin-top:4px;">
        <button id="btn-load-cancel" class="btn ghost" onclick="closeModal('modal-load')">Cancel</button>
        <button id="btn-load-confirm" class="btn primary">Load &amp; Hot-Swap</button>
      </div>
    </div>
  </div>
</div>

<!-- PERSISTENT BACKGROUND JOBS DRAWER -->
<aside id="jobs-drawer" class="jobs-drawer">
  <div class="modal-hdr" style="margin-bottom:4px;">
    <h3>Background Jobs</h3>
    <div class="row" style="gap:6px;">
      <button id="btn-jobs-refresh" class="btn ghost xs">Refresh</button>
      <button id="btn-jobs-close" class="btn ghost xs">Close</button>
    </div>
  </div>
  <div class="muted" style="font-size:12px;">Downloads, quantizations &amp; quick benchmarks persist across page reloads.</div>
  <div id="jobs-list" class="jobs-list"></div>
</aside>

<div id="toast" class="toast"></div>

<script>
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

let selectedFmt = 'Q4_T_ROCMFPX';
let activeQuantJob = null;
let activeHfJob = null;
let activeBenchJob = null;
let chatAbort = null;
let burstAbort = null;
let defaultModelDir = '';
let localModelsCache = [];
let latestGpus = [];
let latestStatus = null;
let latestJobs = [];
let uploadedBytesByPath = {};
let activeConnectTab = 'openwebui';
const gpuHist = {}; // gpu_id -> { load: [], pwr: [] }
const tpsHist = { agg: [], stream: [] };

// Persistent multi-chat storage
const CHATS_KEY = 'rocmfpx_chats_v2';
let chatSessions = [];
let activeSessionId = null;

const VIEW_META = {
  overview: ['System Overview', 'Real-time AMD Radeon telemetry, paged batching & speculative engine'],
  chat:     ['Live Playground', 'Multi-chat SSE playground with reasoning timer, syntax highlighting & burst testing'],
  models:   ['Local Model Vault', 'Hot-swap checkpoints, check VRAM fit & run quick benchmarks'],
  hf:       ['Hugging Face Hub', 'Inspect remote repos with VRAM-fit estimates and stream weights to disk'],
  quantize: ['Quantizer Studio', 'Convert or pre-swizzle checkpoints into native AMD_TILE16_SWIZ .safetensors']
};

function toast(msg, isErr = false) {
  const el = $('#toast');
  el.textContent = msg;
  el.className = 'toast show' + (isErr ? ' err' : '');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2800);
}

function fmtBytes(b) {
  if (!b || b < 0) return '0 B';
  const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let i = 0; while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return b.toFixed(i >= 3 ? 2 : 1) + ' ' + u[i];
}
function fmtNum(n) { return Number(n || 0).toLocaleString(); }
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}
function jsEsc(s) {
  return String(s ?? '').replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\n/g, '\\n');
}

async function copyText(txt, label = 'Copied to clipboard') {
  try {
    await navigator.clipboard.writeText(txt);
    toast(label);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = txt; document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); ta.remove();
    toast(label);
  }
}

// Theme Toggle
function applyTheme(theme) {
  const t = theme === 'light' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', t);
  localStorage.setItem('rocmfpx_theme', t);
  $('#theme-icon').textContent = t === 'light' ? '☾' : '☀';
}
applyTheme(localStorage.getItem('rocmfpx_theme') || 'dark');
$('#btn-theme').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
});

// Mobile Drawer & Overlays
function closeAllDrawers() {
  $('#sidebar').classList.remove('open');
  $('#jobs-drawer').classList.remove('open');
  $('#drawer-backdrop').classList.remove('show');
}
$('#btn-menu').addEventListener('click', () => {
  $('#sidebar').classList.add('open');
  $('#drawer-backdrop').classList.add('show');
});
$('#btn-jobs-open').addEventListener('click', () => {
  $('#jobs-drawer').classList.add('open');
  $('#drawer-backdrop').classList.add('show');
  pollJobs();
});
$('#btn-jobs-close').addEventListener('click', closeAllDrawers);
$('#drawer-backdrop').addEventListener('click', closeAllDrawers);

window.closeModal = function(id) {
  const el = $('#' + id);
  if (el) el.classList.remove('show');
};
$$('.modal-overlay').forEach(ov => ov.addEventListener('click', e => {
  if (e.target === ov) ov.classList.remove('show');
}));

function switchView(view) {
  $$('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  $$('.tab-view').forEach(v => v.classList.toggle('active', v.id === 'view-' + view));
  $('#workspace').classList.toggle('chat-mode', view === 'chat');
  const meta = VIEW_META[view] || ['ROCmFPX Studio v2', ''];
  $('#top-title').textContent = meta[0];
  $('#top-sub').textContent = meta[1];
  $('#top-cta').style.display = (view === 'chat') ? 'none' : 'inline-flex';
  closeAllDrawers();
  if (view === 'models') refreshModels();
  if (view === 'quantize') updateQuantFitCards();
  if (view === 'chat') setTimeout(() => $('#chat-input').focus(), 40);
}
$$('.nav-btn').forEach(btn => btn.addEventListener('click', () => switchView(btn.dataset.view)));
$('#top-cta').addEventListener('click', () => switchView('chat'));

// Connect Client Modal
function getConnectSnippet(tab) {
  const origin = window.location.origin;
  const v1 = origin + '/v1';
  const alias = latestStatus?.model_alias || 'rocmfpx-model';
  const ctx = latestStatus?.max_seq_len || 32768;
  if (tab === 'openwebui') {
    return {
      lang: 'OpenWebUI Admin → Connections → OpenAI API',
      desc: 'Add an OpenAI-compatible connection in OpenWebUI using these exact values (CORS & OpenWebUI custom headers are pre-enabled for LAN/Tailscale).',
      code: `URL     : ${v1}\nAPI Key : none\nModel   : ${alias}\n\n# Docker note (if OpenWebUI runs in Docker on the same host):\n# URL   : http://host.docker.internal:${window.location.port || 8080}/v1`
    };
  }
  if (tab === 'pi') {
    return {
      lang: '~/.pi/agent/models.json',
      desc: 'Drop this provider block into your pi models.json to stream chat, reasoning, and native tool calls directly from ROCmFPX.',
      code: JSON.stringify({
        providers: {
          rocmfpx: {
            baseUrl: v1,
            apiKey: 'none',
            api: 'openai-completions',
            models: [{
              id: alias,
              name: latestStatus?.model_name || alias,
              reasoning: true,
              input: ['text'],
              contextWindow: ctx,
              maxTokens: Math.min(16384, ctx)
            }]
          }
        }
      }, null, 2)
    };
  }
  if (tab === 'curl') {
    return {
      lang: 'bash',
      desc: 'Stream a chat completion directly from your terminal using standard OpenAI SSE.',
      code: `curl -sS -N ${v1}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{\n    "model": "${alias}",\n    "stream": true,\n    "temperature": 0.6,\n    "max_tokens": 256,\n    "messages": [{"role": "user", "content": "Explain HIP graphs in 3 bullets."}]\n  }'`
    };
  }
  return {
    lang: 'python',
    desc: 'Use the official OpenAI Python SDK pointed at your local ROCmFPX engine.',
    code: `from openai import OpenAI\n\nclient = OpenAI(base_url="${v1}", api_key="none")\nresp = client.chat.completions.create(\n    model="${alias}",\n    messages=[{"role": "user", "content": "Hello from ROCmFPX!"}],\n    temperature=0.6,\n    max_tokens=256,\n)\nprint(resp.choices[0].message.content)`
  };
}
function renderConnectModal() {
  const info = getConnectSnippet(activeConnectTab);
  $('#connect-desc').textContent = info.desc;
  $('#connect-lang').textContent = info.lang;
  $('#connect-code').textContent = info.code;
  $('#connect-endpoint').textContent = window.location.origin + '/v1';
  $$('#connect-tabs .code-tab').forEach(b => b.classList.toggle('active', b.dataset.ctab === activeConnectTab));
}
function openConnectModal() {
  renderConnectModal();
  $('#modal-connect').classList.add('show');
}
$('#btn-connect-open').addEventListener('click', openConnectModal);
$('#btn-sb-connect').addEventListener('click', openConnectModal);
$$('#connect-tabs .code-tab').forEach(b => b.addEventListener('click', () => {
  activeConnectTab = b.dataset.ctab;
  renderConnectModal();
}));
$('#btn-copy-snippet').addEventListener('click', () => copyText($('#connect-code').textContent, 'Copied client snippet'));
$('#btn-copy-v1').addEventListener('click', () => copyText(window.location.origin + '/v1', 'Copied ' + window.location.origin + '/v1'));

// VRAM Fit Helper (computed live from /api/gpus)
function getGpuVramCaps() {
  const gpus = latestGpus || [];
  let maxSingleGib = 0, totalGib = 0;
  gpus.forEach(g => {
    const gib = (g.vram_total_mb || 0) / 1024;
    if (gib > maxSingleGib) maxSingleGib = gib;
    totalGib += gib;
  });
  return { maxSingleGib, totalGib, count: gpus.length };
}
function vramFitBadge(bytes) {
  const { maxSingleGib, totalGib, count } = getGpuVramCaps();
  if (!bytes || bytes <= 0 || totalGib <= 0) return '<span class="badge">—</span>';
  const gib = bytes / (1024 ** 3);
  if (gib * 1.18 <= maxSingleGib) return `<span class="badge st" title="Comfortable KV headroom on 1 GPU">Fits 1 GPU</span>`;
  if (gib * 1.04 <= maxSingleGib) return `<span class="badge amb" title="Tight KV headroom on 1 GPU (recommend Q8_0 KV)">Tight 1 GPU</span>`;
  if (count > 1 && gib * 1.14 <= totalGib) return `<span class="badge gg" title="Fits with Multi-GPU Tensor Parallelism">Multi-GPU (${count}×)</span>`;
  return `<span class="badge amd" title="Exceeds detected GPU VRAM (${totalGib.toFixed(0)} GiB)">Exceeds VRAM</span>`;
}

// SVG Radial Ring Helper
function renderRing(pct, valueStr, unitStr, label, gradId, c1, c2) {
  const C = 194.78;
  const clamped = Math.max(0, Math.min(100, pct || 0));
  const off = C * (1 - clamped / 100);
  return `<div class="ring-box">
    <div class="ring-wrap">
      <svg class="ring-svg" viewBox="0 0 78 78">
        <defs><linearGradient id="${gradId}" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="${c1}"/><stop offset="100%" stop-color="${c2}"/>
        </linearGradient></defs>
        <circle class="ring-bg" cx="39" cy="39" r="31"/>
        <circle class="ring-fg" cx="39" cy="39" r="31" stroke="url(#${gradId})"
                stroke-dasharray="${C}" stroke-dashoffset="${off.toFixed(2)}"/>
      </svg>
      <div class="ring-center tnum">
        <span class="ring-num">${esc(valueStr)}</span>
        <span class="ring-unit">${esc(unitStr)}</span>
      </div>
    </div>
    <span class="ring-lbl">${esc(label)}</span>
  </div>`;
}

// Single-Series Sparkline SVG
function renderSparkline(vals, maxVal, strokeColor, fillId) {
  const w = 240, h = 36;
  const arr = vals.length >= 2 ? vals : [0, vals[0] || 0];
  const step = w / Math.max(1, arr.length - 1);
  const pts = arr.map((v, i) => {
    const x = (i * step).toFixed(1);
    const y = (h - 2 - (Math.max(0, Math.min(maxVal, v)) / Math.max(1e-6, maxVal)) * (h - 6)).toFixed(1);
    return `${x},${y}`;
  });
  const line = pts.join(' ');
  const area = `0,${h} ${line} ${w},${h}`;
  return `<svg class="spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    <defs><linearGradient id="${fillId}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="${strokeColor}" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="${strokeColor}" stop-opacity="0.0"/>
    </linearGradient></defs>
    <polygon points="${area}" fill="url(#${fillId})"/>
    <polyline points="${line}" fill="none" stroke="${strokeColor}" stroke-width="1.8" stroke-linejoin="round"/>
  </svg>`;
}

// Dual-Series Throughput Sparkline SVG (Aggregate emerald vs Per-Stream cyan)
function renderDualSparkline(aggVals, strVals) {
  const w = 300, h = 44;
  const a = aggVals.length >= 2 ? aggVals : [0, aggVals[0] || 0];
  const s = strVals.length >= 2 ? strVals : [0, strVals[0] || 0];
  const maxVal = Math.max(50, ...a, ...s) * 1.12;
  const toPts = (arr) => {
    const step = w / Math.max(1, arr.length - 1);
    return arr.map((v, i) => `${(i * step).toFixed(1)},${(h - 3 - (Math.max(0, v) / maxVal) * (h - 7)).toFixed(1)}`).join(' ');
  };
  const aLine = toPts(a), sLine = toPts(s);
  return `<svg class="spark-svg" style="height:44px;" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    <defs>
      <linearGradient id="dspAgg" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#10b981" stop-opacity="0.30"/>
        <stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>
      </linearGradient>
    </defs>
    <polygon points="0,${h} ${aLine} ${w},${h}" fill="url(#dspAgg)"/>
    <polyline points="${aLine}" fill="none" stroke="#10b981" stroke-width="1.9" stroke-linejoin="round"/>
    <polyline points="${sLine}" fill="none" stroke="#38bdf8" stroke-width="1.6" stroke-dasharray="3 2" stroke-linejoin="round"/>
  </svg>`;
}

// Live Polling (/api/gpus + /api/status)
async function pollStatus() {
  try {
    const [gRes, sRes] = await Promise.all([fetch('/api/gpus'), fetch('/api/status')]);
    const gpusData = await gRes.json();
    const st = await sRes.json();
    latestGpus = gpusData.gpus || [];
    latestStatus = st;

    const gpus = latestGpus;
    const pill = $('#hdr-live');
    if (st.reloading) {
      pill.className = 'status-pill reloading';
      $('#hdr-live-text').textContent = 'Hot-swapping model...';
    } else {
      pill.className = 'status-pill live';
      const slotsTag = (st.parallel_slots || 1) > 1 ? `C=${st.active_slots || 0}/${st.parallel_slots}` : (st.spec_mode || 'none').toUpperCase();
      $('#hdr-live-text').textContent = `${st.model_alias || 'Online'} · ${slotsTag}`;
    }

    const isRestricted = st.access_policy !== 'public';
    $('#sec-badge').className = 'sec-badge' + (isRestricted ? '' : ' warn');
    $('#sec-text').textContent = isRestricted ? 'LAN & Tailscale Only' : 'Public Access Enabled';

    if (st.model_dir && !defaultModelDir) {
      defaultModelDir = st.model_dir;
      if (!$('#hf-dest').value) $('#hf-dest').value = defaultModelDir;
    }

    let totMb = 0, usedMb = 0;
    gpus.forEach(g => {
      totMb += g.vram_total_mb || 0;
      usedMb += g.vram_used_mb || 0;
      if (!gpuHist[g.id]) gpuHist[g.id] = { load: [], pwr: [] };
      gpuHist[g.id].load.push(Math.max(0, g.busy_pct || 0));
      gpuHist[g.id].pwr.push(Math.max(0, g.power_w || 0));
      if (gpuHist[g.id].load.length > 48) gpuHist[g.id].load.shift();
      if (gpuHist[g.id].pwr.length > 48) gpuHist[g.id].pwr.shift();
    });
    const poolPct = totMb > 0 ? (100 * usedMb / totMb) : 0;
    $('#sb-vram-val').textContent = `${(usedMb/1024).toFixed(1)} / ${(totMb/1024).toFixed(1)} GiB`;
    $('#sb-vram-bar').style.width = poolPct.toFixed(1) + '%';
    const caps = getGpuVramCaps();
    $('#q-vram-cap').textContent = caps.count > 0
      ? `${caps.count} GPU${caps.count > 1 ? 's' : ''} · ${caps.maxSingleGib.toFixed(0)} GiB/GPU (${caps.totalGib.toFixed(0)} GiB total)`
      : 'No AMD GPU detected';

    if (!st.reloading) {
      // Top 4 KPIs
      $('#kpi-model').textContent = st.model_name || st.model_alias || 'Loaded';
      const fmtPretty = (st.container_format || 'gguf').replace('rocmfpx_safetensors', 'ROCmFPX SafeTensors').toUpperCase();
      $('#kpi-model-sub').innerHTML = `<span class="badge st">${esc(fmtPretty)}</span><span>${st.n_layer || 0}L · ${st.n_expert || 0}E · ${esc(st.template_family || 'auto')}</span>`;

      const parN = st.parallel_slots || 1;
      const specLbl = (st.spec_mode || 'none').toUpperCase() + (st.draft_mode && st.draft_mode !== 'OFF' ? ' · ' + st.draft_mode : '');
      const dpTag = st.data_parallel ? `DP×${st.dp_replicas || 2} ` : '';
      $('#kpi-spec').textContent = parN > 1 ? `${dpTag}Batch C=${parN} · ${specLbl}` : `${dpTag}${specLbl}`;
      $('#kpi-spec-sub').textContent = `Ctx ${fmtNum(st.max_seq_len)} · ${st.kv_type || 'F16'} KV · GPU[${(st.devices || [0]).join(',')}]`;

      $('#kpi-vram').textContent = `${(usedMb/1024).toFixed(1)} / ${(totMb/1024).toFixed(1)} GiB`;
      $('#kpi-vram-sub').textContent = `${poolPct.toFixed(1)}% used · ${((totMb - usedMb)/1024).toFixed(1)} GiB free across ${gpus.length} GPU${gpus.length === 1 ? '' : 's'}`;

      const recs = st.recent_runs || [];
      $('#runs-count').textContent = `${recs.length} run${recs.length === 1 ? '' : 's'}`;
      const liveAgg = Number(st.live_agg_tok_s || 0);
      const liveStr = Number(st.live_per_stream_tok_s || 0);
      if (liveAgg > 0.1 && (st.active_slots || 0) > 0) {
        $('#kpi-tps').textContent = `${liveAgg.toFixed(1)} tok/s`;
        $('#kpi-tps-sub').textContent = `Live Agg · ${liveStr.toFixed(1)} tok/s/stream · ${st.active_slots} active`;
      } else if (recs.length > 0) {
        const last = recs[recs.length - 1];
        const peak = Math.max(...recs.map(r => r.decode_tok_s || 0));
        $('#kpi-tps').textContent = `${last.decode_tok_s.toFixed(1)} tok/s`;
        $('#kpi-tps-sub').textContent = `Peak ${peak.toFixed(1)} tok/s · PP ${last.prefill_tok_s.toFixed(0)} tok/s`;
      } else {
        $('#kpi-tps').textContent = 'Ready';
        $('#kpi-tps-sub').textContent = 'Run a prompt or quick bench';
      }

      // Continuous Batching & Paged KV Telemetry
      const bm = st.batch || st;
      const actSlots = bm.active_slots || 0;
      const maxSlots = bm.parallel_slots || 1;
      const queued = bm.queued_requests || 0;
      const kvUsed = bm.kv_pages_used || 0;
      const kvTot = bm.kv_pages_total || 0;
      const kvPct = kvTot > 0 ? (100 * kvUsed / kvTot) : 0;
      const lazyMib = Number(bm.lazy_state_mib || 0);
      const lazySlots = bm.lazy_state_slots_alloc || 0;
      const drafted = Number(bm.solo_spec_drafted || 0);
      const accepted = Number(bm.solo_spec_accepted || 0);
      const accPct = drafted > 0 ? (100 * accepted / drafted) : 0;

      $('#batch-mode-badge').textContent = maxSlots > 1 ? `Paged Continuous Batch (C=${maxSlots})` : 'Single-Stream Engine';
      $('#batch-mode-badge').className = 'badge ' + (maxSlots > 1 ? 'st' : 'vio');
      $('#batch-queue-badge').textContent = `Queued: ${queued}`;
      $('#batch-queue-badge').className = 'badge ' + (queued > 0 ? 'amb' : '');

      $('#bm-slots').textContent = `${actSlots} / ${maxSlots}`;
      $('#bm-slots-bar').style.width = (maxSlots > 0 ? Math.min(100, 100 * actSlots / maxSlots) : 0).toFixed(1) + '%';
      $('#bm-steps').textContent = `${fmtNum(bm.batch_steps_total || 0)} steps · TTFT ${bm.last_ttft_ms > 0 ? Number(bm.last_ttft_ms).toFixed(1) + ' ms' : '—'}`;

      $('#bm-kv').textContent = kvTot > 0 ? `${fmtNum(kvUsed)} / ${fmtNum(kvTot)} pg` : 'Static KV';
      $('#bm-kv-bar').style.width = kvPct.toFixed(1) + '%';
      $('#bm-kv-toks').textContent = kvTot > 0 ? `${fmtNum(bm.kv_tokens_used || 0)} / ${fmtNum(bm.kv_tokens_total || 0)} tok (${kvPct.toFixed(1)}%)` : `Ctx ${fmtNum(st.max_seq_len)} (${st.kv_type || 'F16'})`;

      $('#bm-lazy').textContent = lazyMib > 0 ? `${lazyMib.toFixed(1)} MiB` : '0.0 MiB';
      $('#bm-lazy-sub').textContent = lazySlots > 0 ? `${lazySlots} recurrent state slot${lazySlots === 1 ? '' : 's'} active` : 'On-demand FP32 GDN / Conv state';

      $('#bm-spec').textContent = drafted > 0 ? `${accPct.toFixed(1)}%` : (st.spec_mode === 'none' ? 'OFF' : 'Idle');
      $('#bm-spec-sub').textContent = drafted > 0 ? `${fmtNum(accepted)} / ${fmtNum(drafted)} drafted accepted` : `Mode: ${(st.spec_mode || 'none').toUpperCase()}`;

      // Dual-series throughput sparkline
      const effAgg = liveAgg > 0 ? liveAgg : (recs.length > 0 && actSlots > 0 ? recs[recs.length - 1].decode_tok_s : 0);
      const effStr = liveStr > 0 ? liveStr : effAgg;
      tpsHist.agg.push(effAgg);
      tpsHist.stream.push(effStr);
      if (tpsHist.agg.length > 48) tpsHist.agg.shift();
      if (tpsHist.stream.length > 48) tpsHist.stream.shift();
      const peakAgg = Math.max(0, ...tpsHist.agg);
      $('#sp-agg-val').textContent = effAgg.toFixed(1);
      $('#sp-str-val').textContent = effStr.toFixed(1);
      $('#sp-peak-val').textContent = `Peak ${peakAgg.toFixed(1)}`;
      $('#dual-spark-box').innerHTML = renderDualSparkline(tpsHist.agg, tpsHist.stream);

      // Engine Specs
      $('#active-fmt').textContent = fmtPretty;
      const archDesc = `${st.architecture || '—'} · ${st.n_layer || 0}L · ${st.n_embd || 0}d`;
      const attnDesc = st.n_head ? `${st.n_head} Q / ${st.n_head_kv || 0} KV heads` : '—';
      const moeDesc  = st.n_expert ? `${st.n_expert} total / ${st.n_expert_used || 0} active` : 'Dense';
      const ctxDesc  = `${fmtNum(st.max_seq_len)} / ${fmtNum(st.context_native || st.max_seq_len)} (${st.kv_type || 'F16'} KV)`;
      const devList  = (st.devices && st.devices.length) ? st.devices.map(d => 'GPU ' + d).join(', ') : 'GPU 0';
      $('#model-specs').innerHTML = `
        <div class="spec-item"><div class="k">Model Alias &amp; Template</div><div class="v mono">${esc(st.model_alias)} · ${esc(st.template_family || 'auto')}</div></div>
        <div class="spec-item"><div class="k">Architecture</div><div class="v mono">${esc(archDesc)}</div></div>
        <div class="spec-item"><div class="k">Attention / MoE</div><div class="v mono">${esc(attnDesc)} · ${esc(moeDesc)}</div></div>
        <div class="spec-item"><div class="k">Context &amp; KV</div><div class="v mono tnum">${esc(ctxDesc)}</div></div>
        <div class="spec-item"><div class="k">Speculative &amp; Active GPUs</div><div class="v mono">${esc(specLbl)} · ${esc(devList)}</div></div>
        <div class="spec-item"><div class="k">Network Access Policy</div><div class="v mono" style="color:${isRestricted ? '#10b981' : '#d97706'};">${isRestricted ? 'Localhost + LAN + Tailscale' : 'Public Allowed'}</div></div>
        <div class="spec-item full">
          <div class="k" style="display:flex; justify-content:space-between; align-items:center;">
            <span>Loaded Checkpoint Path</span>
            <button class="code-copy" onclick="copyText('${jsEsc(st.model_path)}', 'Copied model path')">Copy</button>
          </div>
          <div class="v mono" style="font-size:11.5px; color:var(--text-2); margin-top:4px;">${esc(st.model_path)}</div>
        </div>`;

      // Recent Runs
      if (recs.length === 0) {
        $('#recent-runs-wrap').innerHTML = `<div style="padding:24px 12px; text-align:center;">
          <div class="muted" style="margin-bottom:12px;">No completions recorded in this session yet.</div>
          <button class="btn sm primary" onclick="switchView('chat')">Run a Prompt in Playground</button>
        </div>`;
      } else {
        $('#recent-runs-wrap').innerHTML = `<table>
          <thead><tr><th>Prompt (Cached)</th><th>Gen</th><th>Prefill</th><th>Decode</th><th>Finish</th></tr></thead>
          <tbody class="mono tnum">${recs.slice(-7).reverse().map(r => {
            const cPct = r.prompt > 0 ? Math.round(100 * r.cached / r.prompt) : 0;
            return `<tr>
              <td>${r.prompt} <span class="muted">(${r.cached}${cPct > 0 ? ' · ' + cPct + '%' : ''})</span></td>
              <td>${r.gen}</td>
              <td>${r.prefill_tok_s.toFixed(0)} tok/s</td>
              <td><span class="badge st">${r.decode_tok_s.toFixed(1)} tok/s</span></td>
              <td><span class="badge">${esc(r.finish)}</span></td>
            </tr>`;
          }).join('')}</tbody></table>`;
      }
    }

    // GPU Hardware Cards
    const activeDevs = new Set(st.devices || []);
    $('#gpu-cards').innerHTML = gpus.map(g => {
      const vPct = g.vram_total_mb > 0 ? (100 * g.vram_used_mb / g.vram_total_mb) : 0;
      const busy = Math.max(0, g.busy_pct || 0);
      const temp = g.temp_c || 0;
      const tempCol = temp >= 80 ? '#ef4444' : (temp >= 65 ? '#f59e0b' : '#10b981');
      const freeGib = Math.max(0, (g.vram_total_mb - g.vram_used_mb) / 1024);
      const hist = gpuHist[g.id] || { load: [busy], pwr: [g.power_w || 0] };
      const inUse = activeDevs.has(g.id);
      return `<div class="card gpu-card">
        <div class="card-head" style="margin-bottom:0;">
          <div style="min-width:0;">
            <div class="card-title">
              <span>GPU ${g.id}</span>
              <span style="color:var(--muted); font-weight:500;">·</span>
              <span class="truncate">${esc(g.name)}</span>
            </div>
          </div>
          <div class="row" style="gap:5px;">
            ${inUse ? '<span class="badge st">Engine GPU</span>' : ''}
            <span class="badge amd">${esc(g.arch)}${g.is_uma ? ' · UMA' : ''}</span>
            <span class="badge ${busy > 15 ? 'gg' : ''}">${busy > 15 ? 'Active' : 'Idle'}</span>
          </div>
        </div>
        <div class="gpu-body">
          <div class="rings-pair">
            ${renderRing(vPct, vPct.toFixed(0) + '%', 'VRAM', `${(g.vram_used_mb/1024).toFixed(1)} GiB`, 'gvr' + g.id, '#ef4444', '#f97316')}
            ${renderRing(busy, busy + '%', 'LOAD', 'Compute', 'gld' + g.id, '#0284c7', '#38bdf8')}
          </div>
          <div class="gpu-stats-col">
            <div class="gpu-metrics-row tnum">
              <div class="mini-stat"><div class="k">Temp</div><div class="v" style="color:${tempCol};">${temp > 0 ? temp.toFixed(0) + '°C' : '—'}</div></div>
              <div class="mini-stat"><div class="k">Power</div><div class="v">${g.power_w > 0 ? g.power_w.toFixed(0) + ' W' : '—'}</div></div>
              <div class="mini-stat"><div class="k">Free VRAM</div><div class="v">${freeGib.toFixed(1)} GiB</div></div>
            </div>
            <div class="spark-wrap">
              <div class="spark-head tnum">
                <span>GPU Load History</span>
                <span>Now ${busy}% · ${(g.power_w || 0).toFixed(0)}W</span>
              </div>
              ${renderSparkline(hist.load, 100, '#38bdf8', 'spf' + g.id)}
            </div>
          </div>
        </div>
      </div>`;
    }).join('');

    $('#rail-gpus').innerHTML = gpus.map(g => {
      const vPct = g.vram_total_mb > 0 ? (100 * g.vram_used_mb / g.vram_total_mb) : 0;
      return `<div>
        <div class="pool-head tnum" style="margin-bottom:4px;">
          <span>GPU ${g.id} · ${g.temp_c > 0 ? g.temp_c.toFixed(0) + '°C' : ''} · ${g.busy_pct >= 0 ? g.busy_pct + '%' : ''}</span>
          <span class="pool-val">${(g.vram_used_mb/1024).toFixed(1)}G</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${vPct.toFixed(1)}%"></div></div>
      </div>`;
    }).join('');

    updateQuantFitCards();
  } catch {
    $('#hdr-live').className = 'status-pill offline';
    $('#hdr-live-text').textContent = 'Disconnected';
  }
}
pollStatus();
setInterval(pollStatus, 2000);

// Persistent Background Jobs Drawer & Auto-Reattach
async function pollJobs(autoAttach = false) {
  try {
    const res = await fetch('/api/jobs');
    const data = await res.json();
    latestJobs = data.jobs || [];
    const running = latestJobs.filter(j => j.status === 'running');
    const badge = $('#jobs-badge');
    badge.textContent = running.length > 0 ? running.length : latestJobs.length;
    badge.className = 'jobs-pill-cnt tnum' + (running.length > 0 ? ' active' : '');
    renderJobsDrawer();

    if (autoAttach) {
      running.forEach(j => {
        if (j.kind === 'quantize' && !activeQuantJob) attachQuantJobStream(j.id, j.output_path);
        if (j.kind === 'hf_download' && !activeHfJob) attachHfJobStream(j.id, j.output_path);
        if (j.kind === 'bench' && !activeBenchJob) attachBenchJobStream(j.id, j.output_path);
      });
    }
  } catch {}
}

function renderJobsDrawer() {
  const wrap = $('#jobs-list');
  if (!latestJobs.length) {
    wrap.innerHTML = '<div class="muted" style="text-align:center; padding:28px 10px;">No background jobs yet. Downloads, quantizations &amp; quick benchmarks appear here.</div>';
    return;
  }
  wrap.innerHTML = latestJobs.map(j => {
    const stCls = j.status === 'done' ? 'st' : (j.status === 'running' ? 'gg' : (j.status === 'failed' ? 'amd' : 'amb'));
    const barCls = j.status === 'done' ? 'emerald' : (j.kind === 'quantize' ? '' : 'cyan');
    const safeOut = jsEsc(j.output_path || '');
    const fn = (j.output_path || '').split('/').pop() || j.id;
    return `<div class="job-card">
      <div class="row" style="justify-content:space-between;">
        <span class="badge vio">${esc(j.kind)}</span>
        <span class="badge ${stCls}">${esc(j.status)} · ${(j.pct || 0).toFixed(0)}%</span>
      </div>
      <div class="mono truncate" style="font-size:12px; font-weight:600;" title="${esc(j.output_path)}">${esc(fn)}</div>
      <div class="bar-track"><div class="bar-fill ${barCls}" style="width:${Math.min(100, j.pct || 0).toFixed(1)}%"></div></div>
      <div class="muted mono" style="font-size:11px; word-break:break-word;">${esc(j.error || j.detail || (j.bytes_done ? `${fmtBytes(j.bytes_done)} / ${fmtBytes(j.bytes_total)} · ${(j.mb_s || 0).toFixed(1)} MB/s` : 'Working...'))}</div>
      <div class="row" style="justify-content:flex-end; gap:6px;">
        ${j.status === 'running' ? `<button class="btn danger xs" onclick="cancelJob('${jsEsc(j.id)}')">Cancel</button>` : ''}
        ${j.status === 'done' && j.output_path && j.kind !== 'bench' ? `<button class="btn primary xs" onclick="openLoadModal('${safeOut}')">Hot-Swap Load</button>` : ''}
        ${j.status === 'done' && j.output_path && j.kind !== 'bench' ? `<button class="btn xs" onclick="startQuickBench('${safeOut}')">Bench</button>` : ''}
      </div>
    </div>`;
  }).join('');
}

window.cancelJob = async function(id) {
  await fetch('/api/jobs/' + id + '/cancel', { method: 'POST' });
  toast('Cancellation requested');
  setTimeout(() => pollJobs(false), 300);
};
$('#btn-jobs-refresh').addEventListener('click', () => pollJobs(false));
pollJobs(true);
setInterval(() => pollJobs(false), 4000);

// Model Hot-Swap Modal
window.openLoadModal = function(pathOverride = '') {
  const st = latestStatus || {};
  const p = pathOverride || st.model_path || '';
  $('#ld-path').value = p;
  const stem = p.split('/').pop().replace(/\.(safetensors|gguf)$/i, '');
  $('#ld-alias').value = (pathOverride && pathOverride !== st.model_path) ? stem : (st.model_alias || stem);
  $('#ld-draft').value = (pathOverride && pathOverride !== st.model_path) ? '' : (st.draft_model_path || '');
  $('#ld-ctx').value = st.max_seq_len || 16384;
  $('#ld-par').value = st.parallel_slots || 16;
  $('#ld-kvmb').value = 0;
  $('#ld-kv').value = (st.kv_type === 'Q8_0') ? 'Q8_0' : 'F16';
  $('#ld-mgpu').value = st.data_parallel ? 'dp' : 'tp';
  $('#ld-spec').value = st.spec_mode || 'ngram';
  $('#ld-err').style.display = 'none';

  const curDevs = new Set(st.devices && st.devices.length ? st.devices : [0]);
  const gpus = latestGpus || [];
  $('#ld-gpu-list').innerHTML = gpus.length ? gpus.map(g => {
    const freeG = Math.max(0, (g.vram_total_mb - g.vram_used_mb) / 1024).toFixed(1);
    const totG = ((g.vram_total_mb || 0) / 1024).toFixed(1);
    return `<label class="gpu-check-item">
      <span class="row" style="gap:8px;">
        <input type="checkbox" class="ld-gpu-cb" value="${g.id}" ${curDevs.has(g.id) ? 'checked' : ''}>
        <strong>GPU ${g.id}</strong>
        <span class="muted">${esc(g.name)} (${esc(g.arch)})</span>
      </span>
      <span class="mono tnum muted">${freeG} / ${totG} GiB free</span>
    </label>`;
  }).join('') : '<div class="muted">Default GPU 0</div>';

  closeAllDrawers();
  $('#modal-load').classList.add('show');
};

$('#btn-ov-swap').addEventListener('click', () => openLoadModal(latestStatus?.model_path || ''));
$('#btn-manual-load').addEventListener('click', () => openLoadModal(''));

$('#btn-load-confirm').addEventListener('click', async () => {
  const model_path = $('#ld-path').value.trim();
  if (!model_path) { toast('Specify a checkpoint path', true); return; }
  const devs = $$('.ld-gpu-cb:checked').map(c => Number(c.value));
  const payload = {
    model_path,
    model_alias: $('#ld-alias').value.trim(),
    draft_model_path: $('#ld-draft').value.trim(),
    devices: devs.length ? devs : [0],
    ctx: Number($('#ld-ctx').value) || 16384,
    parallel_slots: Number($('#ld-par').value) || 16,
    kv_pool_mb: Number($('#ld-kvmb').value) || 0,
    kv_type: $('#ld-kv').value,
    data_parallel: $('#ld-mgpu').value === 'dp',
    spec_mode: $('#ld-spec').value
  };
  const btn = $('#btn-load-confirm');
  const errEl = $('#ld-err');
  errEl.style.display = 'none';
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Hot-Swapping VRAM...';
  try {
    const res = await fetch('/api/model/load', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      errEl.textContent = data.error || ('HTTP ' + res.status);
      errEl.style.display = 'block';
    } else {
      latestStatus = data;
      closeModal('modal-load');
      toast('Model hot-swapped: ' + (data.model_name || data.model_alias));
      pollStatus();
      renderLocalModels($('#models-search').value);
    }
  } catch (e) {
    errEl.textContent = 'Network error: ' + e.message;
    errEl.style.display = 'block';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Load & Hot-Swap';
  }
});

// Quick Benchmark Job
function attachBenchJobStream(jobId, mpath) {
  activeBenchJob = jobId;
  const fn = (mpath || '').split('/').pop() || 'Active Model';
  $('#bench-prog').classList.add('show');
  $('#bench-prog-title').textContent = 'Benchmarking ' + fn;
  $('#bench-bar').className = 'bar-fill cyan';
  $('#bench-bar').style.width = '10%';
  $('#bench-prog-pct').textContent = '10%';
  $('#bench-prog-meta').textContent = 'Running PP128 / TG64 benchmark...';
  const es = new EventSource('/api/jobs/' + jobId + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#bench-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#bench-prog-pct').textContent = (j.pct || 0).toFixed(0) + '%';
    $('#bench-prog-meta').textContent =
      `Status : ${j.status}  |  Step ${j.done || 0}/${j.total || 0}\n` +
      `Result : ${j.detail || 'Working...'}` +
      (j.error ? `\nError  : ${j.error}` : '');
    if (j.status !== 'running') {
      es.close(); activeBenchJob = null;
      if (j.status === 'done') {
        $('#bench-bar').className = 'bar-fill emerald';
        $('#bench-prog-title').textContent = 'Benchmark Complete — ' + fn;
        toast('Quick Bench done: ' + (j.detail || 'OK'));
      } else {
        $('#bench-prog-title').textContent = 'Benchmark ' + j.status;
        if (j.error) toast(j.error, true);
      }
      pollJobs(false);
    }
  };
}

window.startQuickBench = async function(modelPath) {
  const mpath = modelPath || latestStatus?.model_path || '';
  if (!mpath) { toast('No model path specified', true); return; }
  const curDev = (latestStatus?.devices && latestStatus.devices.length) ? latestStatus.devices[0] : 0;
  const res = await fetch('/api/bench/quick', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ model_path: mpath, prompt_len: 128, gen_len: 64, reps: 2, device_id: curDev })
  });
  const data = await res.json();
  if (!res.ok || !data.job_id) { toast(data.error || 'Failed to start quick bench', true); return; }
  switchView('models');
  attachBenchJobStream(data.job_id, mpath);
  pollJobs(false);
};
$('#btn-ov-bench').addEventListener('click', () => startQuickBench(latestStatus?.model_path || ''));
$('#btn-bench-cancel').addEventListener('click', () => {
  if (activeBenchJob) cancelJob(activeBenchJob);
});

// Local Models Browser
function renderLocalModels(filter = '') {
  const q = filter.trim().toLowerCase();
  const activePath = latestStatus?.model_path || '';
  const list = q ? localModelsCache.filter(m => m.name.toLowerCase().includes(q) || m.path.toLowerCase().includes(q)) : localModelsCache;
  if (!list.length) {
    $('#models-tbody').innerHTML = '<tr><td colspan="4" class="muted" style="padding:24px; text-align:center;">No matching .safetensors or .gguf checkpoints found.</td></tr>';
    return;
  }
  $('#models-tbody').innerHTML = list.map(m => {
    const isSt = (m.format || '').includes('safetensors');
    const isActive = activePath && m.path === activePath;
    const safePath = jsEsc(m.path);
    return `<tr>
      <td>
        <div class="row" style="gap:7px;">
          <span style="font-weight:600;">${esc(m.name)}</span>
          ${isActive ? '<span class="badge st">ACTIVE</span>' : ''}
        </div>
        <div class="muted mono" style="font-size:11.5px;">${esc(m.path)}</div>
      </td>
      <td><span class="badge ${isSt ? 'st' : 'gg'}">${esc(m.format)}</span></td>
      <td class="mono tnum">
        <div>${fmtBytes(m.size_bytes)}</div>
        <div style="margin-top:3px;">${vramFitBadge(m.size_bytes)}</div>
      </td>
      <td style="text-align:right; white-space:nowrap;">
        <button class="btn primary sm" onclick="openLoadModal('${safePath}')">${isActive ? 'Reconfigure' : 'Load'}</button>
        <button class="btn emerald sm" onclick="startQuickBench('${safePath}')">Quick Bench</button>
        <button class="btn sm" onclick="sendToQuant('${safePath}')">Quantize</button>
        <button class="btn ghost sm" onclick="copyText('${safePath}', 'Copied path')">Copy</button>
      </td>
    </tr>`;
  }).join('');
}

async function refreshModels() {
  try {
    const res = await fetch('/api/models/local');
    const data = await res.json();
    localModelsCache = data.models || [];
    $('#nav-model-cnt').textContent = localModelsCache.length;
    $('#models-dir-label').textContent = 'Folders: ' + (data.dirs || []).join(' · ');
    renderLocalModels($('#models-search').value);
    updateQuantFitCards();
  } catch {}
}
refreshModels();
$('#btn-refresh-models').addEventListener('click', refreshModels);
$('#models-search').addEventListener('input', e => renderLocalModels(e.target.value));

// Quantizer Studio & Smart VRAM Fit Estimator
function estimateInputBytes() {
  const inp = $('#q-input').value.trim();
  if (!inp) return 0;
  if (uploadedBytesByPath[inp]) return uploadedBytesByPath[inp];
  const found = localModelsCache.find(m => m.path === inp);
  return found ? (found.size_bytes || 0) : 0;
}
function updateQuantFitCards() {
  const inBytes = estimateInputBytes();
  const inp = $('#q-input').value.trim().toLowerCase();
  const looksBf16 = inp.includes('bf16') || inp.includes('f16') || (!inp.includes('q4') && !inp.includes('q3') && !inp.includes('q2') && !inp.includes('q8'));
  $$('#fmt-grid .fmt-card').forEach(card => {
    const fitEl = card.querySelector('.fmt-fit');
    if (!fitEl) return;
    if (!inBytes) { fitEl.innerHTML = ''; return; }
    const bpw = Number(card.dataset.bpw || 0);
    const estBytes = (bpw === 0) ? inBytes : (looksBf16 ? inBytes * (bpw / 16.0) : inBytes);
    fitEl.innerHTML = `<span class="mono tnum muted">Est. ~${fmtBytes(estBytes)}</span>${vramFitBadge(estBytes)}`;
  });
}

window.sendToQuant = function(p) {
  $('#q-input').value = p;
  if (p.toLowerCase().endsWith('.gguf')) {
    $$('.fmt-card').forEach(x => x.classList.toggle('selected', x.dataset.fmt === 'copy'));
    selectedFmt = 'copy';
  }
  autoFillOutput();
  updateQuantFitCards();
  switchView('quantize');
  toast('Loaded path into Quantizer Studio');
};

$$('.fmt-card').forEach(c => c.addEventListener('click', () => {
  $$('.fmt-card').forEach(x => x.classList.remove('selected'));
  c.classList.add('selected');
  selectedFmt = c.dataset.fmt;
  autoFillOutput();
}));
function autoFillOutput() {
  const inp = $('#q-input').value.trim();
  if (!inp) return;
  const base = inp.replace(/\/+$/, '').replace(/\.(gguf|safetensors)$/i, '');
  const tag = (selectedFmt === 'copy') ? 'preswizzled' : selectedFmt;
  $('#q-output').value = base + '-' + tag + '.safetensors';
}
$('#q-input').addEventListener('input', () => { autoFillOutput(); updateQuantFitCards(); });

// Hugging Face Hub
$$('.chip-btn[data-repo]').forEach(b => b.addEventListener('click', () => {
  $('#hf-repo').value = b.dataset.repo;
  $('#btn-hf-inspect').click();
}));

$('#btn-hf-inspect').addEventListener('click', async () => {
  const repo = $('#hf-repo').value.trim();
  if (!repo) { toast('Enter a Hugging Face repo ID first', true); return; }
  $('#hf-vram-summary').innerHTML = '';
  $('#hf-files-wrap').innerHTML = '<div class="muted" style="padding:14px 4px;">Querying Hugging Face Hub API...</div>';
  try {
    const res = await fetch('/api/hf/inspect', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ repo_id: repo, token: $('#hf-token').value.trim() })
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      $('#hf-files-wrap').innerHTML = `<div style="color:#ef4444; padding:10px 4px;">Error: ${esc(data.error || 'Failed to inspect repository')}</div>`;
      return;
    }
    const files = data.files || [];
    if (!files.length) {
      $('#hf-files-wrap').innerHTML = '<div class="muted" style="padding:14px 4px;">No .safetensors or .gguf files found in this repo.</div>';
      return;
    }
    const stShards = files.filter(f => f.filename.toLowerCase().endsWith('.safetensors'));
    const totalStBytes = stShards.reduce((a, f) => a + (f.size || 0), 0);
    if (stShards.length > 1 && totalStBytes > 0) {
      $('#hf-vram-summary').innerHTML = `<div class="spec-item" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <div class="k">Sharded SafeTensors Total (${stShards.length} files · ${fmtBytes(totalStBytes)})</div>
          <div class="v mono tnum" style="font-size:12px;">Est. ROCmFPX Quant Footprints: Q4_0_ROCMI4 ~${fmtBytes(totalStBytes * 0.27)} · Q3_T ~${fmtBytes(totalStBytes * 0.21)} · Q2_E8 ~${fmtBytes(totalStBytes * 0.15)}</div>
        </div>
        <div class="row" style="gap:6px;">
          <span class="muted" style="font-size:11px;">Q4 Fit:</span>${vramFitBadge(totalStBytes * 0.27)}
          <span class="muted" style="font-size:11px;">Q2 Fit:</span>${vramFitBadge(totalStBytes * 0.15)}
        </div>
      </div>`;
    }
    $('#hf-files-wrap').innerHTML = `<table>
      <thead><tr><th>Weight File</th><th>Size</th><th>VRAM Fit</th><th style="text-align:right;">Download</th></tr></thead>
      <tbody>${files.map(f => {
        const isSt = f.filename.toLowerCase().endsWith('.safetensors');
        return `<tr>
          <td><span class="mono">${esc(f.filename)}</span> <span class="badge ${isSt ? 'st' : 'gg'}" style="margin-left:6px;">${isSt ? 'SafeTensors' : 'GGUF'}</span></td>
          <td class="mono tnum">${f.size > 0 ? fmtBytes(f.size) : '—'}</td>
          <td>${vramFitBadge(f.size)}</td>
          <td style="text-align:right;"><button class="btn primary sm" onclick="startHfDownload('${jsEsc(repo)}','${jsEsc(f.filename)}')">Download</button></td>
        </tr>`;
      }).join('')}</tbody></table>`;
  } catch {
    $('#hf-files-wrap').innerHTML = `<div style="color:#ef4444;">Network error inspecting repo.</div>`;
  }
});

function attachHfJobStream(jobId, label) {
  activeHfJob = jobId;
  $('#hf-prog').classList.add('show');
  $('#hf-prog-title').textContent = 'Downloading ' + (label || jobId).split('/').pop();
  $('#hf-bar').className = 'bar-fill cyan';
  $('#hf-done-actions').style.display = 'none';
  const es = new EventSource('/api/jobs/' + jobId + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#hf-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#hf-prog-meta').textContent =
      `Progress: ${(j.pct||0).toFixed(1)}%  |  ${fmtBytes(j.bytes_done||0)} / ${fmtBytes(j.bytes_total||0)}  |  ${(j.mb_s||0).toFixed(1)} MB/s  |  ${j.status}` +
      (j.output_path ? `\nSaved to: ${j.output_path}` : '') +
      (j.error ? `\nError: ${j.error}` : '');
    if (j.status !== 'running') {
      es.close(); activeHfJob = null;
      if (j.status === 'done') {
        $('#hf-bar').className = 'bar-fill emerald';
        toast('Download complete');
        if (j.output_path) {
          const sp = jsEsc(j.output_path);
          $('#hf-done-actions').style.display = 'flex';
          $('#hf-done-actions').innerHTML =
            `<button class="btn primary sm" onclick="openLoadModal('${sp}')">Hot-Swap Load</button>` +
            `<button class="btn sm" onclick="sendToQuant('${sp}')">Send to Quantizer</button>`;
        }
        refreshModels();
      }
      pollJobs(false);
    }
  };
}

window.startHfDownload = async function(repo, filename) {
  const dest = $('#hf-dest').value.trim() || defaultModelDir;
  const res = await fetch('/api/hf/download', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ repo_id: repo, filename, dest_dir: dest, token: $('#hf-token').value.trim() })
  });
  const data = await res.json();
  if (!res.ok || !data.job_id) { toast(data.error || 'Download failed to start', true); return; }
  attachHfJobStream(data.job_id, filename);
  pollJobs(false);
};
$('#btn-hf-cancel').addEventListener('click', () => {
  if (activeHfJob) cancelJob(activeHfJob);
});

// Drag & Drop Upload + Quantizer
const dz = $('#dropzone');
const fp = $('#file-picker');
dz.addEventListener('click', () => fp.click());
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('over'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('over');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadModelFile(e.dataTransfer.files[0]);
});
fp.addEventListener('change', () => { if (fp.files[0]) uploadModelFile(fp.files[0]); });

function uploadModelFile(file) {
  $('#upload-prog').classList.add('show');
  $('#upload-title').textContent = `Uploading ${file.name} (${fmtBytes(file.size)})`;
  $('#upload-bar').className = 'bar-fill cyan';
  $('#upload-bar').style.width = '0%';
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload', true);
  xhr.setRequestHeader('Content-Type', 'application/octet-stream');
  xhr.setRequestHeader('X-Filename', file.name);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      const p = 100 * e.loaded / e.total;
      $('#upload-bar').style.width = p.toFixed(1) + '%';
      $('#upload-pct').textContent = p.toFixed(1) + '%';
    }
  };
  xhr.onload = () => {
    try {
      const data = JSON.parse(xhr.responseText);
      if (xhr.status === 200 && data.path) {
        uploadedBytesByPath[data.path] = data.bytes || file.size;
        $('#upload-title').textContent = 'Uploaded to ' + data.path;
        $('#upload-bar').className = 'bar-fill emerald';
        $('#q-input').value = data.path;
        autoFillOutput();
        updateQuantFitCards();
        toast('Upload complete');
      } else {
        $('#upload-title').textContent = 'Upload failed: ' + (data.error || xhr.statusText);
        toast(data.error || 'Upload failed', true);
      }
    } catch { toast('Upload failed', true); }
  };
  xhr.send(file);
}

function attachQuantJobStream(jobId, outPath) {
  activeQuantJob = jobId;
  $('#btn-start-quant').disabled = true;
  $('#btn-cancel-quant').style.display = 'inline-flex';
  $('#q-prog').classList.add('show');
  $('#q-bar').className = 'bar-fill';
  $('#q-prog-title').textContent = `Quantizing → ${(outPath || selectedFmt).split('/').pop()}`;
  $('#q-done-actions').style.display = 'none';
  const es = new EventSource('/api/jobs/' + jobId + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#q-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#q-prog-pct').textContent = (j.pct || 0).toFixed(1) + '%';
    $('#q-prog-meta').textContent =
      `Tensors: ${j.done||0}/${j.total||0}  |  ${fmtBytes(j.bytes_done||0)} / ${fmtBytes(j.bytes_total||0)}  |  ${(j.mb_s||0).toFixed(0)} MB/s\n` +
      `Status : ${j.detail || j.status}` +
      (j.status === 'done' ? `\n\nLaunch : rocmfpx-engine -m "${j.output_path}"` : '') +
      (j.error ? `\nError  : ${j.error}` : '');
    if (j.status !== 'running') {
      es.close(); activeQuantJob = null;
      $('#btn-start-quant').disabled = false;
      $('#btn-cancel-quant').style.display = 'none';
      if (j.status === 'done') {
        $('#q-bar').className = 'bar-fill emerald';
        $('#q-prog-title').textContent = 'Quantization Complete';
        toast('Quantization complete!');
        if (j.output_path) {
          const sp = jsEsc(j.output_path);
          $('#q-done-actions').style.display = 'flex';
          $('#q-done-actions').innerHTML =
            `<button class="btn primary sm" onclick="openLoadModal('${sp}')">Hot-Swap Load Output</button>` +
            `<button class="btn emerald sm" onclick="startQuickBench('${sp}')">Quick Bench Output</button>`;
        }
        refreshModels();
      } else {
        $('#q-prog-title').textContent = 'Job ' + j.status;
      }
      pollJobs(false);
    }
  };
}

$('#btn-start-quant').addEventListener('click', async () => {
  const input_path = $('#q-input').value.trim();
  const output_path = $('#q-output').value.trim();
  if (!input_path || !output_path) { toast('Specify both input and output paths', true); return; }
  const res = await fetch('/api/quantize', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      input_path, output_path,
      quant_type: selectedFmt,
      preswizzle: $('#q-preswiz').checked,
      hadamard: $('#q-hadamard').checked ? 256 : 0,
      lm_head_q4: $('#q-lmhead-q4').checked
    })
  });
  const data = await res.json();
  if (!res.ok || !data.job_id) { toast(data.error || 'Failed to launch quantizer', true); return; }
  attachQuantJobStream(data.job_id, output_path);
  pollJobs(false);
});
$('#btn-cancel-quant').addEventListener('click', () => {
  if (activeQuantJob) cancelJob(activeQuantJob);
});

// Lightweight Safe Single-Pass Syntax Highlighter (zero external deps, XSS-safe)
const HL_KW = new Set([
  'const','let','var','function','return','if','else','for','while','do','switch','case','break','continue',
  'class','struct','enum','namespace','template','typename','using','typedef','public','private','protected',
  'virtual','override','inline','static','constexpr','extern','auto','void','bool','true','false','nullptr',
  'null','undefined','def','import','from','as','pass','yield','async','await','try','except','finally','raise',
  'with','lambda','in','not','and','or','fn','pub','impl','trait','match','mut','ref','mod','crate','use','where',
  '__global__','__device__','__host__','__shared__','sizeof','new','delete','export','default','SELECT','FROM','WHERE'
]);
const HL_TY = new Set([
  'int','float','double','char','short','long','unsigned','signed','size_t','int8_t','int16_t','int32_t','int64_t',
  'uint8_t','uint16_t','uint32_t','uint64_t','half','__half','__hip_bfloat16','float4','int4','std','vector','string',
  'str','dict','list','tuple','set','None','True','False','String','Option','Result','Vec','usize','f32','f64','i32','u32'
]);
function highlightCode(src, lang) {
  const s = String(src || '');
  const l = String(lang || '').toLowerCase();
  const isHashCm = l === 'python' || l === 'py' || l === 'bash' || l === 'sh' || l === 'shell' || l === 'yaml' || l === 'toml';
  const re = isHashCm
    ? /(#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?\b|\b[A-Za-z_]\w*\b)/g
    : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?[fFuUlL]*\b|\b[A-Za-z_]\w*\b)/g;
  let out = '', last = 0, m;
  while ((m = re.exec(s)) !== null) {
    if (m.index > last) out += esc(s.slice(last, m.index));
    const tok = m[0];
    const ch = tok[0];
    if (ch === '/' || ch === '#') out += `<span class="hl-cm">${esc(tok)}</span>`;
    else if (ch === '"' || ch === "'" || ch === '`') out += `<span class="hl-str">${esc(tok)}</span>`;
    else if (ch >= '0' && ch <= '9') out += `<span class="hl-num">${esc(tok)}</span>`;
    else if (HL_KW.has(tok)) out += `<span class="hl-kw">${esc(tok)}</span>`;
    else if (HL_TY.has(tok)) out += `<span class="hl-ty">${esc(tok)}</span>`;
    else out += esc(tok);
    last = re.lastIndex;
  }
  if (last < s.length) out += esc(s.slice(last));
  return out;
}

// Safe Lightweight Markdown Renderer
function renderMarkdown(src) {
  const fences = [];
  let text = String(src || '').replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const id = fences.length;
    fences.push({ lang: lang || 'code', code: code.replace(/\n$/, '') });
    return `@@FENCE_${id}@@`;
  });
  const openIdx = text.indexOf('```');
  if (openIdx >= 0) {
    const tail = text.slice(openIdx + 3);
    const nl = tail.indexOf('\n');
    const lang = nl >= 0 ? tail.slice(0, nl).trim() : 'code';
    const code = nl >= 0 ? tail.slice(nl + 1) : '';
    const id = fences.length;
    fences.push({ lang: lang || 'code', code });
    text = text.slice(0, openIdx) + `@@FENCE_${id}@@`;
  }

  let html = esc(text);
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
  html = html.replace(/^(?:-|\*) (.+)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>[\s\S]*?<\/li>)(?=\s*(?!<li>))/g, '<ul>$1</ul>');
  html = html.split(/\n{2,}/).map(p => {
    const t = p.trim();
    if (!t || /^<(h[1-3]|ul|li)/.test(t) || /^@@FENCE_\d+@@$/.test(t)) return t;
    return '<p>' + t.replace(/\n/g, '<br>') + '</p>';
  }).join('\n');

  html = html.replace(/@@FENCE_(\d+)@@/g, (_, idx) => {
    const f = fences[Number(idx)];
    const b64 = btoa(unescape(encodeURIComponent(f.code)));
    return `<div class="code-block">
      <div class="code-hdr"><span>${esc(f.lang)}</span><button class="code-copy" onclick="copyB64('${b64}')">Copy</button></div>
      <pre><code>${highlightCode(f.code, f.lang)}</code></pre>
    </div>`;
  });
  return html;
}
window.copyB64 = function(b64) {
  copyText(decodeURIComponent(escape(atob(b64))), 'Copied to clipboard');
};

function renderToolCallsHtml(toolCalls) {
  if (!toolCalls || !toolCalls.length) return '';
  return '<div class="tc-wrap">' + toolCalls.map(tc => {
    const fn = tc.function?.name || tc.name || 'tool_call';
    let rawArgs = tc.function?.arguments || tc.arguments || '{}';
    let pretty = rawArgs;
    try { pretty = JSON.stringify(JSON.parse(rawArgs), null, 2); } catch {}
    const b64 = btoa(unescape(encodeURIComponent(pretty)));
    return `<div class="tc-card">
      <div class="tc-hdr">
        <span><span class="badge gg" style="margin-right:6px;">TOOL CALL</span><span class="mono">${esc(fn)}</span>${tc.id ? ` <span class="muted mono">(${esc(tc.id)})</span>` : ''}</span>
        <button class="code-copy" onclick="copyB64('${b64}')">Copy JSON</button>
      </div>
      <pre class="tc-pre">${highlightCode(pretty, 'json')}</pre>
    </div>`;
  }).join('') + '</div>';
}

// Multi-Chat Sessions Persistence
function loadChatSessions() {
  try {
    const raw = JSON.parse(localStorage.getItem(CHATS_KEY) || '[]');
    if (Array.isArray(raw) && raw.length) chatSessions = raw;
  } catch {}
  if (!chatSessions.length) {
    chatSessions = [{ id: 'c_' + Date.now(), title: 'New Chat', updated: Date.now(), messages: [] }];
  }
  activeSessionId = chatSessions[0].id;
  renderSessionsList();
  renderActiveSession();
}
function saveChatSessions() {
  try { localStorage.setItem(CHATS_KEY, JSON.stringify(chatSessions.slice(0, 30))); } catch {}
}
function getActiveSession() {
  let s = chatSessions.find(x => x.id === activeSessionId);
  if (!s) {
    s = { id: 'c_' + Date.now(), title: 'New Chat', updated: Date.now(), messages: [] };
    chatSessions.unshift(s);
    activeSessionId = s.id;
  }
  return s;
}
function renderSessionsList() {
  $('#chat-sess-list').innerHTML = chatSessions.map(s => {
    const active = s.id === activeSessionId;
    const cnt = (s.messages || []).length;
    return `<div class="sess-item ${active ? 'active' : ''}" onclick="selectSession('${jsEsc(s.id)}')">
      <div style="min-width:0; flex:1;">
        <div class="truncate">${esc(s.title || 'New Chat')}</div>
        <div class="sess-meta">${cnt} msg${cnt === 1 ? '' : 's'}</div>
      </div>
      <button class="sess-del" title="Delete chat" onclick="event.stopPropagation(); deleteSession('${jsEsc(s.id)}')">×</button>
    </div>`;
  }).join('');
  const cur = getActiveSession();
  $('#chat-sess-title').textContent = cur.title || 'New Chat';
}
window.selectSession = function(id) {
  if (chatAbort) chatAbort.abort();
  activeSessionId = id;
  renderSessionsList();
  renderActiveSession();
};
window.deleteSession = function(id) {
  if (chatAbort && activeSessionId === id) chatAbort.abort();
  chatSessions = chatSessions.filter(s => s.id !== id);
  if (!chatSessions.length) chatSessions.push({ id: 'c_' + Date.now(), title: 'New Chat', updated: Date.now(), messages: [] });
  if (activeSessionId === id) activeSessionId = chatSessions[0].id;
  saveChatSessions();
  renderSessionsList();
  renderActiveSession();
};
$('#btn-new-chat').addEventListener('click', () => {
  if (chatAbort) chatAbort.abort();
  const s = { id: 'c_' + Date.now(), title: 'New Chat', updated: Date.now(), messages: [] };
  chatSessions.unshift(s);
  activeSessionId = s.id;
  saveChatSessions();
  renderSessionsList();
  renderActiveSession();
  $('#chat-input').focus();
});
$('#btn-toggle-sess').addEventListener('click', () => $('#chat-sessions').classList.toggle('collapsed'));
$('#btn-export-chat').addEventListener('click', () => {
  const s = getActiveSession();
  const blob = new Blob([JSON.stringify(s, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (s.title || 'rocmfpx-chat').replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 40) + '.json';
  a.click();
  URL.revokeObjectURL(a.href);
  toast('Exported chat JSON');
});

function appendMsgDom(role, msg, msgIdx) {
  const emp = $('#chat-empty');
  if (emp) emp.style.display = 'none';
  const row = document.createElement('div');
  row.className = 'msg-row ' + (role === 'user' ? 'user' : 'asst');

  const rLbl = document.createElement('div');
  rLbl.className = 'msg-role';
  rLbl.textContent = role === 'user' ? 'You' : (latestStatus?.model_name || 'ROCmFPX Assistant');

  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';

  if (role === 'assistant' && msg.reasoning) {
    const det = document.createElement('details');
    det.className = 'think-details';
    const sum = document.createElement('summary');
    sum.innerHTML = `<span>Reasoning trace${msg.think_sec ? ' · ' + msg.think_sec + 's' : ''}</span><span class="muted" style="font-size:11px;">click to expand</span>`;
    const tb = document.createElement('div');
    tb.className = 'think-body';
    tb.textContent = msg.reasoning;
    det.appendChild(sum);
    det.appendChild(tb);
    bubble.appendChild(det);
  }

  const tcBox = document.createElement('div');
  if (role === 'assistant' && msg.tool_calls && msg.tool_calls.length) {
    tcBox.innerHTML = renderToolCallsHtml(msg.tool_calls);
  }
  bubble.appendChild(tcBox);

  const body = document.createElement('div');
  body.className = role === 'assistant' ? 'md-body' : '';
  if (role === 'assistant') body.innerHTML = msg.content ? renderMarkdown(msg.content) : '';
  else body.textContent = msg.content || '';
  bubble.appendChild(body);

  const meta = document.createElement('div');
  meta.className = 'msg-meta mono tnum';
  if (msg.meta) {
    const sp = document.createElement('span');
    sp.textContent = msg.meta;
    meta.appendChild(sp);
  }
  if (typeof msgIdx === 'number') {
    if (role === 'user') {
      const eb = document.createElement('button');
      eb.className = 'msg-act-btn';
      eb.textContent = 'Edit & Resend';
      eb.onclick = () => editAndResend(msgIdx);
      meta.appendChild(eb);
    } else {
      const cb = document.createElement('button');
      cb.className = 'msg-act-btn';
      cb.textContent = 'Copy';
      cb.onclick = () => copyText(msg.content || '', 'Copied reply');
      meta.appendChild(cb);
      const rb = document.createElement('button');
      rb.className = 'msg-act-btn';
      rb.textContent = 'Regenerate';
      rb.onclick = () => regenerateFrom(msgIdx);
      meta.appendChild(rb);
    }
  }

  row.appendChild(rLbl);
  row.appendChild(bubble);
  row.appendChild(meta);
  $('#chat-stream').appendChild(row);
  $('#chat-stream').scrollTop = $('#chat-stream').scrollHeight;
  return { row, bubble, body, tcBox, meta };
}

function renderActiveSession() {
  const s = getActiveSession();
  $$('#chat-stream .msg-row').forEach(n => n.remove());
  if (!s.messages || !s.messages.length) {
    if ($('#chat-empty')) $('#chat-empty').style.display = 'block';
    $('#chat-speed-pill').textContent = 'Ready';
    return;
  }
  if ($('#chat-empty')) $('#chat-empty').style.display = 'none';
  s.messages.forEach((m, i) => appendMsgDom(m.role, m, i));
}

function editAndResend(idx) {
  if (chatAbort) return;
  const s = getActiveSession();
  const m = s.messages[idx];
  if (!m || m.role !== 'user') return;
  chatInput.value = m.content || '';
  s.messages = s.messages.slice(0, idx);
  saveChatSessions();
  renderActiveSession();
  chatInput.focus();
}

function regenerateFrom(asstIdx) {
  if (chatAbort) return;
  const s = getActiveSession();
  const prevUserIdx = asstIdx - 1;
  if (prevUserIdx < 0 || s.messages[prevUserIdx].role !== 'user') return;
  const prompt = s.messages[prevUserIdx].content;
  s.messages = s.messages.slice(0, prevUserIdx);
  saveChatSessions();
  renderActiveSession();
  chatInput.value = prompt;
  sendChat();
}

// Chat Playground Controls
$('#p-temp').addEventListener('input', e => $('#p-temp-val').textContent = Number(e.target.value).toFixed(2));
$('#p-pres').addEventListener('input', e => $('#p-pres-val').textContent = Number(e.target.value).toFixed(2));
$('#p-max').addEventListener('input', e => $('#p-max-val').textContent = e.target.value);
$('#p-think').addEventListener('change', e => { $('#p-effort').disabled = !e.target.checked; });

const chatInput = $('#chat-input');
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(140, chatInput.scrollHeight) + 'px';
});
$$('.starter-chip').forEach(ch => ch.addEventListener('click', () => {
  chatInput.value = ch.dataset.prompt;
  sendChat();
}));

$('#chat-clear').addEventListener('click', () => {
  if (chatAbort) chatAbort.abort();
  const s = getActiveSession();
  s.messages = [];
  s.title = 'New Chat';
  saveChatSessions();
  renderSessionsList();
  renderActiveSession();
});
$('#chat-stop').addEventListener('click', () => { if (chatAbort) chatAbort.abort(); });

async function sendChat() {
  const txt = chatInput.value.trim();
  if (!txt || chatAbort) return;
  chatInput.value = '';
  chatInput.style.height = 'auto';

  const sess = getActiveSession();
  if (!sess.messages.length) {
    sess.title = txt.slice(0, 36) + (txt.length > 36 ? '…' : '');
  }
  sess.messages.push({ role: 'user', content: txt });
  sess.updated = Date.now();
  saveChatSessions();
  renderSessionsList();

  const reqMsgs = [];
  const sys = $('#p-sys').value.trim();
  if (sys) reqMsgs.push({ role: 'system', content: sys });
  sess.messages.forEach(m => reqMsgs.push({ role: m.role, content: m.content }));

  appendMsgDom('user', { content: txt }, sess.messages.length - 1);
  const el = appendMsgDom('assistant', { content: '' }, null);
  el.body.innerHTML = '<span class="muted">Thinking...</span>';

  let thinkDet = null, thinkBody = null, thinkSum = null, thinkT0 = 0, thinkTimer = null, thinkSec = '';
  let fullC = '', fullR = '', tokEst = 0, rChunks = 0, cChunks = 0;
  let usagePrompt = 0, usageComp = 0, usageCached = 0, timingsObj = null, finishReason = '';
  const tcMap = {};
  const maxTokReq = Number($('#p-max').value);
  const tempReq   = Number($('#p-temp').value);
  const presReq   = Number($('#p-pres').value);
  const thinkOn   = $('#p-think').checked;
  const effortReq = $('#p-effort').value;
  const t0 = performance.now();
  let tFirst = 0;

  chatAbort = new AbortController();
  $('#chat-send').disabled = true;
  $('#chat-stop').style.display = 'inline-flex';
  $('#chat-speed-pill').textContent = 'Streaming...';

  try {
    const reqBody = {
      model: latestStatus?.model_alias || 'rocmfpx',
      messages: reqMsgs,
      stream: true,
      stream_options: { include_usage: true },
      temperature: tempReq,
      presence_penalty: presReq,
      max_tokens: maxTokReq,
      chat_template_kwargs: { enable_thinking: thinkOn, reasoning_effort: effortReq }
    };
    if (tempReq > 0) {
      reqBody.top_p = thinkOn ? 0.95 : 0.80;
      reqBody.top_k = 20;
    }
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: chatAbort.signal,
      body: JSON.stringify(reqBody)
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          if (obj.usage) {
            if (obj.usage.prompt_tokens) usagePrompt = Number(obj.usage.prompt_tokens);
            if (obj.usage.completion_tokens) usageComp = Number(obj.usage.completion_tokens);
            if (obj.usage.prompt_tokens_details && obj.usage.prompt_tokens_details.cached_tokens) {
              usageCached = Number(obj.usage.prompt_tokens_details.cached_tokens);
            }
          }
          if (obj.timings) timingsObj = obj.timings;
          const ch0 = obj.choices && obj.choices[0];
          if (ch0 && ch0.finish_reason) finishReason = String(ch0.finish_reason);
          const d = ch0 && ch0.delta;
          if (d) {
            if (!tFirst && (d.content || d.reasoning_content || d.tool_calls)) tFirst = performance.now();
            if (d.reasoning_content) {
              fullR += d.reasoning_content; tokEst++; rChunks++;
              if (!thinkDet) {
                thinkT0 = performance.now();
                thinkDet = document.createElement('details');
                thinkDet.className = 'think-details';
                thinkDet.open = true;
                thinkSum = document.createElement('summary');
                thinkSum.textContent = 'Reasoning trace (0.0s)...';
                thinkBody = document.createElement('div');
                thinkBody.className = 'think-body';
                thinkDet.appendChild(thinkSum);
                thinkDet.appendChild(thinkBody);
                el.bubble.insertBefore(thinkDet, el.tcBox);
                thinkTimer = setInterval(() => {
                  if (thinkSum && thinkDet.open) {
                    thinkSec = ((performance.now() - thinkT0) / 1000).toFixed(1);
                    thinkSum.textContent = `Reasoning trace (${thinkSec}s · ${rChunks} chunks)...`;
                  }
                }, 120);
              }
              thinkBody.textContent = fullR;
              thinkBody.scrollTop = thinkBody.scrollHeight;
            }
            if (Array.isArray(d.tool_calls)) {
              d.tool_calls.forEach(tc => {
                const k = tc.index ?? 0;
                if (!tcMap[k]) tcMap[k] = { id: tc.id || '', type: tc.type || 'function', function: { name: '', arguments: '' } };
                if (tc.id) tcMap[k].id = tc.id;
                if (tc.function?.name) tcMap[k].function.name += tc.function.name;
                if (tc.function?.arguments) tcMap[k].function.arguments += tc.function.arguments;
              });
              el.tcBox.innerHTML = renderToolCallsHtml(Object.values(tcMap));
              tokEst++;
            }
            if (d.content) {
              if (thinkDet && thinkDet.open && fullC === '') {
                thinkDet.open = false;
                if (thinkTimer) { clearInterval(thinkTimer); thinkTimer = null; }
                thinkSec = ((performance.now() - thinkT0) / 1000).toFixed(1);
                thinkSum.innerHTML = `<span>Reasoning trace · ${thinkSec}s · ${rChunks} chunks</span><span class="muted" style="font-size:11px;">click to expand</span>`;
              }
              fullC += d.content; tokEst++; cChunks++;
              el.body.innerHTML = renderMarkdown(fullC);
            }
            const dtLive = Math.max(0.05, (performance.now() - (tFirst || t0)) / 1000);
            $('#chat-speed-pill').textContent = `${(tokEst / dtLive).toFixed(1)} tok/s · ${tokEst} chunks`;
            $('#chat-stream').scrollTop = $('#chat-stream').scrollHeight;
          }
        } catch {}
      }
    }
    if (!fullC && fullR && !Object.keys(tcMap).length) {
      if (finishReason === 'length') {
        el.body.innerHTML = `<div style="color:#d97706; font-size:12.5px; padding:8px 10px; border-radius:8px; background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.3);"><strong>Reached Max Tokens (${maxTokReq}) during reasoning.</strong> Raise Max Tokens, set Reasoning Effort to Low, or toggle Thinking Mode off.</div>`;
      } else if (finishReason === 'stop') {
        el.body.innerHTML = `<div style="color:#d97706; font-size:12.5px; padding:8px 10px; border-radius:8px; background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.3);"><strong>Early stop token emitted during reasoning.</strong> Try Low effort or Presence Penalty 1.2–1.5.</div>`;
      } else {
        el.body.innerHTML = '<span class="muted">(Stopped during reasoning)</span>';
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') {
      el.body.innerHTML = `<span style="color:#ef4444;">Request error: ${esc(e.message)}</span>`;
      toast('Chat request failed', true);
    } else if (!fullC && fullR) {
      el.body.innerHTML = '<span class="muted">(Stopped by user during reasoning)</span>';
    }
  } finally {
    if (thinkTimer) { clearInterval(thinkTimer); thinkTimer = null; }
    const dtTot = Math.max(0.05, (performance.now() - t0) / 1000);
    const dtGen = Math.max(0.05, (performance.now() - (tFirst || t0)) / 1000);
    const ttft  = tFirst ? ((tFirst - t0) / 1000).toFixed(2) + 's' : '—';
    const nTok  = usageComp > 0 ? usageComp : tokEst;
    const decTps = (timingsObj && timingsObj.decode_tok_s > 0) ? Number(timingsObj.decode_tok_s).toFixed(1) : (nTok > 0 ? (nTok / dtGen).toFixed(1) : '0.0');
    const ppTps  = (timingsObj && timingsObj.prefill_tok_s > 0) ? ` · PP ${Number(timingsObj.prefill_tok_s).toFixed(0)} tok/s` : '';
    const cacheTag = usageCached > 0 ? ` · ${usageCached}/${usagePrompt} cached` : '';
    if (thinkSum && thinkT0 > 0) {
      if (!thinkSec) thinkSec = ((performance.now() - thinkT0) / 1000).toFixed(1);
      thinkSum.innerHTML = `<span>Reasoning trace · ${thinkSec}s · ${rChunks} chunks</span><span class="muted" style="font-size:11px;">click to expand</span>`;
    }
    const metaStr = `${decTps} tok/s${ppTps} · ${nTok} tok · TTFT ${ttft}${cacheTag} · ${dtTot.toFixed(2)}s` + (finishReason ? ` · ${finishReason}` : '');
    const tcArr = Object.values(tcMap);
    const savedMsg = { role: 'assistant', content: fullC, reasoning: fullR, think_sec: thinkSec, tool_calls: tcArr, meta: metaStr };
    if (fullC || fullR || tcArr.length) {
      sess.messages.push(savedMsg);
      sess.updated = Date.now();
      saveChatSessions();
      renderSessionsList();
    }
    const savedIdx = sess.messages.length - 1;
    el.meta.innerHTML = `<span>${esc(metaStr)}</span>`;
    const cb = document.createElement('button');
    cb.className = 'msg-act-btn'; cb.textContent = 'Copy';
    cb.onclick = () => copyText(fullC || '', 'Copied reply');
    el.meta.appendChild(cb);
    const rb = document.createElement('button');
    rb.className = 'msg-act-btn'; rb.textContent = 'Regenerate';
    rb.onclick = () => regenerateFrom(savedIdx);
    el.meta.appendChild(rb);

    $('#chat-speed-pill').textContent = `${decTps} tok/s`;
    chatAbort = null;
    $('#chat-send').disabled = false;
    $('#chat-stop').style.display = 'none';
    pollStatus();
  }
}

$('#chat-send').addEventListener('click', sendChat);
chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});

// Live Concurrency Burst Test (C=4 / 16 / 32 parallel streaming requests!)
$('#btn-burst-close').addEventListener('click', () => $('#burst-result').classList.remove('show'));
$('#btn-burst-stop').addEventListener('click', () => { if (burstAbort) burstAbort.abort(); });
$('#btn-burst-run').addEventListener('click', async () => {
  if (burstAbort) return;
  const C = Number($('#burst-c').value) || 16;
  const maxTok = Number($('#burst-tok').value) || 64;
  burstAbort = new AbortController();
  $('#btn-burst-run').disabled = true;
  $('#btn-burst-stop').style.display = 'inline-flex';
  $('#burst-result').classList.add('show');
  $('#burst-text').textContent = `Running C=${C} concurrent streams (${maxTok} tok each)...`;

  const tStart = performance.now();
  let completed = 0, failed = 0, totalCompTok = 0;
  const ttfts = [], streamTps = [];
  const alias = latestStatus?.model_alias || 'rocmfpx';

  const runOne = async (idx) => {
    const t0 = performance.now();
    let tf = 0, toks = 0, uTok = 0;
    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: burstAbort.signal,
        body: JSON.stringify({
          model: alias,
          stream: true,
          stream_options: { include_usage: true },
          temperature: 0.0,
          max_tokens: maxTok,
          chat_template_kwargs: { enable_thinking: false },
          messages: [{ role: 'user', content: `Request #${idx + 1}: Count cleanly from 1 to 30 separated by commas.` }]
        })
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf('\n\n')) >= 0) {
          const ch = buf.slice(0, cut); buf = buf.slice(cut + 2);
          const line = ch.split('\n').find(l => l.startsWith('data: '));
          if (!line) continue;
          const p = line.slice(6).trim();
          if (p === '[DONE]') continue;
          try {
            const o = JSON.parse(p);
            if (o.usage && o.usage.completion_tokens) uTok = Number(o.usage.completion_tokens);
            const d = o.choices && o.choices[0] && o.choices[0].delta;
            if (d && (d.content || d.reasoning_content)) {
              if (!tf) tf = performance.now();
              toks++;
            }
          } catch {}
        }
      }
      const n = uTok > 0 ? uTok : toks;
      const dtGen = Math.max(0.05, (performance.now() - (tf || t0)) / 1000);
      totalCompTok += n;
      if (tf) ttfts.push(tf - t0);
      streamTps.push(n / dtGen);
      completed++;
    } catch {
      failed++;
    }
    const wall = Math.max(0.05, (performance.now() - tStart) / 1000);
    $('#burst-text').textContent = `Burst C=${C}: ${completed}/${C} done (${failed} err) · WallAgg ${(totalCompTok / wall).toFixed(1)} tok/s · ${wall.toFixed(1)}s`;
  };

  await Promise.all(Array.from({ length: C }, (_, i) => runOne(i)));
  const wallSec = Math.max(0.05, (performance.now() - tStart) / 1000);
  const aggTps = totalCompTok / wallSec;
  ttfts.sort((a, b) => a - b);
  streamTps.sort((a, b) => a - b);
  const pct = (arr, q) => arr.length ? arr[Math.min(arr.length - 1, Math.floor(arr.length * q))] : 0;
  $('#burst-text').textContent =
    `BURST C=${C} COMPLETE: ${completed}/${C} OK · WallAgg ${aggTps.toFixed(1)} tok/s (${totalCompTok} tok in ${wallSec.toFixed(2)}s) · ` +
    `Stream p50 ${pct(streamTps, 0.5).toFixed(1)} tok/s · TTFT p50 ${pct(ttfts, 0.5).toFixed(0)}ms / p95 ${pct(ttfts, 0.95).toFixed(0)}ms`;
  burstAbort = null;
  $('#btn-burst-run').disabled = false;
  $('#btn-burst-stop').style.display = 'none';
  pollStatus();
});

loadChatSessions();
</script>
</body>
</html>
)ROCMFPX_UI";

} // namespace rocmfpx
