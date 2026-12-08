import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

interface Sample {
  t: number;
  n: number;
}

const WINDOW_MS = 2000;
const UI_THROTTLE_MS = 100;

function formatSec(ms: number): string {
  const s = ms / 1000;
  return s < 10 ? `${s.toFixed(1)}s` : `${Math.round(s)}s`;
}

function isLocalLlamaModel(ctx: ExtensionContext): boolean {
  const m = ctx.model;
  if (!m) return false;
  const url = m.baseUrl ?? "";
  const prov = m.provider ?? "";
  return (
    m.api === "openai-completions" &&
    (url.includes("127.0.0.1") ||
      url.includes("localhost") ||
      prov.includes("llama") ||
      prov.includes("qwen4"))
  );
}

export default function tokenSpeedExtension(pi: ExtensionAPI) {
  let turnStartMs = 0;
  let firstTokenMs = 0;
  let estTokens = 0;
  let lastRenderMs = 0;
  let phase: "prefill" | "thinking" | "streaming" | "tool" | "idle" = "idle";
  let samples: Sample[] = [];
  let prefillTimer: ReturnType<typeof setInterval> | null = null;
  let localStream = false;

  const stopTimer = () => {
    if (prefillTimer !== null) {
      clearInterval(prefillTimer);
      prefillTimer = null;
    }
  };

  const computeLiveTps = (now: number): number => {
    const cutoff = now - WINDOW_MS;
    while (samples.length > 0 && samples[0].t < cutoff) {
      samples.shift();
    }
    const totalElapsedMs = now - firstTokenMs;
    if (totalElapsedMs < 50) return 0;

    // During the first 0.6s, use cumulative average to avoid initial burst spikes
    if (totalElapsedMs < 600 || samples.length < 2) {
      return estTokens / (totalElapsedMs / 1000);
    }

    let winToks = 0;
    for (let i = 1; i < samples.length; i++) {
      winToks += samples[i].n;
    }
    const spanMs = Math.max(100, now - samples[0].t);
    return winToks / (spanMs / 1000);
  };

  const renderLive = (ctx: ExtensionContext, now: number) => {
    if (!ctx.hasUI) return;
    const theme = ctx.ui.theme;

    if (phase === "prefill") {
      const wait = formatSec(now - turnStartMs);
      ctx.ui.setWorkingMessage(`Prefilling… ${wait}`);
      ctx.ui.setStatus("token-speed", theme.fg("dim", `prefill ${wait}`));
      return;
    }

    const tps = computeLiveTps(now);
    const tpsStr = tps > 0 ? `${tps.toFixed(1)} t/s` : "…";
    const ttftStr = firstTokenMs > 0 ? formatSec(firstTokenMs - turnStartMs) : "0.0s";
    const label =
      phase === "thinking" ? "Thinking" : phase === "tool" ? "Tool call" : "Streaming";

    ctx.ui.setWorkingMessage(`${label} · ${tpsStr} (${estTokens} tok · ttft ${ttftStr})`);
    ctx.ui.setStatus(
      "token-speed",
      `${theme.fg("accent", `⚡ ${tpsStr}`)} ${theme.fg("dim", `(${estTokens} tok)`)}`,
    );
  };

  const resetLive = (ctx?: ExtensionContext) => {
    stopTimer();
    phase = "idle";
    samples = [];
    if (ctx?.hasUI) {
      ctx.ui.setWorkingMessage();
    }
  };

  pi.on("turn_start", (_event, ctx) => {
    stopTimer();
    turnStartMs = performance.now();
    firstTokenMs = 0;
    estTokens = 0;
    lastRenderMs = 0;
    samples = [];
    phase = "prefill";
    localStream = isLocalLlamaModel(ctx);

    if (ctx.hasUI) {
      renderLive(ctx, turnStartMs);
      prefillTimer = setInterval(() => {
        if (phase === "prefill") {
          renderLive(ctx, performance.now());
        } else {
          stopTimer();
        }
      }, 200);
    }
  });

  pi.on("message_update", (event, ctx) => {
    if (!ctx.hasUI) return;
    const ev = event.assistantMessageEvent;
    if (!ev) return;

    const isDelta =
      ev.type === "text_delta" ||
      ev.type === "thinking_delta" ||
      ev.type === "toolcall_delta";
    if (!isDelta) return;

    const now = performance.now();
    if (firstTokenMs === 0) {
      firstTokenMs = now;
      stopTimer();
    }

    if (ev.type === "thinking_delta") {
      phase = "thinking";
    } else if (ev.type === "toolcall_delta") {
      phase = "tool";
    } else {
      phase = "streaming";
    }

    const delta = ev.delta ?? "";
    let tokInc: number;
    if (ev.partial?.usage?.output && ev.partial.usage.output > estTokens) {
      tokInc = ev.partial.usage.output - estTokens;
      estTokens = ev.partial.usage.output;
    } else if (localStream && ev.type !== "toolcall_delta") {
      // llama-server emits one SSE chunk per generated token
      tokInc = 1;
      estTokens += 1;
    } else {
      tokInc = Math.max(1, Math.round(delta.length / 4));
      estTokens += tokInc;
    }

    samples.push({ t: now, n: tokInc });

    if (now - lastRenderMs >= UI_THROTTLE_MS) {
      lastRenderMs = now;
      renderLive(ctx, now);
    }
  });

  pi.on("message_end", (event, ctx) => {
    if (event.message?.role !== "assistant") return;
    stopTimer();
    if (!ctx.hasUI) {
      phase = "idle";
      return;
    }

    const now = performance.now();
    const usage = (event.message as { usage?: { output?: number } }).usage;
    const exactTokens = usage?.output && usage.output > 0 ? usage.output : estTokens;

    if (firstTokenMs > 0 && exactTokens > 0) {
      const genSec = Math.max(0.01, (now - firstTokenMs) / 1000);
      const avgTps = exactTokens / genSec;
      const ttftStr = formatSec(firstTokenMs - turnStartMs);
      const theme = ctx.ui.theme;
      ctx.ui.setStatus(
        "token-speed",
        `${theme.fg("accent", `⚡ ${avgTps.toFixed(1)} t/s`)} ${theme.fg("dim", `· ${exactTokens} tok · ttft ${ttftStr}`)}`,
      );
    }

    phase = "idle";
    samples = [];
    ctx.ui.setWorkingMessage();
  });

  pi.on("tool_execution_start", (_event, ctx) => {
    resetLive(ctx);
  });

  pi.on("agent_end", (_event, ctx) => {
    resetLive(ctx);
  });

  pi.on("session_switch", (_event, ctx) => {
    resetLive(ctx);
    if (ctx.hasUI) {
      ctx.ui.setStatus("token-speed", undefined);
    }
  });

  pi.on("session_shutdown", () => {
    stopTimer();
  });
}
