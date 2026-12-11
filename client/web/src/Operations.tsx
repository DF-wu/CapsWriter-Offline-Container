import { useEffect, useState } from "react";
import { fetchOperations, fetchReadiness, safeErrorMessage } from "./api/capswriter";
import { downloadText } from "./lib/export";
import type { ApiSettings, OperationEvent, OperationsOverview, ReadinessResponse } from "./types";

export function useOperations(settings: ApiSettings, page: string, refresh: number) {
  const [data, setData] = useState<OperationsOverview | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [error, setError] = useState("");
  const { baseUrl, apiKey } = settings;
  useEffect(() => {
    setData(null);
    setReadiness(null);
    setError("");
  }, [baseUrl, apiKey]);

  useEffect(() => {
    if (page !== "overview" && page !== "logs") return;
    const controller = new AbortController();
    let timer: number | undefined;
    let busy = false;
    let failures = 0;
    const poll = async () => {
      if (document.hidden || busy) return;
      busy = true;
      try {
        const snapshot = await fetchOperations({ ...settings, baseUrl, apiKey }, controller.signal);
        if (controller.signal.aborted) return;
        setData(snapshot);
        setReadiness(snapshot.readiness);
        setError("");
        failures = 0;
      } catch (reason) {
        if (controller.signal.aborted) return;
        setError(safeErrorMessage(reason, apiKey));
        failures += 1;
        if (page === "overview") {
          try {
            const status = await fetchReadiness(settings, controller.signal);
            if (!controller.signal.aborted) setReadiness(status);
          } catch {
            if (!controller.signal.aborted) setReadiness(null);
          }
        }
      } finally {
        busy = false;
        if (!controller.signal.aborted && !document.hidden) {
          const delay = failures ? Math.min(30_000, 5_000 * 2 ** Math.min(3, failures - 1))
            : page === "logs" ? 2_000 : 5_000;
          timer = window.setTimeout(poll, delay);
        }
      }
    };
    const resume = () => {
      window.clearTimeout(timer);
      void poll();
    };
    void poll();
    document.addEventListener("visibilitychange", resume);
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener("visibilitychange", resume);
    };
  }, [baseUrl, apiKey, page, refresh]); // The request uses only the endpoint and key.
  return { data, readiness, error };
}

export function OperationsNotice({ error, openConnection }: { error: string; openConnection: () => void }) {
  const unauthorized = /^HTTP (401|403)/.test(error);
  let message = error || "正在讀取 Server 營運資料…";
  if (unauthorized) message = "輸入有效 API key 後即可查看營運資料。";
  if (/^HTTP 404/.test(error)) message = "此 Server 版本尚未提供營運資料。";
  if (/^HTTP 503/.test(error)) message = "請在 Server 啟用 API key，再重新連線。";
  return <div className="operations-notice">
    <p>{message}</p>
    {unauthorized && <button type="button" onClick={openConnection}>輸入金鑰</button>}
  </div>;
}

export function Metrics({ data }: { data: OperationsOverview }) {
  const [minutes, setMinutes] = useState(15);
  const [metric, setMetric] = useState<"requests" | "latency">("requests");
  const samples = data.metrics.slice(-minutes);
  const values = samples.map((sample) => metric === "latency" ? sample.mean_ms : sample.succeeded + sample.failed);
  const max = Math.max(1, ...values.map((value) => value ?? 0));
  const completed = data.totals.succeeded + data.totals.failed;
  const failureRate = completed ? `${(100 * data.totals.failed / completed).toFixed(1)}%` : "—";
  const chartWidth = 750;
  const chartHeight = 140;
  const positions = values.map((value, index) => value === null ? null : [
    12 + (chartWidth - 24) * index / Math.max(1, values.length - 1),
    chartHeight - 10 - (chartHeight - 20) * value / max,
  ]);
  return <>
    <dl className="metric-grid">
      <div><dt>已完成轉錄</dt><dd>{data.totals.succeeded}</dd></div>
      <div><dt>HTTP 錯誤率</dt><dd>{failureRate}</dd></div>
      <div><dt>正在處理</dt><dd>{data.admission.active}<small> / {data.admission.max_active}</small></dd></div>
      <div><dt>排隊中</dt><dd>{data.admission.waiting}<small> / {data.admission.max_pending}</small></dd></div>
    </dl>
    <section className="panel trend-panel" aria-labelledby="trend-title">
      <div className="panel-heading split">
        <h2 id="trend-title">HTTP 轉錄趨勢</h2>
        <div className="toolbar">
          <select aria-label="趨勢指標" value={metric} onChange={(event) => setMetric(event.target.value as typeof metric)}>
            <option value="requests">請求數／分鐘</option>
            <option value="latency">平均端到端延遲（ms）</option>
          </select>
          <select aria-label="趨勢區間" value={minutes} onChange={(event) => setMinutes(Number(event.target.value))}>
            <option value={5}>5 分鐘</option><option value={15}>15 分鐘</option><option value={60}>60 分鐘</option>
          </select>
        </div>
      </div>
      {values.every((value) => !value) ? <p className="empty">這段期間尚無可繪製的轉錄資料。</p> :
        <svg viewBox={`0 0 ${chartWidth} ${chartHeight}`} className="trend-plot" role="img"
          aria-label={metric === "latency" ? "平均端到端延遲趨勢" : "每分鐘 HTTP 轉錄請求趨勢"}>
          {[10, 50, 90, 130].map((y) => <line key={y} x1="12" x2={chartWidth - 12} y1={y} y2={y} className="trend-grid" />)}
          {positions.map((point, index) => {
            if (!point) return null;
            const previous = positions[index - 1];
            return <g key={samples[index].start}>
              {previous && <line x1={previous[0]} y1={previous[1]} x2={point[0]} y2={point[1]} className="trend-line" />}
              <circle cx={point[0]} cy={point[1]} r="3" className="trend-point">
                <title>{new Date(samples[index].start * 1000).toLocaleTimeString()} · {values[index]}</title>
              </circle>
            </g>;
          })}
        </svg>}
      <details className="data-table"><summary>顯示資料表</summary>
        <table><thead><tr><th>時間</th><th>成功</th><th>失敗</th><th>平均延遲</th></tr></thead>
          <tbody>{samples.map((sample) => <tr key={sample.start}>
            <td>{new Date(sample.start * 1000).toLocaleTimeString()}</td>
            <td>{sample.succeeded}</td><td>{sample.failed}</td><td>{sample.mean_ms === null ? "—" : `${sample.mean_ms} ms`}</td>
          </tr>)}</tbody>
        </table>
      </details>
      <p className="settings-help">每分鐘彙整，最多 60 分鐘。統計自 HTTP 服務啟動起計算。</p>
    </section>
  </>;
}

const EVENT_NAMES: Record<string, string> = {
  http_started: "HTTP 服務啟動",
  ready: "就緒檢查通過",
  degraded: "就緒檢查降級",
  request_failed: "轉錄請求失敗",
  settings_saved: "Server 設定已儲存",
};

function eventText(event: OperationEvent): string {
  const label = EVENT_NAMES[event.code] ?? event.code;
  return event.status === null ? label : `${label}（HTTP ${event.status}）`;
}

export function OperationsLog({ events }: { events: OperationEvent[] }) {
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [frozen, setFrozen] = useState<OperationEvent[] | null>(null);
  const [notice, setNotice] = useState("");
  const visible = (frozen ?? events).filter((event) =>
    (filter === "all" || event.level === filter) &&
    `${event.level} ${event.source} ${eventText(event)}`.toLowerCase().includes(query.toLowerCase()));
  const logText = visible.map((event) =>
    `${new Date(event.time * 1000).toISOString()} ${event.level.toUpperCase()} ${event.source} ${eventText(event)}`).join("\n");
  return <section className="panel operations-log" aria-label="營運事件">
    <div className="log-controls toolbar">
      <select aria-label="事件等級" value={filter} onChange={(event) => setFilter(event.target.value)}>
        <option value="all">所有等級</option><option value="info">INFO</option>
        <option value="warning">WARN</option><option value="error">ERROR</option>
      </select>
      <input type="search" aria-label="搜尋事件" placeholder="搜尋事件" value={query}
        onChange={(event) => setQuery(event.target.value)} />
      <button onClick={() => setFrozen(frozen ? null : events)}>{frozen ? "繼續更新" : "暫停更新"}</button>
      <button disabled={!visible.length} onClick={async () => {
        try {
          await navigator.clipboard.writeText(logText);
          setNotice("已複製可見事件");
        } catch {
          setNotice("無法複製，可下載事件記錄");
        }
      }}>複製</button>
      <button disabled={!visible.length} onClick={() => downloadText("capswriter-events.txt", logText)}>下載</button>
    </div>
    <div className="log-body" role="log" aria-live="off">
      {visible.length ? visible.map((event, index) => <div className={`log-row ${event.level}`} key={`${event.time}-${index}`}>
        <time dateTime={new Date(event.time * 1000).toISOString()}>{new Date(event.time * 1000).toLocaleTimeString()}</time>
        <b>{event.level.toUpperCase()}</b><span>{event.source}</span><span>{eventText(event)}</span>
      </div>) : <p className="empty">沒有符合條件的事件。</p>}
    </div>
    <p className="settings-help" aria-live="polite">{frozen ? "已暫停更新 · " : ""}顯示 {visible.length} 筆，Server 保留最近 100 筆。 {notice}</p>
  </section>;
}
