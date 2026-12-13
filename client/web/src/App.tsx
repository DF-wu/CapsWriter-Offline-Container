import { type ChangeEvent, type DragEvent, useEffect, useRef, useState } from "react";
import { CRISPASR_MODEL } from "./types";
import {
  Activity,
  ChartNoAxesCombined,
  List,
  SlidersHorizontal,
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  FileAudio,
  Mic,
  Pause,
  Play,
  RefreshCw,
  Settings2,
  Square,
  Trash2,
  Upload,
  Volume2,
  XCircle,
} from "lucide-react";
import {
  fetchHealth,
  fetchModels,
  fetchReadiness,
  safeErrorMessage,
  transcribeAudio,
} from "./api/capswriter";
import {
  chooseRecorderMimeType,
  extensionForMimeType,
  fileToBrowserAudio,
  formatDuration,
  revokeAudio,
  type BrowserAudio,
} from "./lib/audio";
import { downloadText, extensionForFormat, serialiseResult, timestampSlug } from "./lib/export";
import {
  DEFAULT_SETTINGS,
  WEB_SETTING_LIMITS,
  addHistory,
  clearHistory,
  loadHistory,
  loadSettings,
  saveSettings,
} from "./lib/storage";
import { loadVoices, speakText } from "./lib/speech";
import type { ApiSettings, HealthResponse, ReadinessResponse, ResponseFormat, TranscriptRecord, TranscriptionResult } from "./types";

import { Metrics, OperationsLog, OperationsNotice, useOperations } from "./Operations";
import ServerSettings, { type ServerSettingsHandle } from "./ServerSettings";

type StatusKind = "idle" | "working" | "ok" | "degraded" | "error";
const PAGES = [
  { id: "overview", name: "總覽", icon: ChartNoAxesCombined },
  { id: "test", name: "測試", icon: Mic },
  { id: "logs", name: "日誌", icon: List },
  { id: "settings", name: "設定", icon: SlidersHorizontal },
] as const;
type Page = typeof PAGES[number]["id"];

function currentPage(): Page {
  const hash = window.location.hash.slice(1);
  if (hash.startsWith("server-setting-")) return "settings";
  return PAGES.find((page) => page.id === hash)?.id ?? "overview";
}

type SpeechState = "idle" | "speaking" | "paused";
type RecordingState = "idle" | "starting" | "recording" | "stopping";

const BYTES_PER_UPLOAD_MB = 1024 * 1024;

function iconStatus(kind: StatusKind) {
  if (kind === "ok") return <CheckCircle2 size={18} aria-hidden="true" />;
  if (kind === "degraded") return <AlertTriangle size={18} aria-hidden="true" />;
  if (kind === "error") return <XCircle size={18} aria-hidden="true" />;
  if (kind === "working") return <RefreshCw size={18} aria-hidden="true" className="spin" />;
  return <Activity size={18} aria-hidden="true" />;
}

function readinessValue(value: boolean | undefined): string {
  if (value === true) return "ok";
  if (value === false) return "fail";
  return "-";
}

function readinessClass(value: boolean | undefined): string {
  if (value === true) return "meta-state ok";
  if (value === false) return "meta-state degraded";
  return "meta-state";
}

function diagnosticError(label: string, reason: unknown, apiKey: string): string {
  return `${label}: ${safeErrorMessage(reason, apiKey, "failed")}`;
}

function readinessUploadLimit(
  readiness: ReadinessResponse | null,
): { maxBytes: number; maxMb: number } | null {
  const maxMb = readiness?.config?.max_upload_mb;
  if (typeof maxMb !== "number" || !Number.isFinite(maxMb) || maxMb <= 0) return null;
  return {
    maxBytes: maxMb * BYTES_PER_UPLOAD_MB,
    maxMb,
  };
}

function uploadLimitMessage(maxMb: number): string {
  const displayMb = Number.isInteger(maxMb)
    ? String(maxMb)
    : maxMb.toFixed(2).replace(/\.?0+$/, "");
  return `音訊超過 server 上限 ${displayMb} MB，請選擇較小檔案`;
}

function makeRecord(
  result: TranscriptionResult,
  audio: BrowserAudio,
): TranscriptRecord {
  return {
    id: crypto.randomUUID?.() ?? `${Date.now()}`,
    createdAt: new Date().toISOString(),
    sourceName: audio.name,
    durationSeconds: audio.durationSeconds,
    format: result.format,
    text: result.text,
    raw: result.raw,
  };
}

export default function App() {
  const [page, setPage] = useState<Page>(currentPage);
  const [refreshId, setRefreshId] = useState(0);
  const connectionRef = useRef<HTMLDialogElement>(null);
  const connectionButtonRef = useRef<HTMLButtonElement>(null);
  const [settings, setSettings] = useState<ApiSettings>(() => loadSettings());
  const [statusKind, setStatusKind] = useState<StatusKind>("idle");
  const [statusText, setStatusText] = useState("未連線");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [connectionOpen, setConnectionOpen] = useState(false);
  const { data: operations, readiness: polledReadiness, error: operationsError } =
    useOperations(settings, connectionOpen ? "" : page, refreshId);
  const [models, setModels] = useState<string[]>([]);
  const [currentAudio, setCurrentAudio] = useState<BrowserAudio | null>(null);
  const [transcript, setTranscript] = useState<TranscriptionResult | null>(null);
  const [editedText, setEditedText] = useState<string | null>(null);
  const editorText = editedText ?? transcript?.text ?? null;
  const [history, setHistory] = useState<TranscriptRecord[]>(() => loadHistory());
  const [recordingState, setRecordingState] = useState<RecordingState>("idle");
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [isDragging, setIsDragging] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [ttsText, setTtsText] = useState("");
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [voiceURI, setVoiceURI] = useState("");
  const [rate, setRate] = useState(1);
  const [pitch, setPitch] = useState(1);
  const [speechState, setSpeechState] = useState<SpeechState>("idle");
  const ttsAvailable = voices.length > 0;

  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const recordingBusyRef = useRef(false);
  const recordingRunRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const diagnosticAbortRef = useRef<AbortController | null>(null);
  const currentAudioRef = useRef<BrowserAudio | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const dragDepthRef = useRef(0);
  const transcriptionRunRef = useRef(0);
  const diagnosticRunRef = useRef(0);
  const mountedRef = useRef(true);
  const serverSettingsRef = useRef<ServerSettingsHandle>(null);

  useEffect(() => saveSettings(settings), [settings]);
  useEffect(() => {
    const update = () => setPage(currentPage());
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  function navigate(next: Page) {
    setPage(next);
    if (window.location.hash !== "#" + next) window.history.replaceState(null, "", "#" + next);
  }

  function openConnection() {
    const dialog = connectionRef.current;
    if (dialog && !dialog.open) {
      dialog.showModal();
      setConnectionOpen(true);
    }
  }

  useEffect(() => {
    currentAudioRef.current = currentAudio;
  }, [currentAudio]);

  useEffect(() => {
    let active = true;
    loadVoices().then((items) => {
      if (!active) return;
      setVoices(items);
      setVoiceURI((current) => current || items[0]?.voiceURI || "");
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      recordingRunRef.current += 1;
      recordingBusyRef.current = false;
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      const recorder = recorderRef.current;
      if (recorder) {
        recorder.ondataavailable = null;
        recorder.onstop = null;
        if (recorder.state !== "inactive") {
          recorder.stop();
        }
      }
      recorderRef.current = null;
      revokeAudio(currentAudioRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      abortRef.current?.abort();
      diagnosticAbortRef.current?.abort();
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const updateSettings = <K extends keyof ApiSettings>(key: K, value: ApiSettings[K]) => {
    setSettings((current) => ({ ...current, [key]: value }));
  };

  const updateConnectionSetting = (key: "baseUrl" | "apiKey", value: string) => {
    if (settings[key] === value || serverSettingsRef.current?.confirmEndpointChange() === false) return;
    diagnosticAbortRef.current?.abort();
    diagnosticRunRef.current += 1;
    setHealth(null);
    setReadiness(null);
    setModels([]);
    setStatusKind("idle");
    setStatusText("連線已更新");
    setSettings((current) => key === "baseUrl" ? { ...current, baseUrl: value, apiKey: "" }
      : { ...current, apiKey: value });
  };

  const setAudio = (audio: BrowserAudio | null) => {
    transcriptionRunRef.current += 1;
    setCurrentAudio((previous) => {
      revokeAudio(previous);
      return audio;
    });
    setTranscript(null);
    setEditedText(null);
    setStatusKind(audio ? "ok" : "idle");
    setStatusText(audio ? `已載入 ${audio.name}` : "未載入音訊");
  };

  const checkServer = async () => {
    diagnosticAbortRef.current?.abort();
    const aborter = new AbortController();
    diagnosticAbortRef.current = aborter;
    const runId = diagnosticRunRef.current + 1;
    diagnosticRunRef.current = runId;
    setStatusKind("working");
    setStatusText("檢查服務");
    const [healthResult, readinessResult, modelsResult] = await Promise.allSettled([
      fetchHealth(settings, aborter.signal),
      fetchReadiness(settings, aborter.signal),
      fetchModels(settings, aborter.signal),
    ]);
    if (!mountedRef.current || runId !== diagnosticRunRef.current || aborter.signal.aborted) return;

    const failures: string[] = [];
    const nextHealth = healthResult.status === "fulfilled" ? healthResult.value : null;
    const nextReadiness = readinessResult.status === "fulfilled" ? readinessResult.value : null;

    if (healthResult.status === "fulfilled") {
      setHealth(healthResult.value);
    } else {
      setHealth(null);
      failures.push(diagnosticError("Health", healthResult.reason, settings.apiKey));
    }

    if (readinessResult.status === "fulfilled") {
      setReadiness(readinessResult.value);
    } else {
      setReadiness(null);
      failures.push(diagnosticError("Ready", readinessResult.reason, settings.apiKey));
    }

    if (modelsResult.status === "fulfilled") {
      setModels(modelsResult.value.data.map((item) => item.id));
    } else {
      setModels([]);
      failures.push(diagnosticError("Models", modelsResult.reason, settings.apiKey));
    }

    if (failures.length > 0) {
      const hasPartialDiagnostics = Boolean(nextHealth || nextReadiness);
      setStatusKind(hasPartialDiagnostics ? "degraded" : "error");
      setStatusText(`服務檢查部分失敗：${failures[0]}`);
    } else if (nextReadiness?.status === "ok") {
      setStatusKind("ok");
      setStatusText(`服務正常：${nextHealth?.model ?? "unknown"} v${nextHealth?.version ?? "unknown"}`);
    } else if (nextReadiness) {
      setStatusKind("degraded");
      setStatusText(`服務降級：${nextReadiness.status}`);
    } else {
      setStatusKind("error");
      setStatusText("服務檢查失敗");
    }
    if (runId === diagnosticRunRef.current) {
      diagnosticAbortRef.current = null;
    }
  };

  const startRecording = async () => {
    if (recordingBusyRef.current || abortRef.current) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatusKind("error");
      setStatusText("此瀏覽器不支援麥克風錄音");
      return;
    }
    recordingBusyRef.current = true;
    const runId = recordingRunRef.current + 1;
    recordingRunRef.current = runId;
    setRecordingState("starting");
    setStatusKind("working");
    setStatusText("準備麥克風");
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      if (!mountedRef.current || runId !== recordingRunRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      const mimeType = chooseRecorderMimeType();
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      const recordingStream = stream;
      const recordingChunks: Blob[] = [];
      const startedAt = Date.now();
      streamRef.current = stream;
      recorderRef.current = recorder;

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          recordingChunks.push(event.data);
        }
      };
      recorder.onstop = () => {
        recordingStream.getTracks().forEach((track) => track.stop());
        if (streamRef.current === recordingStream) {
          streamRef.current = null;
        }
        if (
          !mountedRef.current ||
          runId !== recordingRunRef.current ||
          recorderRef.current !== recorder
        ) {
          return;
        }
        recorderRef.current = null;
        recordingBusyRef.current = false;
        if (timerRef.current !== null) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        const finalMimeType = recorder.mimeType || mimeType || "audio/webm";
        const blob = new Blob(recordingChunks, { type: finalMimeType });
        const durationSeconds = Math.max(0, (Date.now() - startedAt) / 1000);
        const ext = extensionForMimeType(finalMimeType);
        setRecordingState("idle");
        setAudio({
          blob,
          name: `recording-${timestampSlug()}.${ext}`,
          objectUrl: URL.createObjectURL(blob),
          durationSeconds,
        });
        setRecordingSeconds(Math.round(durationSeconds));
      };

      recorder.start(250);
      setRecordingState("recording");
      setRecordingSeconds(0);
      setStatusKind("working");
      setStatusText("錄音中");
      timerRef.current = window.setInterval(() => {
        setRecordingSeconds(Math.floor((Date.now() - startedAt) / 1000));
      }, 250);
    } catch (error) {
      if (!mountedRef.current || runId !== recordingRunRef.current) {
        if (stream) {
          stream.getTracks().forEach((track) => track.stop());
        }
        if (streamRef.current === stream) {
          streamRef.current = null;
        }
        return;
      }
      recordingBusyRef.current = false;
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      recorderRef.current = null;
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
      if (streamRef.current === stream) {
        streamRef.current = null;
      }
      setRecordingState("idle");
      setStatusKind("error");
      setStatusText(safeErrorMessage(error, settings.apiKey, "無法啟動錄音"));
    }
  };

  const stopRecording = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      setRecordingState("stopping");
      setStatusKind("working");
      setStatusText("停止錄音中");
      try {
        recorder.stop();
      } catch (error) {
        recordingRunRef.current += 1;
        recordingBusyRef.current = false;
        recorderRef.current = null;
        streamRef.current?.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        setRecordingState("idle");
        setStatusKind("error");
        setStatusText(safeErrorMessage(error, settings.apiKey, "無法停止錄音"));
      }
    }
  };

  const handleFile = (file: File | null) => {
    if (!file) return;
    if (recordingBusyRef.current) {
      setStatusKind("working");
      setStatusText("請先停止錄音再更換音訊");
      return;
    }
    if (isTranscribing) {
      setStatusKind("working");
      setStatusText("轉錄中，請先取消再更換音訊");
      return;
    }
    if (!file.type.startsWith("audio/") && !file.name.match(/\.(wav|mp3|m4a|flac|ogg|webm)$/i)) {
      setStatusKind("error");
      setStatusText("請選擇音訊檔");
      return;
    }
    const uploadLimit = readinessUploadLimit(polledReadiness ?? readiness);
    if (uploadLimit && file.size > uploadLimit.maxBytes) {
      setStatusKind("error");
      setStatusText(uploadLimitMessage(uploadLimit.maxMb));
      return;
    }
    setAudio(fileToBrowserAudio(file));
  };

  const handleFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const files = event.currentTarget.files;
    handleFile(files?.item?.(0) ?? files?.[0] ?? null);
    event.currentTarget.value = "";
  };

  const handleAudioDragEnter = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    if (isTranscribing) return;
    dragDepthRef.current += 1;
    setIsDragging(true);
  };

  const handleAudioDragLeave = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    if (isTranscribing) return;
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDragging(false);
    }
  };

  const handleAudioDrop = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    dragDepthRef.current = 0;
    setIsDragging(false);
    if (isTranscribing) return;
    handleFile(event.dataTransfer.files.item(0));
  };

  const runTranscription = async () => {
    if (recordingBusyRef.current) {
      setStatusKind("working");
      setStatusText("請先停止錄音再轉錄");
      return;
    }
    if (!currentAudio) {
      setStatusKind("error");
      setStatusText("未載入音訊");
      return;
    }
    const uploadLimit = readinessUploadLimit(polledReadiness ?? readiness);
    if (uploadLimit && currentAudio.blob.size > uploadLimit.maxBytes) {
      setStatusKind("error");
      setStatusText(uploadLimitMessage(uploadLimit.maxMb));
      return;
    }
    abortRef.current?.abort();
    const aborter = new AbortController();
    abortRef.current = aborter;
    const runId = transcriptionRunRef.current + 1;
    transcriptionRunRef.current = runId;
    const audio = currentAudio;
    setIsTranscribing(true);
    setStatusKind("working");
    setStatusText("轉錄中");
    try {
      const result = await transcribeAudio(
        audio.blob,
        audio.name,
        settings,
        aborter.signal,
      );
      if (!mountedRef.current || runId !== transcriptionRunRef.current) return;
      setTranscript(result);
      setEditedText(null);
      setTtsText(result.text);
      const next = addHistory(makeRecord(result, audio));
      setHistory(next.history);
      setStatusKind(next.saved ? "ok" : "degraded");
      setStatusText(next.saved ? `完成：${result.text.length} 字` : "轉錄完成，未儲存至歷史，請先下載");
    } catch (error) {
      if (!mountedRef.current || runId !== transcriptionRunRef.current) return;
      if (error instanceof DOMException && error.name === "AbortError") {
        setStatusKind("idle");
        setStatusText("已取消");
      } else {
        setStatusKind("error");
        setStatusText(safeErrorMessage(error, settings.apiKey, "轉錄失敗"));
      }
    } finally {
      if (mountedRef.current && runId === transcriptionRunRef.current) {
        abortRef.current = null;
        setIsTranscribing(false);
      }
    }
  };

  const cancelTranscription = () => {
    transcriptionRunRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setIsTranscribing(false);
    setStatusKind("idle");
    setStatusText("已取消");
  };

  const copyTranscript = async () => {
    if (editorText === null) return;
    if (!navigator.clipboard?.writeText) {
      setStatusKind("error");
      setStatusText("此瀏覽器不支援剪貼簿");
      return;
    }
    try {
      await navigator.clipboard.writeText(editorText);
      if (!mountedRef.current) return;
      setStatusKind("ok");
      setStatusText("已複製");
    } catch (error) {
      if (!mountedRef.current) return;
      setStatusKind("error");
      setStatusText(safeErrorMessage(error, settings.apiKey, "複製失敗"));
    }
  };

  const downloadTranscript = () => {
    if (!transcript) return;
    const extension = extensionForFormat(transcript.format);
    downloadText(`capswriter-${timestampSlug()}.${extension}`, serialiseResult(transcript));
  };

  const useHistoryRecord = (record: TranscriptRecord) => {
    setEditedText(null);
    setTranscript({
      text: record.text,
      format: record.format,
      raw: record.raw,
      contentType: "",
    });
    setTtsText(record.text);
    setStatusKind("ok");
    setStatusText(`已載入歷史：${record.sourceName}`);
  };

  const clearAllHistory = () => {
    if (
      !window.confirm(
        `清除全部 ${history.length} 筆轉錄歷史？此動作無法復原。`,
      )
    ) {
      return;
    }
    if (!clearHistory()) {
      setStatusKind("error");
      setStatusText("無法清除瀏覽器歷史");
      return;
    }
    setHistory([]);
    setStatusKind("ok");
    setStatusText("歷史已清除");
  };

  const startSpeech = () => {
    speakText({
      text: ttsText,
      voiceURI,
      rate,
      pitch,
      onEnd: () => {
        if (!mountedRef.current) return;
        setSpeechState("idle");
      },
      onError: (message) => {
        if (!mountedRef.current) return;
        setSpeechState("idle");
        setStatusKind("error");
        setStatusText(safeErrorMessage(message, settings.apiKey, "語音播放失敗"));
      },
    });
    setSpeechState("speaking");
  };

  const pauseSpeech = () => {
    window.speechSynthesis.pause();
    setSpeechState("paused");
  };

  const resumeSpeech = () => {
    window.speechSynthesis.resume();
    setSpeechState("speaking");
  };

  const stopSpeech = () => {
    window.speechSynthesis.cancel();
    setSpeechState("idle");
  };

  const displayReadiness = polledReadiness ?? readiness;
  const nativeMode = settings.model === CRISPASR_MODEL;
  const nativeAvailable = displayReadiness?.config.crispasr_native === true || models.includes(CRISPASR_MODEL);
  const speakerSegments = transcript?.format === "diarized_json" && typeof transcript.raw === "object" &&
    "segments" in transcript.raw ? transcript.raw.segments ?? [] : [];
  const displayHealth = health ?? displayReadiness;
  const unauthorized = /^HTTP (401|403)/.test(operationsError);
  const serviceKind = unauthorized || displayReadiness?.status === "degraded" ? "degraded"
    : displayReadiness?.status === "ok" ? "ok" : statusKind === "working" ? "working" : "idle";
  const serviceStatus = unauthorized ? "需要金鑰" : displayReadiness?.status === "ok" ? "就緒"
    : displayReadiness ? "部分可用" : "未連線";
  const canRecord = typeof navigator.mediaDevices?.getUserMedia === "function" && typeof MediaRecorder !== "undefined";

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#overview" onClick={(event) => { event.preventDefault(); navigate("overview"); }}>
          <Activity size={22} aria-hidden="true" />
          <span>CapsWriter <b>Server</b></span>
        </a>
        <div className={`status-pill ${serviceKind}`}>
          {iconStatus(serviceKind)}<span>{serviceStatus}</span>
        </div>
        <button ref={connectionButtonRef} type="button" className="connection-toggle" onClick={openConnection}>
          <Settings2 size={18} aria-hidden="true" /> 連線
        </button>
      </header>
      <dialog ref={connectionRef} className="connection-dialog" aria-labelledby="connection-title"
        onClose={() => { setConnectionOpen(false); connectionButtonRef.current?.focus(); }}>
        <div className="panel-heading split">
          <h2 id="connection-title">連線</h2>
          <button type="button" onClick={() => connectionRef.current?.close()}>關閉</button>
        </div>
          <p className="settings-help">首次使用：填入 Server 的位址與金鑰，再按「檢查服務」。Server 在其他主機時，請使用這台電腦連得到的主機名稱或 IP；localhost 指的是目前這台電腦。</p>
          <label className="field">
            <span>API root</span>
            <input
              value={settings.baseUrl}
              onChange={(event) => updateConnectionSetting("baseUrl", event.target.value)}
              placeholder="http://192.168.1.20:6017"
              inputMode="url"
              maxLength={WEB_SETTING_LIMITS.baseUrl}
            />
          </label>
          <label className="field">
            <span>API key</span>
            <input
              value={settings.apiKey}
              onChange={(event) => updateConnectionSetting("apiKey", event.target.value)}
              type="password"
              autoComplete="off"
              maxLength={WEB_SETTING_LIMITS.apiKey}
            />
          </label>
          <p className="settings-help">API key 僅供目前頁面使用，不會儲存在瀏覽器。</p>
          <button className="secondary-action" type="button" onClick={() => { void checkServer(); setRefreshId((value) => value + 1); }}>
            <RefreshCw size={18} aria-hidden="true" />
            檢查服務
          </button>

        {connectionOpen && <p className="settings-help" aria-live="polite">{statusText}</p>}
      </dialog>

      <div className="operator-layout">
        <aside className="sidebar">
          <nav aria-label="主選單">
            {PAGES.map(({ id, name, icon: Icon }) => <button type="button" key={id}
              onClick={() => navigate(id)} aria-current={page === id ? "page" : undefined}>
              <Icon size={18} aria-hidden="true" /><span>{name}</span>
            </button>)}
          </nav>
          <div className="quick-actions">
            <button type="button" disabled={!canRecord || recordingState !== "idle" || isTranscribing}
              onClick={() => { navigate("test"); void startRecording(); }}><Mic size={16} aria-hidden="true" /> 快速錄音</button>
            <button type="button" disabled={recordingState !== "idle" || isTranscribing}
              onClick={() => { navigate("test"); fileInputRef.current?.click(); }}><Upload size={16} aria-hidden="true" /> 上傳音訊</button>
          </div>
        </aside>
        <main className="workspace">
          <section className="operator-page" hidden={page !== "overview"}>
            <div className="page-heading">
              <h1>總覽</h1>
              <button type="button" onClick={() => { void checkServer(); setRefreshId((value) => value + 1); }}>
                <RefreshCw size={16} aria-hidden="true" /> 更新狀態
              </button>
            </div>
            <section className="panel" aria-labelledby="readiness-title">
              <div className="panel-heading"><h2 id="readiness-title">服務狀態</h2></div>
          <dl className="server-meta">
            <div>
              <dt>HTTP 服務</dt>
              <dd>{displayHealth?.status ?? "—"}</dd>
            </div>
            <div>
              <dt>就緒</dt>
              <dd className={`meta-state ${displayReadiness?.status === "ok" ? "ok" : displayReadiness ? "degraded" : ""}`}>
                {displayReadiness ? displayReadiness.status : "-"}
              </dd>
            </div>
            <div>
              <dt>任務路由</dt>
              <dd className={readinessClass(displayReadiness?.checks?.task_router_bound)}>
                {readinessValue(displayReadiness?.checks?.task_router_bound)}
              </dd>
            </div>
            <div>
              <dt>FFmpeg</dt>
              <dd className={readinessClass(displayReadiness?.checks?.ffmpeg_available)}>
                {readinessValue(displayReadiness?.checks?.ffmpeg_available)}
              </dd>
            </div>
            <div>
              <dt>辨識模型</dt>
              <dd>{displayHealth?.model ?? "—"}</dd>
            </div>
            <div>
              <dt>API 模型</dt>
              <dd>{models.length ? models.join(", ") : "-"}</dd>
            </div>
            <div>
              <dt>驗證</dt>
              <dd>{displayReadiness?.config ? (displayReadiness.config.auth_enabled ? "已啟用" : "未啟用") : "-"}</dd>
            </div>
            <div>
              <dt>上限</dt>
              <dd>
                {displayReadiness?.config
                  ? `${displayReadiness.config.max_upload_mb} MB / ${displayReadiness.config.max_concurrent_requests} slots`
                  : "-"}
              </dd>
            </div>
            <div><dt>辨識子行程</dt><dd className={readinessClass(displayReadiness?.checks?.recognizer_process_alive)}>
              {readinessValue(displayReadiness?.checks?.recognizer_process_alive)}</dd></div>
            <div><dt>版本</dt><dd>{displayHealth?.fork_version ?? displayHealth?.version ?? "—"}</dd></div>
            <div><dt>任務逾時</dt><dd>{displayReadiness?.config ? displayReadiness.config.task_timeout + " 秒" : "—"}</dd></div>
            <div><dt>運作時間</dt><dd>{operations ? formatDuration(operations.uptime_seconds) : "—"}</dd></div>
            <div><dt>WebSocket 連線</dt><dd>{operations?.websocket_connections ?? "—"}
              {displayReadiness?.config?.max_websocket_connections ? " / " + displayReadiness.config.max_websocket_connections : ""}</dd></div>
          </dl>
              {displayReadiness?.checks?.ffmpeg_available === false && <p className="settings-help">FFmpeg 缺失。請安裝 FFmpeg 或使用標準 Server 映像。</p>}
              {displayReadiness?.checks?.recognizer_process_alive === false && <p className="settings-help">辨識子行程未就緒。若持續無法辨識，請查看日誌。</p>}
              {!connectionOpen && page === "overview" && statusKind === "error" && <p className="settings-help">{statusText}</p>}
            </section>
            {operations && <Metrics data={operations} />}
            {(!operations || operationsError) && <OperationsNotice error={operationsError} openConnection={openConnection} />}
          </section>

          <section className="operator-page" hidden={page !== "test"}>
            <div className="page-heading">
              <h1>測試</h1>
              {!connectionOpen && page === "test" &&
                <span className={`test-status ${statusKind}`} aria-live="polite">{iconStatus(statusKind)}{statusText}</span>}
            </div>
            <div className="test-layout">
              <div className="workspace-column">
          <section className="panel input-panel" aria-labelledby="audio-title">
          <div className="panel-heading">
            <FileAudio size={20} aria-hidden="true" />
            <h2 id="audio-title">音訊</h2>
          </div>

          <div className="recording-controls">
            <button
              className="primary-action"
              type="button"
              onClick={recordingState === "recording" ? stopRecording : startRecording}
              disabled={
                !canRecord || isTranscribing ||
                recordingState === "starting" ||
                recordingState === "stopping"
              }
            >
              {recordingState === "recording" || recordingState === "stopping" ? (
                <Square size={18} aria-hidden="true" />
              ) : (
                <Mic size={18} aria-hidden="true" />
              )}
              {recordingState === "starting"
                ? "準備中"
                : recordingState === "stopping"
                  ? "停止中"
                  : recordingState === "recording"
                    ? "停止"
                    : "錄音"}
            </button>
            <span className="timer" aria-label="錄音時間">
              {formatDuration(recordingSeconds)}
            </span>
          </div>

          {!canRecord && <p className="settings-help">錄音需要支援麥克風的瀏覽器，以及 HTTPS 或 localhost。</p>}
          <button
            type="button"
            className={`drop-zone ${isDragging ? "dragging" : ""}`}
            onClick={() => fileInputRef.current?.click()}
            disabled={isTranscribing || recordingState !== "idle"}
            onDragEnter={handleAudioDragEnter}
            onDragOver={(event) => {
              event.preventDefault();
              event.dataTransfer.dropEffect = "copy";
            }}
            onDragLeave={handleAudioDragLeave}
            onDrop={handleAudioDrop}
          >
            <Upload size={22} aria-hidden="true" />
            <span>{currentAudio ? currentAudio.name : "選擇音訊檔"}</span>
          </button>
          <input
            ref={fileInputRef}
            className="file-input"
            type="file"
            accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg,.webm"
            tabIndex={-1}
            disabled={isTranscribing || recordingState !== "idle"}
            onChange={handleFileInputChange}
          />

          {currentAudio ? (
            <div className="audio-preview">
              <audio
                controls
                src={currentAudio.objectUrl}
                onLoadedMetadata={(event) => {
                  const duration = event.currentTarget.duration;
                  if (Number.isFinite(duration)) {
                    setCurrentAudio((audio) =>
                      audio ? { ...audio, durationSeconds: duration } : audio,
                    );
                  }
                }}
              />
              <span>{formatDuration(currentAudio.durationSeconds)}</span>
            </div>
          ) : null}

          <details className="test-parameters" open={page === "test" ? undefined : false}>
            <summary>轉錄參數</summary>
          <div className="field-row">
            <label className="field">
              <span>格式</span>
              <select
                value={settings.responseFormat}
                onChange={(event) => updateSettings("responseFormat", event.target.value as ResponseFormat)}
              >
                <option value="verbose_json">verbose_json</option>
                <option value="json">json</option>
                <option value="text">text</option>
                <option value="srt">srt</option>
                <option value="vtt">vtt</option>
                {nativeMode && <option value="diarized_json">講者標記 JSON</option>}
              </select>
            </label>
            <label className="field">
              <span>語言</span>
              <input
                value={settings.language}
                onChange={(event) => updateSettings("language", event.target.value)}
                placeholder="auto"
                maxLength={WEB_SETTING_LIMITS.language}
              />
            </label>
          </div>
          <label className="field">
            <span>模型</span>
            <input
              value={settings.model}
              onChange={(event) => {
                const model = event.target.value;
                setSettings((current) => ({
                  ...current,
                  model,
                  responseFormat: model !== CRISPASR_MODEL && current.responseFormat === "diarized_json"
                    ? "verbose_json" : current.responseFormat,
                }));
              }}
              placeholder="whisper-1"
              maxLength={WEB_SETTING_LIMITS.model}
            />
          </label>
          {nativeAvailable && !nativeMode &&
            <button type="button" onClick={() => updateSettings("model", CRISPASR_MODEL)}>使用 CrispASR 長檔模式</button>}
          {nativeMode && settings.responseFormat === "diarized_json" &&
            <p className="settings-help">講者標記按照音訊的左右聲道分組。請選擇講者分錄在左右聲道的音檔。</p>}
          <label className="field">
            <span>Prompt</span>
            <textarea
              value={settings.prompt}
              onChange={(event) => updateSettings("prompt", event.target.value)}
              rows={3}
              maxLength={WEB_SETTING_LIMITS.prompt}
            />
          </label>
          </details>
          <div className="action-row">
            <button
              className="primary-action"
              type="button"
              onClick={runTranscription}
              disabled={!currentAudio || isTranscribing || recordingState !== "idle"}
            >
              <Play size={18} aria-hidden="true" />
              轉錄
            </button>
            <button
              className="secondary-action"
              type="button"
              onClick={cancelTranscription}
              disabled={!isTranscribing}
            >
              <Square size={18} aria-hidden="true" />
              取消
            </button>
          </div>
          </section>

              </div>
              <div className="workspace-column">
          <section className="panel transcript-panel" aria-labelledby="transcript-title">
          <div className="panel-heading split">
            <div className="heading-inline">
              <Activity size={20} aria-hidden="true" />
              <h2 id="transcript-title">轉錄</h2>
            </div>
            <div className="toolbar">
              <button type="button" onClick={copyTranscript} disabled={editorText === null} title="複製" aria-label="複製">
                <Copy size={18} aria-hidden="true" />
              </button>
              <button type="button" disabled={editorText === null}
                title="下載編輯框文字（TXT）" aria-label="下載編輯框文字（TXT）"
                onClick={() => {
                  if (editorText !== null) downloadText(`capswriter-${timestampSlug()}.txt`, editorText);
                }}>
                <Download size={16} aria-hidden="true" /> TXT
              </button>
              {transcript && (transcript.format !== "text" || transcript.raw !== editorText) && (
                <button type="button" onClick={downloadTranscript} title="下載原始辨識結果" aria-label="下載原始辨識結果">
                  原始檔
                </button>
              )}
            </div>
          </div>
          <textarea
            className="transcript-output"
            placeholder="錄音或上傳音訊後，轉錄結果會顯示在這裡。"
            aria-label="轉錄內容"
            value={editorText ?? ""}
            onChange={(event) => {
              const text = event.target.value;
              setEditedText(text);
              setTtsText(text);
            }}
            rows={12}
          />
          <div className="result-meta">
            <span>{transcript?.format ?? (editorText === null ? "尚無結果" : "text")}</span>
            <span>{editorText?.length ?? 0} 字</span>
          </div>
          {speakerSegments.length > 0 && <details>
            <summary>講者分段</summary>
            <ol>{speakerSegments.map((segment, index) => (
              <li key={index}><strong>{formatDuration(segment.start)} · {segment.speaker ?? "未標記"}</strong> {segment.text}</li>
            ))}</ol>
          </details>}
          </section>
            <section className="panel history-panel" aria-labelledby="history-title">
          <div className="panel-heading split">
            <div className="heading-inline">
              <Download size={20} aria-hidden="true" />
              <h2 id="history-title">歷史</h2>
            </div>
            <button
              type="button"
              onClick={clearAllHistory}
              disabled={history.length === 0}
              title="清除全部歷史"
              aria-label="清除全部歷史"
            >
              <Trash2 size={18} aria-hidden="true" />
            </button>
          </div>
          <div className="history-list">
            {history.length === 0 ? (
              <p className="empty">尚無轉錄紀錄</p>
            ) : (
              history.map((record) => (
                <article className="history-item" key={record.id}>
                  <button type="button" onClick={() => useHistoryRecord(record)}>
                    <span>{record.sourceName}</span>
                    <small>{new Date(record.createdAt).toLocaleString()}</small>
                  </button>
                  <button
                    type="button"
                    title="下載"
                    aria-label={`下載 ${record.sourceName}`}
                    onClick={() => {
                      downloadText(
                        `capswriter-${record.id}.${extensionForFormat(record.format)}`,
                        typeof record.raw === "string" ? record.raw : JSON.stringify(record.raw, null, 2),
                      );
                    }}
                  >
                    <Download size={16} aria-hidden="true" />
                  </button>
                </article>
              ))
            )}
          </div>
          </section>
          <details className="panel tts-panel">
          <summary><Volume2 size={18} aria-hidden="true" /> 語音合成（瀏覽器）</summary>
          <label className="field">
            <span>文字</span>
            <textarea
              value={ttsText}
              onChange={(event) => setTtsText(event.target.value)}
              rows={6}
            />
          </label>
          <label className="field">
            <span>聲音</span>
            <select value={voiceURI} onChange={(event) => setVoiceURI(event.target.value)}>
              {voices.length === 0 ? <option value="">沒有可用的語音</option> : null}
              {voices.map((voice) => (
                <option key={voice.voiceURI} value={voice.voiceURI}>
                  {voice.name} ({voice.lang})
                </option>
              ))}
            </select>
          </label>
          <div className="field-row">
            <label className="field">
              <span>速度 {rate.toFixed(1)}</span>
              <input
                type="range"
                min="0.5"
                max="2"
                step="0.1"
                value={rate}
                onChange={(event) => setRate(Number(event.target.value))}
              />
            </label>
            <label className="field">
              <span>音高 {pitch.toFixed(1)}</span>
              <input
                type="range"
                min="0.5"
                max="2"
                step="0.1"
                value={pitch}
                onChange={(event) => setPitch(Number(event.target.value))}
              />
            </label>
          </div>
          <div className="action-row">
            <button
              className="primary-action"
              type="button"
              onClick={speechState === "paused" ? resumeSpeech : startSpeech}
              disabled={!ttsText.trim() || !ttsAvailable}
            >
              <Play size={18} aria-hidden="true" />
              {speechState === "paused" ? "繼續" : "播放"}
            </button>
            <button
              className="secondary-action"
              type="button"
              onClick={pauseSpeech}
              disabled={speechState !== "speaking"}
            >
              <Pause size={18} aria-hidden="true" />
              暫停
            </button>
            <button
              className="secondary-action"
              type="button"
              onClick={stopSpeech}
              disabled={speechState === "idle"}
            >
              <Square size={18} aria-hidden="true" />
              停止
            </button>
          </div>
          </details>

              </div>
            </div>
          </section>

          <section className="operator-page" hidden={page !== "logs"}>
            <div className="page-heading"><h1>日誌</h1></div>
            {operations && <OperationsLog key={settings.baseUrl} events={operations.events} />}
            {(!operations || operationsError) && <OperationsNotice error={operationsError} openConnection={openConnection} />}
          </section>
          <section className="operator-page" hidden={page !== "settings"}>
            <div className="page-heading"><h1>設定</h1></div>
            <ServerSettings ref={serverSettingsRef} settings={settings} />
          </section>
        </main>
      </div>
    </div>
  );
}
