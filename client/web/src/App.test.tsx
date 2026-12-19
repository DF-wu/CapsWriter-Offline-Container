import userEvent from "@testing-library/user-event";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import * as downloads from "./lib/export";
import type { TranscriptRecord } from "./types";
import {
  WEB_SETTING_LIMITS,
  loadHistory,
  saveHistory,
} from "./lib/storage";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

const serverSettingsSnapshot = (savedValue: number | null = null) => ({
  enabled: true,
  revision: "revision-one",
  restart_required: savedValue !== null,
  fields: [{
    key: "max_upload_mb",
    label: "檔案上限 (MB)",
    description: "HTTP 單次上傳的大小上限。",
    type: "integer",
    value: 100,
    saved_value: savedValue,
    default: 100,
    source: "default",
    next_value: savedValue ?? 100,
    next_source: savedValue === null ? "default" : "saved",
    minimum: 1,
    maximum: 1024,
    restart_required: savedValue !== null,
    environment_variable: "CAPSWRITER_HTTP_API_MAX_UPLOAD_MB",
    overridden_by_environment: false,
  }],
});

function renderPage(page: "test" | "overview" | "settings" = "test") {
  window.history.replaceState(null, "", "#" + page);
  return render(<App />);
}

function openConnection() {
  fireEvent.click(screen.getByRole("button", { name: "連線" }));
}

function closeConnection() {
  fireEvent.click(screen.getByRole("button", { name: "關閉" }));
}

const jsonResponse = (body: unknown) => new Response(JSON.stringify(body), {
  headers: { "Content-Type": "application/json" },
});

describe("App", () => {
  const originalMediaDevices = Object.getOwnPropertyDescriptor(navigator, "mediaDevices");
  const originalClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");

  beforeEach(() => {
    localStorage.clear();
  });

  afterEach(() => {
    if (originalMediaDevices) {
      Object.defineProperty(navigator, "mediaDevices", originalMediaDevices);
    } else {
      delete (navigator as unknown as { mediaDevices?: MediaDevices }).mediaDevices;
    }
    if (originalClipboard) {
      Object.defineProperty(navigator, "clipboard", originalClipboard);
    } else {
      delete (navigator as unknown as { clipboard?: Clipboard }).clipboard;
    }
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("renders the operator sections and preserves a test draft during navigation", () => {
    renderPage("overview");
    expect(screen.getByRole("heading", { name: "總覽" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "服務狀態" })).toBeTruthy();
    openConnection();
    expect(screen.getByRole("dialog", { name: "連線" })).toBeTruthy();
    closeConnection();
    fireEvent.click(screen.getByRole("button", { name: "測試" }));
    expect(screen.getByRole("heading", { name: "音訊" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "轉錄" })).toBeTruthy();
    expect(screen.getByRole("heading", { name: "歷史" })).toBeTruthy();
    const draft = screen.getByRole("textbox", { name: "轉錄內容" });
    fireEvent.change(draft, { target: { value: "原始草稿" } });
    fireEvent.click(screen.getByRole("button", { name: "設定" }));
    expect(screen.getByRole("region", { name: "Server 共用設定" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "測試" }));
    expect((draft as HTMLTextAreaElement).value).toBe("原始草稿");
  });

  it("keeps the invalid field visible when following a Server settings error link", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse(serverSettingsSnapshot())));
    renderPage("settings");
    await userEvent.click(screen.getByRole("button", { name: "讀取 Server 設定" }));
    const field = screen.getByLabelText("檔案上限 (MB)");
    fireEvent.change(field, { target: { value: "2048" } });
    await userEvent.click(screen.getByRole("button", { name: "儲存 Server 設定" }));

    const link = within(screen.getByRole("alert")).getByRole("link");
    const changed = new Promise<void>((resolve) => {
      window.addEventListener("hashchange", () => resolve(), { once: true });
    });
    await userEvent.click(link);
    await act(async () => { await changed; });
    expect(window.location.hash).toBe("#" + field.id);
    expect(screen.getByRole("spinbutton", { name: "檔案上限 (MB)" })).toBe(field);
  });

  it("renders settings controls with bounded input lengths", () => {
    renderPage();
    openConnection();

    expect((screen.getByLabelText("API root") as HTMLInputElement).maxLength).toBe(WEB_SETTING_LIMITS.baseUrl);
    expect((screen.getByLabelText("API key") as HTMLInputElement).maxLength).toBe(WEB_SETTING_LIMITS.apiKey);
    expect((screen.getByLabelText("語言") as HTMLInputElement).maxLength).toBe(WEB_SETTING_LIMITS.language);
    expect((screen.getByLabelText("模型") as HTMLInputElement).maxLength).toBe(WEB_SETTING_LIMITS.model);
    expect((screen.getByLabelText("Prompt") as HTMLTextAreaElement).maxLength).toBe(WEB_SETTING_LIMITS.prompt);
  });

  it.each([
    ["API root", "http://localhost:6017", "http://other:6017"],
    ["API key", "", "replacement-key"],
  ])("guards dirty Server settings when changing %s", async (label, original, replacement) => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse(serverSettingsSnapshot())));
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    renderPage("settings");
    await userEvent.click(screen.getByRole("button", { name: "讀取 Server 設定" }));
    fireEvent.change(screen.getByLabelText("檔案上限 (MB)"), { target: { value: "200" } });

    openConnection();
    fireEvent.change(screen.getByLabelText(label), { target: { value: replacement } });

    expect(confirm).toHaveBeenCalledWith("切換連線將捨棄尚未儲存的 Server 設定，是否繼續？");
    expect((screen.getByLabelText(label) as HTMLInputElement).value).toBe(original);
    expect((screen.getByLabelText("檔案上限 (MB)") as HTMLInputElement).value).toBe("200");

    confirm.mockReturnValue(true);
    fireEvent.change(screen.getByLabelText(label), { target: { value: replacement } });

    expect((screen.getByLabelText(label) as HTMLInputElement).value).toBe(replacement);
    expect(await screen.findByText("連線已切換，請重新讀取 Server 設定。")).toBeTruthy();
    expect(screen.queryByLabelText("檔案上限 (MB)")).toBeNull();
  });

  it("resets a clean Server snapshot without confirmation when the endpoint changes", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse(serverSettingsSnapshot())));
    const confirm = vi.spyOn(window, "confirm");
    renderPage("settings");
    await userEvent.click(screen.getByRole("button", { name: "讀取 Server 設定" }));
    expect(screen.getByLabelText("檔案上限 (MB)")).toBeTruthy();

    openConnection();
    fireEvent.change(screen.getByLabelText("API root"), { target: { value: "http://other:6017" } });

    expect(await screen.findByText("連線已切換，請重新讀取 Server 設定。")).toBeTruthy();
    expect(screen.queryByLabelText("檔案上限 (MB)")).toBeNull();
    expect(confirm).not.toHaveBeenCalled();
  });

  it("finishes an in-flight write against its original root before requiring a reload", async () => {
    const write = deferred<Response>();
    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) =>
      init?.method === "PATCH" ? write.promise : Promise.resolve(jsonResponse(serverSettingsSnapshot())));
    vi.stubGlobal("fetch", fetchMock);
    vi.spyOn(window, "confirm").mockReturnValue(true);
    renderPage("settings");
    await userEvent.click(screen.getByRole("button", { name: "讀取 Server 設定" }));
    fireEvent.change(screen.getByLabelText("檔案上限 (MB)"), { target: { value: "200" } });
    await userEvent.click(screen.getByRole("button", { name: "儲存 Server 設定" }));

    openConnection();
    fireEvent.change(screen.getByLabelText("API root"), { target: { value: "http://other:6017" } });
    expect(fetchMock.mock.calls[1]?.[0]).toBe("http://localhost:6017/v1/settings");
    expect(fetchMock.mock.calls[1]?.[1]?.signal?.aborted).toBe(false);

    await act(async () => { write.resolve(jsonResponse(serverSettingsSnapshot(200))); });

    expect(await screen.findByText("切換前的 Server 已儲存設定。連線已切換，請重新讀取目前 Server 的設定。")).toBeTruthy();
    expect(screen.queryByLabelText("檔案上限 (MB)")).toBeNull();
  });

  it("keeps the endpoint and pending write when switching is rejected", async () => {
    const write = deferred<Response>();
    const fetchMock = vi.fn((_input: RequestInfo | URL, init?: RequestInit) =>
      init?.method === "PATCH" ? write.promise : Promise.resolve(jsonResponse(serverSettingsSnapshot())));
    vi.stubGlobal("fetch", fetchMock);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    renderPage("settings");
    await userEvent.click(screen.getByRole("button", { name: "讀取 Server 設定" }));
    fireEvent.change(screen.getByLabelText("檔案上限 (MB)"), { target: { value: "200" } });
    await userEvent.click(screen.getByRole("button", { name: "儲存 Server 設定" }));

    openConnection();
    fireEvent.change(screen.getByLabelText("API root"), { target: { value: "http://other:6017" } });
    expect(confirm).toHaveBeenCalledOnce();
    expect((screen.getByLabelText("API root") as HTMLInputElement).value).toBe("http://localhost:6017");
    expect((screen.getByLabelText("檔案上限 (MB)") as HTMLInputElement).value).toBe("200");
    expect(fetchMock.mock.calls[1]?.[1]?.signal?.aborted).toBe(false);
    await act(async () => { write.resolve(jsonResponse(serverSettingsSnapshot(200))); });
    expect(await screen.findByText("已儲存。請由管理者在適當時間重啟 Server，變更才會生效。")).toBeTruthy();
    expect(screen.getByLabelText("檔案上限 (MB)")).toBeTruthy();
  });

  it("keeps an uncertain write on its original key and explains the reload after switching", async () => {
    localStorage.setItem("capswriter.web.settings", JSON.stringify({
      baseUrl: "http://localhost:6017",
      model: "",
      language: "",
      prompt: "",
      responseFormat: "text",
    }));
    const write = deferred<Response>();
    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) =>
      init?.method === "PATCH" ? write.promise : Promise.resolve(jsonResponse(serverSettingsSnapshot())));
    vi.stubGlobal("fetch", fetchMock);
    vi.spyOn(window, "confirm").mockReturnValue(true);
    renderPage("settings");
    openConnection();
    fireEvent.change(screen.getByLabelText("API key"), { target: { value: "original-key" } });
    closeConnection();
    await userEvent.click(screen.getByRole("button", { name: "讀取 Server 設定" }));
    fireEvent.change(screen.getByLabelText("檔案上限 (MB)"), { target: { value: "200" } });
    await userEvent.click(screen.getByRole("button", { name: "儲存 Server 設定" }));

    openConnection();
    fireEvent.change(screen.getByLabelText("API key"), { target: { value: "replacement-key" } });
    expect(fetchMock.mock.calls[1]?.[1]).toMatchObject({ headers: { Authorization: "Bearer original-key" } });

    await act(async () => { write.reject(new TypeError("response lost")); });

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("response lost");
    expect(alert.textContent).toContain("這是切換前 Server 的儲存結果；結果可能不確定。");
    expect(alert.textContent).toContain("請切回原連線並重新讀取，確認原 Server 是否已儲存");
    expect((screen.getByLabelText("API key") as HTMLInputElement).value).toBe("replacement-key");
    expect(screen.queryByLabelText("檔案上限 (MB)")).toBeNull();
  });

  it("requires confirmation before irreversibly clearing transcript history", async () => {
    saveHistory([
      {
        id: "history-1",
        createdAt: "2026-07-17T00:00:00.000Z",
        sourceName: "private.wav",
        durationSeconds: 1,
        format: "text",
        text: "private transcript",
        raw: "private transcript",
      },
    ]);
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    const user = userEvent.setup();
    renderPage();
    const clear = screen.getByRole("button", { name: "清除全部歷史" });

    await user.click(clear);

    expect(confirm).toHaveBeenCalledWith(
      "清除全部 1 筆轉錄歷史？此動作無法復原。",
    );
    expect(screen.getByText("private.wav")).toBeTruthy();
    expect(loadHistory()).toHaveLength(1);

    confirm.mockReturnValue(true);
    await user.click(clear);

    expect(screen.getByText("尚無轉錄紀錄")).toBeTruthy();
    expect(loadHistory()).toEqual([]);
  });

  it("does not report a successful clear when local storage refuses removal", async () => {
    saveHistory([{
      id: "original", createdAt: "2026-07-17T00:00:00Z", sourceName: "private.wav",
      durationSeconds: 1, format: "text", text: "private", raw: "private",
    }]);
    vi.spyOn(window, "confirm").mockReturnValue(true);
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(() => {
      throw new Error("storage blocked");
    });
    renderPage();
    await userEvent.click(screen.getByRole("button", { name: "清除全部歷史" }));
    expect(screen.getByText("無法清除瀏覽器歷史")).toBeTruthy();
    expect(screen.getByText("private.wav")).toBeTruthy();
    expect(loadHistory()).toHaveLength(1);
  });

  it("never restores history cleared in another tab when downloading a result", async () => {
    saveHistory([{
      id: "original", createdAt: "2026-07-17T00:00:00Z", sourceName: "private.wav",
      durationSeconds: 1, format: "text", text: "private", raw: "private",
    }]);
    const download = vi.spyOn(downloads, "downloadText").mockImplementation(() => {});
    renderPage();
    localStorage.clear();
    await userEvent.click(screen.getByRole("button", { name: "下載 private.wav" }));
    expect(download).toHaveBeenCalledWith("capswriter-original.txt", "private");
    expect(loadHistory()).toEqual([]);
  });

  it("keeps the original downloadable and warns when the history write fails", async () => {
    const raw = { text: "保留原文" };
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse(raw)));
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:meeting");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const download = vi.spyOn(downloads, "downloadText").mockImplementation(() => {});
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("quota exceeded");
    });
    const { container } = renderPage();
    await userEvent.upload(container.querySelector(".file-input") as HTMLInputElement,
      new File(["RIFF"], "meeting.wav", { type: "audio/wav" }));
    fireEvent.click(screen.getByRole("button", { name: "轉錄" }));
    expect(await screen.findByText(/轉錄完成，未儲存至歷史/)).toBeTruthy();
    expect(screen.getByRole("textbox", { name: "轉錄內容" })).toHaveProperty("value", raw.text);
    fireEvent.click(screen.getByRole("button", { name: "下載原始辨識結果" }));
    expect(download).toHaveBeenCalledWith(expect.stringMatching(/\.json$/), JSON.stringify(raw, null, 2));
    expect(loadHistory()).toEqual([]);
  });

  it("opens the audio file picker from the keyboard", async () => {
    const user = userEvent.setup();
    const { container } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);
    const click = vi.spyOn(input as HTMLInputElement, "click").mockImplementation(() => {});

    screen.getByRole("button", { name: "選擇音訊檔" }).focus();
    await user.keyboard("{Enter}");

    expect(click).toHaveBeenCalledOnce();
  });

  it("loads a new audio file and clears the previous draft and its TXT download", async () => {
    const createObjectURL = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:meeting");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const { container } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);
    const file = new File(["RIFF"], "meeting.wav", { type: "audio/wav" });
    const editor = screen.getByRole("textbox", { name: "轉錄內容" }) as HTMLTextAreaElement;
    fireEvent.change(editor, { target: { value: "上一份校稿" } });

    await userEvent.upload(input as HTMLInputElement, file);

    expect(await screen.findByText("已載入 meeting.wav")).toBeTruthy();
    expect(screen.getByRole("button", { name: "meeting.wav" })).toBeTruthy();
    expect(createObjectURL).toHaveBeenCalledWith(file);
    expect(editor.value).toBe("");
    expect((screen.getByRole("button", { name: "下載編輯框文字（TXT）" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("rejects selected files above the readiness upload limit before preview creation", async () => {
    const createObjectURL = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:too-large");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }));
        }
        if (url.endsWith("/ready")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              model: "mock_asr",
              version: "dev",
              checks: {
                task_router_bound: true,
                recognizer_process_alive: true,
                ffmpeg_available: true,
              },
              config: {
                auth_enabled: false,
                max_upload_mb: 1,
                task_timeout: 600,
                max_concurrent_requests: 2,
                cors_enabled: true,
                cors_origins_count: 1,
              },
            }),
          );
        }
        if (url.endsWith("/v1/models")) {
          return new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "mock_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
            }),
          );
        }
        return new Response("not found", { status: 404 });
      }),
    );
    const { container } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);

    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));
    closeConnection();
    expect(await screen.findByText("1 MB / 2 slots")).toBeTruthy();

    await userEvent.upload(
      input as HTMLInputElement,
      new File([new Uint8Array(1024 * 1024 + 1)], "too-large.wav", { type: "audio/wav" }),
    );

    expect(await screen.findByText("音訊超過 server 上限 1 MB，請選擇較小檔案")).toBeTruthy();
    expect(screen.getByRole("button", { name: "選擇音訊檔" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "too-large.wav" })).toBeNull();
    expect(createObjectURL).not.toHaveBeenCalled();
  });

  it("rejects loaded audio above the readiness upload limit before transcription", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }));
      }
      if (url.endsWith("/ready")) {
        return new Response(
          JSON.stringify({
            status: "ok",
            model: "mock_asr",
            version: "dev",
            checks: {
              task_router_bound: true,
              recognizer_process_alive: true,
              ffmpeg_available: true,
            },
            config: {
              auth_enabled: false,
              max_upload_mb: 1,
              task_timeout: 600,
              max_concurrent_requests: 2,
              cors_enabled: true,
              cors_origins_count: 1,
            },
          }),
        );
      }
      if (url.endsWith("/v1/models")) {
        return new Response(
          JSON.stringify({
            object: "list",
            data: [{ id: "mock_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
          }),
        );
      }
      if (url.endsWith("/v1/audio/transcriptions")) {
        throw new Error("unexpected transcription request");
      }
      return new Response("not found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:oversized");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const { container } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);
    const file = new File([new Uint8Array(1024 * 1024 + 1)], "oversized.wav", { type: "audio/wav" });

    await userEvent.upload(input as HTMLInputElement, file);
    expect(await screen.findByText("已載入 oversized.wav")).toBeTruthy();
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));
    closeConnection();
    expect(await screen.findByText("1 MB / 2 slots")).toBeTruthy();

    fetchMock.mockClear();
    await userEvent.click(screen.getByRole("button", { name: "轉錄" }));

    expect(await screen.findByText("音訊超過 server 上限 1 MB，請選擇較小檔案")).toBeTruthy();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("submits a native speaker-labelled transcription and keeps the segments", async () => {
    const fetchMock = vi.fn(async (_url: RequestInfo | URL, _request?: RequestInit) =>
      jsonResponse({ text: "測試", segments: [{ id: 0, start: 0, end: 1, text: "測試", speaker: "B" }] }));
    vi.stubGlobal("fetch", fetchMock);
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:meeting");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const { container } = renderPage();
    fireEvent.click(screen.getByText("轉錄參數"));
    fireEvent.change(screen.getByLabelText("模型"), { target: { value: "capswriter-crispasr" } });
    await userEvent.selectOptions(screen.getByLabelText("格式"), "diarized_json");
    await userEvent.upload(
      container.querySelector<HTMLInputElement>(".file-input")!,
      new File(["RIFF"], "meeting.wav", { type: "audio/wav" }),
    );
    await userEvent.click(screen.getByRole("button", { name: "轉錄" }));
    expect(await screen.findByText("講者分段")).toBeTruthy();
    expect(screen.getByText(/· B/)).toBeTruthy();
    const body = fetchMock.mock.calls[0]?.[1]?.body as FormData;
    expect(body.get("model")).toBe("capswriter-crispasr");
    expect(body.get("response_format")).toBe("diarized_json");
    expect(loadHistory()[0]?.format).toBe("diarized_json");
  });

  it("locks audio replacement while transcription is running", async () => {
    const response = deferred<Response>();
    vi.stubGlobal("fetch", vi.fn(() => response.promise));
    vi.spyOn(URL, "createObjectURL")
      .mockReturnValueOnce("blob:meeting")
      .mockReturnValueOnce("blob:other");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const { container } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);

    await userEvent.upload(
      input as HTMLInputElement,
      new File(["RIFF"], "meeting.wav", { type: "audio/wav" }),
    );
    await userEvent.click(screen.getByRole("button", { name: "轉錄" }));

    expect(await screen.findByText("轉錄中")).toBeTruthy();
    expect((screen.getByRole("button", { name: "meeting.wav" }) as HTMLButtonElement).disabled).toBe(true);
    expect((input as HTMLInputElement).disabled).toBe(true);

    fireEvent.change(input as HTMLInputElement, {
      target: { files: [new File(["RIFF"], "other.wav", { type: "audio/wav" })] },
    });

    expect(screen.getByRole("button", { name: "meeting.wav" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "other.wav" })).toBeNull();

    response.resolve(
      new Response(JSON.stringify({ text: "done" }), {
        headers: { "Content-Type": "application/json" },
      }),
    );

    expect(await screen.findByText("完成：4 字")).toBeTruthy();
  });

  it("ignores stale transcription results after cancel and audio replacement", async () => {
    const response = deferred<Response>();
    vi.stubGlobal("fetch", vi.fn(() => response.promise));
    vi.spyOn(URL, "createObjectURL")
      .mockReturnValueOnce("blob:meeting")
      .mockReturnValueOnce("blob:other");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const { container } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);

    await userEvent.upload(
      input as HTMLInputElement,
      new File(["RIFF"], "meeting.wav", { type: "audio/wav" }),
    );
    await userEvent.click(screen.getByRole("button", { name: "轉錄" }));
    expect(await screen.findByText("轉錄中")).toBeTruthy();

    await userEvent.click(screen.getByRole("button", { name: "取消" }));
    expect(await screen.findByText("已取消")).toBeTruthy();
    await userEvent.upload(
      input as HTMLInputElement,
      new File(["RIFF"], "other.wav", { type: "audio/wav" }),
    );
    expect(await screen.findByText("已載入 other.wav")).toBeTruthy();

    response.resolve(
      new Response(JSON.stringify({ text: "done" }), {
        headers: { "Content-Type": "application/json" },
      }),
    );
    await Promise.resolve();
    await Promise.resolve();

    expect(screen.getByRole("button", { name: "other.wav" })).toBeTruthy();
    expect(screen.queryByText("完成：4 字")).toBeNull();
    expect(screen.queryByText("done")).toBeNull();
  });

  it("keeps drag highlight while moving inside the upload target", () => {
    renderPage();
    const uploadTarget = screen.getByRole("button", { name: "選擇音訊檔" });
    const label = uploadTarget.querySelector("span");
    expect(label).toBeInstanceOf(HTMLSpanElement);

    fireEvent.dragEnter(uploadTarget);
    expect(uploadTarget.className).toContain("dragging");
    fireEvent.dragEnter(label as HTMLSpanElement);
    fireEvent.dragLeave(label as HTMLSpanElement);
    expect(uploadTarget.className).toContain("dragging");
    fireEvent.dragLeave(uploadTarget);
    expect(uploadTarget.className).not.toContain("dragging");
  });

  it("shows readiness diagnostics after checking the server", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }));
        }
        if (url.endsWith("/ready")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              model: "mock_asr",
              version: "dev",
              checks: {
                task_router_bound: true,
                recognizer_process_alive: true,
                ffmpeg_available: true,
              },
              config: {
                auth_enabled: false,
                max_upload_mb: 100,
                task_timeout: 600,
                max_concurrent_requests: 2,
                cors_enabled: true,
                cors_origins_count: 1,
              },
            }),
          );
        }
        if (url.endsWith("/v1/models")) {
          return new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "mock_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
            }),
          );
        }
        return new Response("not found", { status: 404 });
      }),
    );

    renderPage("overview");
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));

    expect(await screen.findByText("服務正常：mock_asr vdev")).toBeTruthy();
    expect(screen.getByText("100 MB / 2 slots")).toBeTruthy();
    expect(screen.getByText("未啟用")).toBeTruthy();
  });

  it("keeps the console mounted when readiness is missing nested checks", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }));
        }
        if (url.endsWith("/ready")) {
          return new Response(
            JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }),
          );
        }
        if (url.endsWith("/v1/models")) {
          return new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "mock_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
            }),
          );
        }
        return new Response("not found", { status: 404 });
      }),
    );

    renderPage("overview");
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));

    expect(
      await screen.findByText(
        "服務檢查部分失敗：Ready: HTTP 200: Invalid /ready response: checks must be an object",
      ),
    ).toBeTruthy();
    closeConnection();
    expect(screen.getByRole("heading", { name: "總覽" })).toBeTruthy();
    expect(screen.getByText("任務路由").parentElement?.textContent).toBe("任務路由-");
  });

  it("settles readiness diagnostics when rendered in React StrictMode", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }));
        }
        if (url.endsWith("/ready")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              model: "mock_asr",
              version: "dev",
              checks: {
                task_router_bound: true,
                recognizer_process_alive: true,
                ffmpeg_available: true,
              },
              config: {
                auth_enabled: false,
                max_upload_mb: 100,
                task_timeout: 600,
                max_concurrent_requests: 2,
                cors_enabled: true,
                cors_origins_count: 1,
              },
            }),
          );
        }
        if (url.endsWith("/v1/models")) {
          return new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "mock_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
            }),
          );
        }
        return new Response("not found", { status: 404 });
      }),
    );

    window.history.replaceState(null, "", "#overview");
    render(
      <StrictMode>
        <App />
      </StrictMode>,
    );
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));

    expect(await screen.findByText("服務正常：mock_asr vdev")).toBeTruthy();
    expect(screen.getByText("100 MB / 2 slots")).toBeTruthy();
  });

  it("keeps partial readiness diagnostics when model listing fails", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" }));
        }
        if (url.endsWith("/ready")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              model: "mock_asr",
              version: "dev",
              checks: {
                task_router_bound: true,
                recognizer_process_alive: true,
                ffmpeg_available: true,
              },
              config: {
                auth_enabled: true,
                max_upload_mb: 100,
                task_timeout: 600,
                max_concurrent_requests: 2,
                cors_enabled: true,
                cors_origins_count: 1,
              },
            }),
          );
        }
        if (url.endsWith("/v1/models")) {
          return new Response(JSON.stringify({ detail: "Missing API key" }), { status: 401 });
        }
        return new Response("not found", { status: 404 });
      }),
    );

    renderPage("overview");
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));

    expect(await screen.findByText("服務檢查部分失敗：Models: HTTP 401: Missing API key")).toBeTruthy();
    expect(screen.getByText("100 MB / 2 slots")).toBeTruthy();
    expect(screen.getByText("已啟用")).toBeTruthy();
  });

  it("redacts a peer-reflected API key before rendering diagnostic errors", async () => {
    const apiKey = "sk-render-reflection-secret";
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            error: {
              message: `Rejected Authorization: Bearer ${apiKey}\u0000\u001b[31m`,
            },
          }),
          { status: 401 },
        ),
      ),
    );

    renderPage();
    openConnection();
    await userEvent.type(screen.getByLabelText("API key"), apiKey);
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));

    const status = await screen.findByText(/服務檢查部分失敗/);
    expect(status.textContent).toContain("Bearer [REDACTED]");
    expect(status.textContent).not.toContain(apiKey);
    expect(status.textContent).not.toMatch(/[\u0000-\u001f\u007f-\u009f]/u);
    expect((screen.getByLabelText("API key") as HTMLInputElement).value).toBe(apiKey);
  });

  it("aborts stale server diagnostics when a newer check starts", async () => {
    const requests: Array<{
      pending: ReturnType<typeof deferred<Response>>;
      signal?: AbortSignal | null;
      url: string;
    }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
        const pending = deferred<Response>();
        init?.signal?.addEventListener("abort", () => {
          pending.reject(new DOMException("aborted", "AbortError"));
        });
        requests.push({ pending, signal: init?.signal, url: String(input) });
        return pending.promise;
      }),
    );

    renderPage();
    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));
    expect(requests).toHaveLength(3);

    openConnection();
    await userEvent.click(screen.getByRole("button", { name: "檢查服務" }));
    expect(requests).toHaveLength(6);
    expect(requests.slice(0, 3).every((request) => request.signal?.aborted)).toBe(true);
    expect(requests.slice(3).every((request) => request.signal?.aborted)).toBe(false);

    for (const request of requests.slice(3)) {
      if (request.url.endsWith("/health")) {
        request.pending.resolve(new Response(JSON.stringify({ status: "ok", model: "new_asr", version: "dev" })));
      } else if (request.url.endsWith("/ready")) {
        request.pending.resolve(
          new Response(
            JSON.stringify({
              status: "ok",
              model: "new_asr",
              version: "dev",
              checks: {
                task_router_bound: true,
                recognizer_process_alive: true,
                ffmpeg_available: true,
              },
              config: {
                auth_enabled: false,
                max_upload_mb: 100,
                task_timeout: 600,
                max_concurrent_requests: 2,
                cors_enabled: true,
                cors_origins_count: 1,
              },
            }),
          ),
        );
      } else if (request.url.endsWith("/v1/models")) {
        request.pending.resolve(
          new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "new_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
            }),
          ),
        );
      }
    }

    expect(await screen.findByText("服務正常：new_asr vdev")).toBeTruthy();
    expect(screen.getAllByText("new_asr").length).toBeGreaterThan(0);
  });

  it("stops active recording resources on unmount", async () => {
    const track = { stop: vi.fn() } as unknown as MediaStreamTrack;
    const stream = { getTracks: vi.fn(() => [track]) } as unknown as MediaStream;
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => stream) },
    });

    const recorders: MockRecorder[] = [];
    class MockRecorder {
      static isTypeSupported = vi.fn(() => true);
      state: RecordingState = "inactive";
      mimeType = "audio/webm";
      ondataavailable: ((event: BlobEvent) => void) | null = null;
      onstop: ((event: Event) => void) | null = null;

      constructor() {
        recorders.push(this);
      }

      start = vi.fn(() => {
        this.state = "recording";
      });

      stop = vi.fn(() => {
        this.state = "inactive";
        this.onstop?.(new Event("stop"));
      });
    }
    vi.stubGlobal("MediaRecorder", MockRecorder);

    const { unmount } = renderPage();
    await userEvent.click(screen.getByRole("button", { name: "錄音" }));

    expect(await screen.findByText("錄音中")).toBeTruthy();
    expect(recorders).toHaveLength(1);

    unmount();

    expect(recorders[0].stop).toHaveBeenCalledTimes(1);
    expect(track.stop).toHaveBeenCalledTimes(1);
  });

  it("coalesces recording starts while microphone permission is pending", async () => {
    const pendingStream = deferred<MediaStream>();
    const track = { stop: vi.fn() } as unknown as MediaStreamTrack;
    const stream = { getTracks: vi.fn(() => [track]) } as unknown as MediaStream;
    const getUserMedia = vi.fn(() => pendingStream.promise);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });

    const recorders: MockRecorder[] = [];
    class MockRecorder {
      static isTypeSupported = vi.fn(() => true);
      state: RecordingState = "inactive";
      mimeType = "audio/webm";
      ondataavailable: ((event: BlobEvent) => void) | null = null;
      onstop: ((event: Event) => void) | null = null;

      constructor() {
        recorders.push(this);
      }

      start = vi.fn(() => {
        this.state = "recording";
      });

      stop = vi.fn(() => {
        this.state = "inactive";
        this.onstop?.(new Event("stop"));
      });
    }
    vi.stubGlobal("MediaRecorder", MockRecorder);

    const { unmount } = renderPage();
    const record = screen.getByRole("button", { name: "錄音" });
    act(() => {
      record.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      record.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    });

    expect(getUserMedia).toHaveBeenCalledOnce();
    expect((screen.getByRole("button", { name: "準備中" }) as HTMLButtonElement).disabled).toBe(true);

    await act(async () => {
      pendingStream.resolve(stream);
      await pendingStream.promise;
    });

    expect(await screen.findByText("錄音中")).toBeTruthy();
    expect(recorders).toHaveLength(1);

    unmount();
    expect(track.stop).toHaveBeenCalledOnce();
  });

  it("waits for recorder shutdown and blocks transcription before allowing another start", async () => {
    const firstTrack = { stop: vi.fn() } as unknown as MediaStreamTrack;
    const secondTrack = { stop: vi.fn() } as unknown as MediaStreamTrack;
    const streams = [
      { getTracks: vi.fn(() => [firstTrack]) } as unknown as MediaStream,
      { getTracks: vi.fn(() => [secondTrack]) } as unknown as MediaStream,
    ];
    const getUserMedia = vi
      .fn<() => Promise<MediaStream>>()
      .mockResolvedValueOnce(streams[0])
      .mockResolvedValueOnce(streams[1]);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });

    const recorders: MockRecorder[] = [];
    class MockRecorder {
      static isTypeSupported = vi.fn(() => true);
      state: RecordingState = "inactive";
      mimeType = "audio/webm";
      ondataavailable: ((event: BlobEvent) => void) | null = null;
      onstop: ((event: Event) => void) | null = null;

      constructor() {
        recorders.push(this);
      }

      start = vi.fn(() => {
        this.state = "recording";
      });

      stop = vi.fn(() => {
        this.state = "inactive";
      });

      finishStop() {
        this.onstop?.(new Event("stop"));
      }
    }
    vi.stubGlobal("MediaRecorder", MockRecorder);
    vi.spyOn(URL, "createObjectURL")
      .mockReturnValueOnce("blob:existing")
      .mockReturnValueOnce("blob:recording");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    const { container, unmount } = renderPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);
    await userEvent.upload(
      input as HTMLInputElement,
      new File(["RIFF"], "existing.wav", { type: "audio/wav" }),
    );

    await userEvent.click(screen.getByRole("button", { name: "錄音" }));
    expect(await screen.findByText("錄音中")).toBeTruthy();
    expect((screen.getByRole("button", { name: "轉錄" }) as HTMLButtonElement).disabled).toBe(true);
    expect((input as HTMLInputElement).disabled).toBe(true);

    await userEvent.click(
      within(screen.getByRole("region", { name: "音訊" })).getByRole("button", {
        name: "停止",
      }),
    );
    const stopping = screen.getByRole("button", { name: "停止中" });
    expect((stopping as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "轉錄" }) as HTMLButtonElement).disabled).toBe(true);
    stopping.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(getUserMedia).toHaveBeenCalledOnce();
    expect(fetchMock).not.toHaveBeenCalled();

    act(() => recorders[0].finishStop());

    expect(firstTrack.stop).toHaveBeenCalledOnce();
    expect((screen.getByRole("button", { name: "轉錄" }) as HTMLButtonElement).disabled).toBe(false);
    await userEvent.click(screen.getByRole("button", { name: "錄音" }));
    expect(await screen.findByText("錄音中")).toBeTruthy();
    expect(getUserMedia).toHaveBeenCalledTimes(2);
    expect(recorders).toHaveLength(2);

    unmount();
    expect(secondTrack.stop).toHaveBeenCalledOnce();
  });

  it("releases the microphone stream when recorder setup fails", async () => {
    const track = { stop: vi.fn() } as unknown as MediaStreamTrack;
    const stream = { getTracks: vi.fn(() => [track]) } as unknown as MediaStream;
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => stream) },
    });

    class FailingRecorder {
      static isTypeSupported = vi.fn(() => true);

      constructor() {
        throw new Error("recorder unavailable");
      }
    }
    vi.stubGlobal("MediaRecorder", FailingRecorder);

    renderPage();
    await userEvent.click(screen.getByRole("button", { name: "錄音" }));

    expect(await screen.findByText("recorder unavailable")).toBeTruthy();
    expect(track.stop).toHaveBeenCalledTimes(1);
  });

  it.each<[TranscriptRecord["format"], TranscriptRecord["raw"], string]>([
    ["verbose_json", { text: "先開 API get way", segments: [{ id: 0, start: 1, end: 2, text: "先開 API get way" }] }, "json"],
    ["json", { text: "先開 API get way" }, "json"],
    ["srt", "1\r\n00:00:01,000 --> 00:00:02,000\r\n先開 API get way\r\n", "srt"],
    ["vtt", "WEBVTT\n\n00:01.000 --> 00:02.000\n先開 API get way\n", "vtt"],
    ["text", "先開 API get way", "txt"],
  ])("exports editor text and the original %s result after reopening history", async (format, raw, extension) => {
    const record: TranscriptRecord = {
      id: "take", createdAt: "2026-07-17T00:00:00Z", sourceName: "take.wav",
      durationSeconds: 3, format, raw, text: typeof raw === "string" ? raw : raw.text!,
    };
    saveHistory([record]);
    const download = vi.spyOn(downloads, "downloadText").mockImplementation(() => {});
    renderPage();
    await userEvent.click(screen.getByRole("button", { name: /^take\.wav/ }));
    const editor = screen.getByRole("textbox", { name: "轉錄內容" });
    const original = { name: /下載原始/ };
    if (format === "text") expect(screen.queryByRole("button", original)).toBeNull();
    const edited = "先開 API Gateway\n再繼續";
    fireEvent.change(editor, { target: { value: edited } });
    await userEvent.click(screen.getByRole("button", { name: "下載編輯框文字（TXT）" }));
    expect(download).toHaveBeenLastCalledWith(expect.stringMatching(/\.txt$/), edited);
    await userEvent.click(screen.getByRole("button", original));
    expect(download).toHaveBeenLastCalledWith(expect.stringContaining(`.${extension}`),
      typeof raw === "string" ? raw : JSON.stringify(raw, null, 2));
    fireEvent.change(editor, { target: { value: "" } });
    await userEvent.click(screen.getByRole("button", { name: "下載編輯框文字（TXT）" }));
    expect(download).toHaveBeenLastCalledWith(expect.stringMatching(/\.txt$/), "");
    expect(loadHistory()[0]).toEqual(record);
  });

  it("downloads the full manually typed draft with no original file action", async () => {
    const download = vi.spyOn(downloads, "downloadText").mockImplementation(() => {});
    renderPage();
    await userEvent.type(screen.getByRole("textbox", { name: "轉錄內容" }), "hello 世界");
    await userEvent.click(screen.getByRole("button", { name: "下載編輯框文字（TXT）" }));
    expect(download).toHaveBeenLastCalledWith(expect.stringMatching(/\.txt$/), "hello 世界");
    expect(screen.queryByRole("button", { name: /下載原始/ })).toBeNull();
  });

  it("shows an error when transcript copy is denied", async () => {
    const writeText = vi.fn(async () => {
      throw new Error("clipboard denied");
    });
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });

    const { container } = renderPage();
    const output = container.querySelector(".transcript-output");
    expect(output).toBeInstanceOf(HTMLTextAreaElement);

    await userEvent.type(output as HTMLTextAreaElement, "hello");
    await userEvent.click(screen.getByRole("button", { name: "複製" }));

    expect(writeText).toHaveBeenCalledWith("hello");
    expect(await screen.findByText("clipboard denied")).toBeTruthy();
  });
});
