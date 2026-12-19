import { fireEvent, render, screen } from "@testing-library/react";
import type * as ReactModule from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

type SpeakTextOptions = {
  text: string;
  voiceURI: string;
  rate: number;
  pitch: number;
  onEnd: () => void;
  onError: (message: string) => void;
};

const stateProbe = vi.hoisted(() => ({
  unmounted: false,
  lateSetState: vi.fn(),
}));

const speechMock = vi.hoisted(() => ({
  loadVoices: vi.fn<() => Promise<SpeechSynthesisVoice[]>>(),
  speakText: vi.fn<(options: SpeakTextOptions) => void>(),
}));

vi.mock("react", async (importOriginal) => {
  const actual = await importOriginal<typeof ReactModule>();
  return {
    ...actual,
    useState<T>(
      initialState: T | (() => T),
    ): [T, ReactModule.Dispatch<ReactModule.SetStateAction<T>>] {
      const [value, setValue] = actual.useState(initialState);
      const guardedSetValue: ReactModule.Dispatch<ReactModule.SetStateAction<T>> = (next) => {
        if (stateProbe.unmounted) {
          stateProbe.lateSetState();
        }
        setValue(next);
      };
      return [value, guardedSetValue];
    },
  };
});

vi.mock("./lib/speech", () => speechMock);

import App from "./App";

function renderTestPage() {
  window.history.replaceState(null, "", "#test");
  return render(<App />);
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

describe("App voice loading lifecycle", () => {
  const originalMediaDevices = Object.getOwnPropertyDescriptor(navigator, "mediaDevices");
  const originalClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");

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
    stateProbe.unmounted = false;
    stateProbe.lateSetState.mockClear();
    speechMock.loadVoices.mockReset();
    speechMock.speakText.mockReset();
    vi.unstubAllGlobals();
  });

  it("ignores voice loading that resolves after unmount", async () => {
    const pendingVoices = deferred<SpeechSynthesisVoice[]>();
    speechMock.loadVoices.mockReturnValueOnce(pendingVoices.promise);

    const { unmount } = renderTestPage();
    expect(speechMock.loadVoices).toHaveBeenCalledOnce();

    stateProbe.unmounted = true;
    unmount();
    pendingVoices.resolve([
      {
        voiceURI: "voice-1",
        name: "Voice 1",
        lang: "en-US",
      } as SpeechSynthesisVoice,
    ]);
    await pendingVoices.promise;
    await Promise.resolve();

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("ignores speech callbacks after unmount", async () => {
    speechMock.loadVoices.mockResolvedValueOnce([
      {
        voiceURI: "voice-1",
        name: "Voice 1",
        lang: "en-US",
      } as SpeechSynthesisVoice,
    ]);

    const { unmount } = renderTestPage();
    await screen.findByRole("option", { name: "Voice 1 (en-US)" });
    fireEvent.change(screen.getByLabelText("文字"), { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "播放" }));
    expect(speechMock.speakText).toHaveBeenCalledOnce();

    const options = speechMock.speakText.mock.calls[0][0];
    stateProbe.unmounted = true;
    unmount();
    options.onEnd();
    options.onError("late speech error");

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("stops media streams that resolve after unmount", async () => {
    const pendingStream = deferred<MediaStream>();
    const track = { stop: vi.fn() } as unknown as MediaStreamTrack;
    const stream = { getTracks: vi.fn(() => [track]) } as unknown as MediaStream;
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn(() => pendingStream.promise) },
    });

    const recorders: unknown[] = [];
    class MockRecorder {
      static isTypeSupported = vi.fn(() => true);

      constructor() {
        recorders.push(this);
      }
    }
    vi.stubGlobal("MediaRecorder", MockRecorder);
    speechMock.loadVoices.mockResolvedValueOnce([]);

    const { unmount } = renderTestPage();
    fireEvent.click(screen.getByRole("button", { name: "錄音" }));

    stateProbe.unmounted = true;
    unmount();
    pendingStream.resolve(stream);
    await pendingStream.promise;
    await Promise.resolve();

    expect(track.stop).toHaveBeenCalledOnce();
    expect(recorders).toHaveLength(0);
    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("ignores media startup errors after unmount", async () => {
    const pendingStream = deferred<MediaStream>();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn(() => pendingStream.promise) },
    });
    speechMock.loadVoices.mockResolvedValueOnce([]);

    const { unmount } = renderTestPage();
    fireEvent.click(screen.getByRole("button", { name: "錄音" }));

    stateProbe.unmounted = true;
    unmount();
    pendingStream.promise.catch(() => undefined);
    pendingStream.reject(new Error("permission denied"));
    await Promise.resolve();
    await Promise.resolve();

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("ignores transcription results that resolve after unmount", async () => {
    const pendingResponse = deferred<Response>();
    vi.stubGlobal("fetch", vi.fn(() => pendingResponse.promise));
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:meeting");
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    speechMock.loadVoices.mockResolvedValueOnce([]);

    const { container, unmount } = renderTestPage();
    const input = container.querySelector(".file-input");
    expect(input).toBeInstanceOf(HTMLInputElement);
    fireEvent.change(input as HTMLInputElement, {
      target: { files: [new File(["RIFF"], "meeting.wav", { type: "audio/wav" })] },
    });
    await screen.findByText("已載入 meeting.wav");
    fireEvent.click(screen.getByRole("button", { name: "轉錄" }));
    await screen.findByText("轉錄中");

    stateProbe.unmounted = true;
    unmount();
    pendingResponse.resolve(
      new Response(JSON.stringify({ text: "done" }), {
        headers: { "Content-Type": "application/json" },
      }),
    );
    await pendingResponse.promise;
    await Promise.resolve();
    await Promise.resolve();

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("ignores diagnostic results that resolve after unmount", async () => {
    const healthResponse = deferred<Response>();
    const readinessResponse = deferred<Response>();
    const modelsResponse = deferred<Response>();
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) return healthResponse.promise;
        if (url.endsWith("/ready")) return readinessResponse.promise;
        if (url.endsWith("/v1/models")) return modelsResponse.promise;
        return Promise.resolve(new Response("not found", { status: 404 }));
      }),
    );
    speechMock.loadVoices.mockResolvedValueOnce([]);

    const { unmount } = renderTestPage();
    fireEvent.click(screen.getByRole("button", { name: "連線" }));
    fireEvent.click(screen.getByRole("button", { name: "檢查服務" }));
    expect(screen.getAllByText("檢查服務").length).toBeGreaterThan(0);

    stateProbe.unmounted = true;
    unmount();
    healthResponse.resolve(new Response(JSON.stringify({ status: "ok", model: "mock_asr", version: "dev" })));
    readinessResponse.resolve(
      new Response(
        JSON.stringify({
          status: "ok",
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
    modelsResponse.resolve(
      new Response(
        JSON.stringify({
          object: "list",
          data: [{ id: "mock_asr", object: "model", owned_by: "capswriter-offline", created: 0 }],
        }),
      ),
    );
    await Promise.all([healthResponse.promise, readinessResponse.promise, modelsResponse.promise]);
    await Promise.resolve();
    await Promise.resolve();

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("ignores clipboard copy results after unmount", async () => {
    const pendingCopy = deferred<void>();
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: vi.fn(() => pendingCopy.promise) },
    });
    speechMock.loadVoices.mockResolvedValueOnce([]);

    const { container, unmount } = renderTestPage();
    const output = container.querySelector(".transcript-output");
    expect(output).toBeInstanceOf(HTMLTextAreaElement);
    fireEvent.change(output as HTMLTextAreaElement, { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "複製" }));

    stateProbe.unmounted = true;
    unmount();
    pendingCopy.resolve(undefined);
    await pendingCopy.promise;
    await Promise.resolve();

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });

  it("ignores clipboard copy errors after unmount", async () => {
    const pendingCopy = deferred<void>();
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: vi.fn(() => pendingCopy.promise) },
    });
    speechMock.loadVoices.mockResolvedValueOnce([]);

    const { container, unmount } = renderTestPage();
    const output = container.querySelector(".transcript-output");
    expect(output).toBeInstanceOf(HTMLTextAreaElement);
    fireEvent.change(output as HTMLTextAreaElement, { target: { value: "hello" } });
    fireEvent.click(screen.getByRole("button", { name: "複製" }));

    stateProbe.unmounted = true;
    unmount();
    pendingCopy.promise.catch(() => undefined);
    pendingCopy.reject(new Error("clipboard denied"));
    await Promise.resolve();
    await Promise.resolve();

    expect(stateProbe.lateSetState).not.toHaveBeenCalled();
  });
});
