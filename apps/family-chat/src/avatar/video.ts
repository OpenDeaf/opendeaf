export function recordCanvasToVideoBlob(
  canvas: HTMLCanvasElement,
  durationMs: number,
  start?: () => void,
  signal?: AbortSignal,
): Promise<Blob> {
  if (!canvas.captureStream || typeof MediaRecorder === "undefined")
    return Promise.reject(
      new Error("Video export is unavailable in this browser."),
    );
  if (signal?.aborted || durationMs <= 0)
    return Promise.reject(new Error("Video export cancelled."));
  const mimeType = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/mp4",
    "video/webm",
  ].find((t) => MediaRecorder.isTypeSupported(t));
  return new Promise((resolve, reject) => {
    const stream = canvas.captureStream(60);
    let recorder: MediaRecorder;
    try {
      recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop());
      reject(e);
      return;
    }
    const chunks: Blob[] = [];
    const stop = () => {
      if (recorder.state !== "inactive") recorder.stop();
    };
    const timer = setTimeout(stop, durationMs);
    const cleanup = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", stop);
      stream.getTracks().forEach((t) => t.stop());
    };
    recorder.ondataavailable = (e) => {
      if (e.data.size) chunks.push(e.data);
    };
    recorder.onstop = () => {
      cleanup();
      if (signal?.aborted || !chunks.length)
        reject(new Error("Video export interrupted."));
      else resolve(new Blob(chunks, { type: recorder.mimeType }));
    };
    recorder.onerror = () => {
      cleanup();
      reject(new Error("Video encoding failed."));
    };
    signal?.addEventListener("abort", stop, { once: true });
    try {
      recorder.start();
      start?.();
    } catch (e) {
      stop();
      cleanup();
      reject(e);
    }
  });
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob),
    a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30_000);
}
export async function shareOrDownload(
  blob: Blob,
  filename: string,
  caption?: string,
) {
  const file = new File([blob], filename, { type: blob.type });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], text: caption });
      return;
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
    }
  }
  downloadBlob(blob, filename);
}
