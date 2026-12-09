import { RefreshCw, VideoOff, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/motion/button/base";
import { Loader } from "@/components/motion/loader";
import { cn } from "@/lib/utils";

export type VideoPlayerStatus = "connecting" | "playing" | "paused" | "ended" | "error";

interface Fmp4VideoPlayerProps {
  src: string;
  mode: "live" | "playback";
  hasAudio?: boolean;
  muted?: boolean;
  paused?: boolean;
  poster?: string;
  reloadKey?: number;
  className?: string;
  videoClassName?: string;
  onStatusChange?: (status: VideoPlayerStatus) => void;
  onTimeUpdate?: (sec: number) => void;
  onEnded?: () => void;
}

function selectMimeType(MSE: typeof MediaSource, hasAudio: boolean): string | null {
  const candidates = hasAudio
    ? [
        'video/mp4; codecs="avc1.42c01f, mp4a.40.2"',
        'video/mp4; codecs="avc1.42E01F, mp4a.40.2"',
        'video/mp4; codecs="avc1.42c01f"',
        "video/mp4",
      ]
    : [
        'video/mp4; codecs="avc1.42c01f"',
        'video/mp4; codecs="avc1.42E01F"',
        "video/mp4",
      ];
  for (const mime of candidates) {
    if (MSE.isTypeSupported(mime)) return mime;
  }
  return null;
}

export function Fmp4VideoPlayer({
  src,
  mode,
  hasAudio = false,
  muted = true,
  paused = false,
  poster,
  reloadKey = 0,
  className,
  videoClassName,
  onStatusChange,
  onTimeUpdate,
  onEnded,
}: Fmp4VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pausedRef = useRef(paused);
  const mutedRef = useRef(muted);
  const onStatusRef = useRef(onStatusChange);
  const onTimeRef = useRef(onTimeUpdate);
  const onEndedRef = useRef(onEnded);

  pausedRef.current = paused;
  mutedRef.current = muted;
  onStatusRef.current = onStatusChange;
  onTimeRef.current = onTimeUpdate;
  onEndedRef.current = onEnded;

  const [status, setStatus] = useState<VideoPlayerStatus>("connecting");
  const [errorMsg, setErrorMsg] = useState("");
  const [autoplayMutedHint, setAutoplayMutedHint] = useState(false);
  const [retrySeq, setRetrySeq] = useState(0);

  const updateStatus = (next: VideoPlayerStatus) => {
    setStatus(next);
    onStatusRef.current?.(next);
  };

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.muted = muted;
    if (!muted) {
      setAutoplayMutedHint(false);
    }
  }, [muted]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (paused) {
      video.pause();
      if (status === "playing") {
        updateStatus("paused");
      }
    } else if (status === "paused") {
      video
        .play()
        .then(() => updateStatus("playing"))
        .catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paused]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !src) return;

    const w = window as unknown as {
      MediaSource?: typeof MediaSource;
      ManagedMediaSource?: typeof MediaSource;
    };
    const MSE = w.MediaSource ?? w.ManagedMediaSource;
    if (!MSE) {
      setErrorMsg("当前浏览器不支持 MediaSource 视频播放");
      updateStatus("error");
      return;
    }

    const mime = selectMimeType(MSE, hasAudio);
    if (!mime) {
      setErrorMsg("浏览器不支持 H.264 fMP4 解码");
      updateStatus("error");
      return;
    }

    let disposed = false;
    let reconnectTimer: number | null = null;
    const abortController = new AbortController();
    const queue: Uint8Array[] = [];
    let ms: MediaSource | null = null;
    let sb: SourceBuffer | null = null;
    let objectUrl = "";
    let streamDone = false;
    let receivedBytes = 0;
    let playStarted = false;

    setErrorMsg("");
    setAutoplayMutedHint(false);
    updateStatus("connecting");

    const scheduleReconnect = () => {
      if (disposed || mode !== "live") return;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      reconnectTimer = window.setTimeout(() => {
        if (!disposed) setRetrySeq((n) => n + 1);
      }, 2000);
    };

    const tryStartPlayback = () => {
      if (disposed || playStarted || pausedRef.current) return;
      playStarted = true;
      video.muted = mutedRef.current;
      video
        .play()
        .then(() => {
          if (!disposed) updateStatus("playing");
        })
        .catch(() => {
          if (disposed) return;
          if (!video.muted) {
            video.muted = true;
            setAutoplayMutedHint(true);
            video
              .play()
              .then(() => {
                if (!disposed) updateStatus("playing");
              })
              .catch(() => {});
          }
        });
    };

    const finishStreamIfReady = () => {
      if (!streamDone || !ms || !sb || sb.updating || queue.length > 0) return;
      if (receivedBytes === 0) {
        setErrorMsg(mode === "playback" ? "该时段暂无录像或设备响应超时" : "视频流暂无数据");
        updateStatus("error");
        scheduleReconnect();
        return;
      }
      if (ms.readyState === "open") {
        try {
          ms.endOfStream();
        } catch {
          // ignore if already ended
        }
      }
      if (mode === "live") {
        scheduleReconnect();
      }
    };

    const pumpQueue = () => {
      if (disposed || !ms || !sb || ms.readyState !== "open" || sb.updating) return;

      if (mode === "live" && video.buffered.length > 0) {
        const bufStart = video.buffered.start(0);
        const bufEnd = video.buffered.end(video.buffered.length - 1);
        if (bufEnd - bufStart > 16) {
          try {
            sb.remove(bufStart, bufEnd - 10);
            return;
          } catch {
            // ignore eviction error
          }
        }
        if (!video.paused && !pausedRef.current && bufEnd - video.currentTime > 3.5) {
          try {
            video.currentTime = Math.max(bufStart, bufEnd - 0.6);
          } catch {
            // ignore seek clamp
          }
        }
      }

      if (queue.length > 0) {
        const nextChunk = queue.shift()!;
        try {
          const copy = new Uint8Array(nextChunk.byteLength);
          copy.set(nextChunk);
          sb.appendBuffer(copy);
        } catch (err) {
          const domErr = err as DOMException;
          if (domErr?.name === "QuotaExceededError" && video.buffered.length > 0) {
            queue.unshift(nextChunk);
            const bufStart = video.buffered.start(0);
            const safeEnd = Math.max(bufStart + 1, video.currentTime - 15);
            if (safeEnd > bufStart) {
              try {
                sb.remove(bufStart, safeEnd);
                return;
              } catch {
                // fall through
              }
            }
          }
          if (!disposed) {
            setErrorMsg("视频缓冲区写入失败");
            updateStatus("error");
            scheduleReconnect();
          }
        }
      } else {
        finishStreamIfReady();
      }
    };

    ms = new MSE();
    if (w.ManagedMediaSource && ms instanceof w.ManagedMediaSource) {
      video.disableRemotePlayback = true;
    }
    objectUrl = URL.createObjectURL(ms);
    video.src = objectUrl;

    ms.addEventListener(
      "sourceopen",
      async () => {
        if (disposed || !ms || ms.readyState !== "open") return;
        try {
          sb = ms.addSourceBuffer(mime);
          sb.mode = "segments";
          sb.addEventListener("updateend", () => {
            if (disposed) return;
            if (!playStarted && video.buffered.length > 0) {
              tryStartPlayback();
            }
            pumpQueue();
          });
          sb.addEventListener("error", () => {
            if (!disposed) {
              setErrorMsg("视频解码异常");
              updateStatus("error");
              scheduleReconnect();
            }
          });
        } catch {
          if (!disposed) {
            setErrorMsg("初始化视频解码器失败");
            updateStatus("error");
          }
          return;
        }

        try {
          const resp = await fetch(src, {
            credentials: "same-origin",
            signal: abortController.signal,
          });
          if (!resp.ok || !resp.body) {
            throw new Error(`HTTP ${resp.status}`);
          }
          const reader = resp.body.getReader();
          while (!disposed) {
            const { value, done } = await reader.read();
            if (done) {
              streamDone = true;
              finishStreamIfReady();
              break;
            }
            if (value && value.byteLength > 0) {
              receivedBytes += value.byteLength;
              queue.push(value);
              pumpQueue();
            }
          }
        } catch (err) {
          if (disposed || (err instanceof DOMException && err.name === "AbortError")) {
            return;
          }
          setErrorMsg(mode === "playback" ? "录像流连接中断" : "实时流重连中...");
          updateStatus("error");
          scheduleReconnect();
        }
      },
      { once: true },
    );

    return () => {
      disposed = true;
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      abortController.abort();
      queue.length = 0;
      if (ms && ms.readyState === "open") {
        try {
          if (sb && sb.updating) sb.abort();
        } catch {
          // ignore
        }
      }
      video.pause();
      video.removeAttribute("src");
      video.load();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src, mode, hasAudio, reloadKey, retrySeq]);

  return (
    <div className={cn("relative overflow-hidden bg-black", className)}>
      <video
        ref={videoRef}
        poster={poster}
        playsInline
        autoPlay
        muted={muted}
        onTimeUpdate={(e) => onTimeRef.current?.(e.currentTarget.currentTime)}
        onPlaying={() => {
          setErrorMsg("");
          updateStatus("playing");
        }}
        onEnded={() => {
          updateStatus("ended");
          onEndedRef.current?.();
        }}
        onError={() => {
          if (status !== "connecting") {
            setErrorMsg("视频播放失败");
            updateStatus("error");
          }
        }}
        className={cn("h-full w-full", videoClassName || "object-cover")}
      />

      {status === "connecting" && (
        <div
          className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 bg-background/55 text-xs text-foreground backdrop-blur-[1px]"
        >
          <Loader variant="spinner" size={24} />
          <span>{mode === "live" ? "正在接入实时流..." : "正在加载历史录像..."}</span>
        </div>
      )}

      {autoplayMutedHint && (
        <div className="absolute right-2 bottom-2 z-10">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={(e) => {
              e.stopPropagation();
              if (videoRef.current) {
                videoRef.current.muted = false;
                videoRef.current.play().catch(() => {});
              }
              setAutoplayMutedHint(false);
            }}
            className="h-7 rounded-full px-2.5 shadow-sm"
          >
            <Volume2 className="size-3.5" />
            开启声音
          </Button>
        </div>
      )}

      {status === "error" && (
        <div
          className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-background/85 px-3 text-center text-xs text-foreground backdrop-blur-sm"
        >
          <VideoOff className="size-5 text-destructive" />
          <span className="line-clamp-2 max-w-xs" title={errorMsg || "视频加载失败"}>
            {errorMsg || "视频加载失败"}
          </span>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={(e) => {
              e.stopPropagation();
              setRetrySeq((n) => n + 1);
            }}
            className="h-7 rounded-full px-3"
          >
            <RefreshCw className="size-3" />
            重新连接
          </Button>
        </div>
      )}
    </div>
  );
}
