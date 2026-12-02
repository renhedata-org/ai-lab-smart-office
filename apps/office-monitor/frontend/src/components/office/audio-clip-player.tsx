import { Download, Pause, Play, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button, ButtonLink } from "@/components/motion/button/base";
import { InlineSlider } from "@/components/motion/range-slider-inline";
import { cn } from "@/lib/utils";

interface AudioClipPlayerProps {
  src: string;
  downloadHref?: string;
  label?: string;
  durationHint?: number;
  compact?: boolean;
  className?: string;
}

function formatSec(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const total = Math.floor(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, "0")}`;
}

/** Built strictly on @asharca/ui Button + InlineSlider over native HTML5 <audio>. */
export function AudioClipPlayer({
  src,
  downloadHref,
  label = "录音",
  durationHint = 0,
  compact = false,
  className,
}: AudioClipPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(durationHint > 0 ? durationHint : 1);

  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(durationHint > 0 ? durationHint : 1);
  }, [src, durationHint]);

  const togglePlay = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (playing) {
      el.pause();
      setPlaying(false);
      return;
    }
    try {
      await el.play();
      setPlaying(true);
    } catch {
      setPlaying(false);
    }
  };

  const maxSec = Math.max(1, Math.ceil(duration || durationHint || 1));

  return (
    <div
      className={cn(
        "flex min-w-0 items-center gap-2 rounded-xl border border-border bg-muted/40 px-2.5 py-1.5",
        className,
      )}
    >
      <audio
        ref={audioRef}
        src={src}
        preload="none"
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
        }}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onEnded={() => {
          setPlaying(false);
          setCurrentTime(0);
        }}
        onPause={() => setPlaying(false)}
      />

      <Button
        type="button"
        variant="secondary"
        size="icon"
        aria-label={playing ? `暂停${label}` : `播放${label}`}
        onClick={togglePlay}
        className="size-7 shrink-0 rounded-full"
      >
        {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
      </Button>

      <div className="min-w-0 flex-1">
        <InlineSlider
          label={compact ? label : `${label} ${formatSec(currentTime)}/${formatSec(duration)}`}
          min={0}
          max={maxSec}
          step={0.5}
          value={Math.min(currentTime, maxSec)}
          onValueChange={(val) => {
            if (audioRef.current) {
              audioRef.current.currentTime = val;
              setCurrentTime(val);
            }
          }}
          format={(v) => formatSec(v)}
          showTicks={false}
          appearance="inline"
          className="h-7"
        />
      </div>

      {!compact && <Volume2 className="size-3.5 shrink-0 text-muted-foreground" />}

      {downloadHref && (
        <ButtonLink
          href={downloadHref}
          download
          variant="ghost"
          size="icon"
          aria-label={`下载${label}`}
          className="size-7 shrink-0 rounded-full"
        >
          <Download className="size-3.5" />
        </ButtonLink>
      )}
    </div>
  );
}
