import { Download, Pause, Play } from "lucide-react";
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

/**
 * Built strictly on @asharca/ui Button + InlineSlider over native HTML5 <audio>.
 * The track carries only the short label and the live position; the total
 * length sits outside the track so neither is truncated on narrow widths.
 */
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
  const [duration, setDuration] = useState(durationHint > 0 ? durationHint : 0);

  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(durationHint > 0 ? durationHint : 0);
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

  const maxSec = Math.max(1, Math.ceil(duration));
  const controlSize = compact ? "size-8" : "size-9";

  return (
    <div className={cn("flex w-full min-w-0 items-center gap-2", className)}>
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
        variant={playing ? "primary" : "secondary"}
        size="icon"
        aria-label={playing ? `暂停${label}` : `播放${label}`}
        onClick={togglePlay}
        className={cn(controlSize, "shrink-0 rounded-full")}
      >
        {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
      </Button>

      <div className="min-w-0 flex-1">
        <InlineSlider
          label={label}
          aria-label={`${label}播放进度`}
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
        />
      </div>

      <span
        className="shrink-0 text-xs tabular-nums text-muted-foreground"
        aria-label={duration > 0 ? `总时长 ${formatSec(duration)}` : "总时长未知"}
      >
        {duration > 0 ? formatSec(duration) : "--:--"}
      </span>

      {downloadHref && (
        <ButtonLink
          href={downloadHref}
          download
          variant="ghost"
          size="icon"
          aria-label={`下载${label}`}
          title={`下载${label}`}
          className={cn(controlSize, "shrink-0 rounded-full")}
        >
          <Download className="size-3.5" />
        </ButtonLink>
      )}
    </div>
  );
}
