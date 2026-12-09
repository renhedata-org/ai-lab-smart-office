import { Check, ImageOff, Pencil, RotateCcw, Save, Trash2, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import { InlineSlider } from "@/components/motion/range-slider-inline";
import { Switch } from "@/components/motion/switch";
import { api, channelLabel, type ChannelItem, type DetectionBox, type IgnoreZone } from "@/lib/api";
import { cn } from "@/lib/utils";

const MIN_CONF_LO = 0.15;
const MIN_CONF_HI = 0.8;
// Mirrors the PATCH /api/channels validation limits.
const MAX_ZONES = 20;
const MAX_POINTS = 32;
/** Hit radius around the first vertex that closes the polygon, in CSS px. */
const CLOSE_HIT_MOUSE_PX = 14;
const CLOSE_HIT_TOUCH_PX = 24;

type Point = [number, number];
type ContentBox = { left: number; top: number; width: number; height: number };

const clampConf = (v: number) => Math.min(MIN_CONF_HI, Math.max(MIN_CONF_LO, Math.round(v * 100) / 100));

function pointInPolygon(x: number, y: number, poly: IgnoreZone): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Client-side preview of the backend rule: conf >= threshold, then center-in-polygon => ignored. */
function classifyBoxes(boxes: DetectionBox[], zones: IgnoreZone[], minConf: number | null) {
  const counted: DetectionBox[] = [];
  const ignored: DetectionBox[] = [];
  for (const b of boxes) {
    if (minConf !== null && (b.conf || 0) < minConf) continue;
    const cx = (b.x1 + b.x2) / 2;
    const cy = (b.y1 + b.y2) / 2;
    if (zones.some((z) => z.length >= 3 && pointInPolygon(cx, cy, z))) ignored.push(b);
    else counted.push(b);
  }
  return { counted, ignored };
}

function sameZones(a: IgnoreZone[], b: IgnoreZone[]): boolean {
  if (a.length !== b.length) return false;
  return a.every(
    (za, i) =>
      za.length === b[i].length && za.every(([x, y], k) => x === b[i][k][0] && y === b[i][k][1]),
  );
}

interface IgnoreZoneEditorProps {
  channel: ChannelItem;
  onSaved: (channel: ChannelItem) => void;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

/**
 * "计数设置": draws counted / ignored boxes over the frame the detector saw and
 * edits the channel's ignore polygons and minimum confidence.
 */
export function IgnoreZoneEditor({ channel, onSaved, onToast }: IgnoreZoneEditorProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [contentBox, setContentBox] = useState<ContentBox | null>(null);
  const [imgError, setImgError] = useState(false);

  const [zones, setZones] = useState<IgnoreZone[]>(() => channel.ignore_zones ?? []);
  const [draft, setDraft] = useState<Point[]>([]);
  const [editing, setEditing] = useState(false);
  const [minConf, setMinConf] = useState<number | null>(() => channel.min_conf ?? null);
  const [highlightZone, setHighlightZone] = useState<number | null>(null);
  const [saveState, setSaveState] = useState<ButtonState>("idle");

  // Drafts belong to one channel; live occupancy updates of the same channel keep them.
  useEffect(() => {
    setZones(channel.ignore_zones ?? []);
    setMinConf(channel.min_conf ?? null);
    setDraft([]);
    setEditing(false);
    setHighlightZone(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [channel.channel_id]);

  // The frame the boxes were computed on; it changes only when a new sample lands.
  const snapshotSrc = `/api/channels/${channel.channel_id}/snapshot.jpg?t=${encodeURIComponent(
    channel.sampled_at || "0",
  )}`;
  useEffect(() => setImgError(false), [snapshotSrc]);

  // object-fit: contain letterboxes the frame; every normalized coordinate is
  // taken against the rendered content box, not the element box.
  useLayoutEffect(() => {
    const container = containerRef.current;
    if (!container || !natural) return;
    const measure = () => {
      const cw = container.clientWidth;
      const ch = container.clientHeight;
      if (!cw || !ch) return;
      const scale = Math.min(cw / natural.w, ch / natural.h);
      const width = natural.w * scale;
      const height = natural.h * scale;
      const next = { left: (cw - width) / 2, top: (ch - height) / 2, width, height };
      setContentBox((prev) =>
        prev &&
        Math.abs(prev.left - next.left) < 0.5 &&
        Math.abs(prev.top - next.top) < 0.5 &&
        Math.abs(prev.width - next.width) < 0.5 &&
        Math.abs(prev.height - next.height) < 0.5
          ? prev
          : next,
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(container);
    return () => observer.disconnect();
  }, [natural]);

  const savedZones = channel.ignore_zones ?? [];
  const savedMinConf = channel.min_conf ?? null;
  const dirty = draft.length > 0 || minConf !== savedMinConf || !sameZones(zones, savedZones);

  // Threshold for the preview. Switching to the global default while the
  // channel has an override leaves the global value unknown until saved.
  const previewConf = minConf ?? (savedMinConf === null ? channel.effective_min_conf : null);
  const preview = useMemo(() => {
    if (!dirty) return { counted: channel.boxes ?? [], ignored: channel.ignored_boxes ?? [] };
    const all = [...(channel.boxes ?? []), ...(channel.ignored_boxes ?? [])];
    const withDraft = draft.length >= 3 ? [...zones, draft] : zones;
    return classifyBoxes(all, withDraft, previewConf);
  }, [dirty, channel.boxes, channel.ignored_boxes, zones, draft, previewConf]);

  const closeDraft = useCallback(() => {
    if (draft.length < 3) {
      onToast("屏蔽区域至少需要 3 个顶点", "error");
      return;
    }
    setZones((prev) => [...prev, draft]);
    setDraft([]);
  }, [draft, onToast]);

  const undoVertex = useCallback(() => setDraft((d) => d.slice(0, -1)), []);

  const toggleEditing = () => {
    if (editing) {
      // Leaving edit mode keeps a closable draft and drops an incomplete one.
      if (draft.length >= 3) setZones((prev) => [...prev, draft]);
      setDraft([]);
    }
    setEditing((v) => !v);
  };

  const handleCanvasClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!editing) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const native = e.nativeEvent as PointerEvent;
    const hit = native.pointerType === "touch" || native.pointerType === "pen" ? CLOSE_HIT_TOUCH_PX : CLOSE_HIT_MOUSE_PX;
    if (draft.length >= 3) {
      const [fx, fy] = draft[0];
      if (Math.hypot(px - fx * rect.width, py - fy * rect.height) <= hit) {
        closeDraft();
        return;
      }
    }
    if (draft.length === 0 && zones.length >= MAX_ZONES) {
      onToast(`最多 ${MAX_ZONES} 个屏蔽区域`, "error");
      return;
    }
    if (draft.length >= MAX_POINTS) {
      onToast(`单个区域最多 ${MAX_POINTS} 个顶点，请闭合当前区域`, "error");
      return;
    }
    const nx = Math.min(1, Math.max(0, px / rect.width));
    const ny = Math.min(1, Math.max(0, py / rect.height));
    setDraft((d) => [...d, [Number(nx.toFixed(4)), Number(ny.toFixed(4))]]);
  };

  const handleCanvasKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (!editing) return;
    if (e.key === "Enter") {
      e.preventDefault();
      closeDraft();
    } else if (e.key === "Backspace" || ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z")) {
      e.preventDefault();
      undoVertex();
    } else if (e.key === "Escape" && draft.length > 0) {
      // Cancel the current polygon only; the modal must not close.
      e.preventDefault();
      e.stopPropagation();
      setDraft([]);
    }
  };

  const handleReset = () => {
    setZones(savedZones);
    setMinConf(savedMinConf);
    setDraft([]);
  };

  const handleSave = async () => {
    const nextZones = draft.length >= 3 ? [...zones, draft] : zones;
    setSaveState("loading");
    try {
      const updated = await api.patchChannel(channel.channel_id, {
        ignore_zones: nextZones,
        min_conf: minConf,
      });
      onSaved(updated);
      setZones(updated.ignore_zones ?? nextZones);
      setMinConf(updated.min_conf !== undefined ? updated.min_conf : minConf);
      setDraft([]);
      setEditing(false);
      setSaveState("success");
      onToast(`${channelLabel(channel.channel_id, channel.name)} 计数设置已保存`, "success");
    } catch (err) {
      setSaveState("error");
      onToast(err instanceof Error ? err.message : "保存计数设置失败", "error");
    } finally {
      window.setTimeout(() => setSaveState("idle"), 1500);
    }
  };

  const W = contentBox?.width ?? 0;
  const H = contentBox?.height ?? 0;
  const toPoints = (poly: Point[]) => poly.map(([x, y]) => `${x * W},${y * H}`).join(" ");
  const sliderValue = clampConf(minConf ?? channel.effective_min_conf ?? 0.25);
  const label = channelLabel(channel.channel_id, channel.name);

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 tabular-nums">
          <AnimatedBadge status="success" size="sm" showIcon={false}>
            计入 {preview.counted.length}
          </AnimatedBadge>
          <AnimatedBadge status="neutral" size="sm" showIcon={false}>
            已屏蔽 {preview.ignored.length}
          </AnimatedBadge>
          {dirty && (
            <span className="text-[11px] text-muted-foreground">预览为未保存设置；调低阈值需等下次检测才会出现新框</span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted-foreground">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2.5 w-3.5 rounded-xs border-2 border-success" />
            计入
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2.5 w-3.5 rounded-xs border-2 border-dashed border-muted-foreground" />
            已屏蔽
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2.5 w-3.5 rounded-xs border border-destructive bg-destructive/30" />
            屏蔽区域
          </span>
        </div>
      </div>

      <div
        ref={containerRef}
        className={cn(
          "relative aspect-video w-full overflow-hidden rounded-xl bg-muted",
          editing && "ring-2 ring-primary",
        )}
      >
        <img
          src={snapshotSrc}
          alt={`${label} 检测画面`}
          decoding="async"
          draggable={false}
          onLoad={(e) => {
            const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
            if (w && h) setNatural((prev) => (prev && prev.w === w && prev.h === h ? prev : { w, h }));
          }}
          onError={() => setImgError(true)}
          className="absolute inset-0 h-full w-full select-none object-contain"
        />
        {imgError && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-xs text-muted-foreground">
            <ImageOff className="size-6" />
            画面加载失败，请稍后重试
          </div>
        )}
        {contentBox && (
          <svg
            role={editing ? "application" : "img"}
            aria-label={
              editing
                ? "屏蔽区域编辑画布：点击添加顶点，点击第一个顶点或按 Enter 闭合，Backspace 撤销，Esc 取消当前区域"
                : `${label} 检测框与屏蔽区域`
            }
            tabIndex={editing ? 0 : -1}
            width={W}
            height={H}
            viewBox={`0 0 ${W} ${H}`}
            onClick={handleCanvasClick}
            onKeyDown={handleCanvasKeyDown}
            className={cn(
              "absolute touch-manipulation select-none outline-none",
              editing ? "cursor-crosshair" : "pointer-events-none",
            )}
            style={{ left: contentBox.left, top: contentBox.top }}
          >
            {zones.map((zone, idx) => {
              const cx = (zone.reduce((s, p) => s + p[0], 0) / zone.length) * W;
              const cy = (zone.reduce((s, p) => s + p[1], 0) / zone.length) * H;
              const hl = highlightZone === idx;
              return (
                <g key={idx}>
                  <polygon
                    points={toPoints(zone)}
                    className={cn("stroke-destructive", hl ? "fill-destructive/40" : "fill-destructive/20")}
                    strokeWidth={hl ? 3 : 2}
                    strokeLinejoin="round"
                  />
                  <text
                    x={cx}
                    y={cy}
                    textAnchor="middle"
                    dominantBaseline="central"
                    className="fill-destructive-foreground stroke-destructive"
                    fontSize={14}
                    fontWeight={700}
                    paintOrder="stroke"
                    strokeWidth={3}
                  >
                    {idx + 1}
                  </text>
                </g>
              );
            })}

            {preview.ignored.map((b, idx) => (
              <rect
                key={`ig${idx}`}
                x={b.x1 * W}
                y={b.y1 * H}
                width={Math.max(2, (b.x2 - b.x1) * W)}
                height={Math.max(2, (b.y2 - b.y1) * H)}
                className="fill-muted-foreground/10 stroke-muted-foreground"
                strokeWidth={1.5}
                strokeDasharray="6 4"
                rx={3}
              />
            ))}
            {preview.counted.map((b, idx) => (
              <g key={`c${idx}`}>
                <rect
                  x={b.x1 * W}
                  y={b.y1 * H}
                  width={Math.max(2, (b.x2 - b.x1) * W)}
                  height={Math.max(2, (b.y2 - b.y1) * H)}
                  className="fill-success/15 stroke-success"
                  strokeWidth={2}
                  rx={3}
                />
                <text
                  x={b.x1 * W + 3}
                  y={Math.max(11, b.y1 * H - 4)}
                  className="fill-success stroke-foreground dark:stroke-background"
                  fontSize={11}
                  fontWeight={700}
                  paintOrder="stroke"
                  strokeWidth={3}
                >
                  {Math.round((b.conf || 0) * 100)}%
                </text>
              </g>
            ))}

            {draft.length > 0 && (
              <>
                <polyline
                  points={toPoints(draft)}
                  className={cn("stroke-warning", draft.length >= 3 ? "fill-warning/15" : "fill-none")}
                  strokeWidth={2}
                  strokeDasharray="6 4"
                  strokeLinejoin="round"
                />
                {draft.map(([x, y], idx) => (
                  <circle
                    key={idx}
                    cx={x * W}
                    cy={y * H}
                    r={idx === 0 && draft.length >= 3 ? 8 : 4.5}
                    className={cn("fill-warning", idx === 0 && draft.length >= 3 ? "stroke-background" : "stroke-none")}
                    strokeWidth={2}
                  />
                ))}
              </>
            )}
          </svg>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <Button
          type="button"
          variant={editing ? "primary" : "secondary"}
          size="sm"
          aria-pressed={editing}
          onClick={toggleEditing}
          className="h-8 rounded-lg px-2.5 text-xs"
        >
          <Pencil className="size-3.5" />
          {editing ? "退出编辑" : "编辑屏蔽区域"}
        </Button>
        {editing && (
          <>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              disabled={draft.length < 3}
              onClick={closeDraft}
              className="h-8 rounded-lg px-2.5 text-xs"
            >
              <Check className="size-3.5" />
              完成
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={draft.length === 0}
              onClick={undoVertex}
              className="h-8 rounded-lg px-2.5 text-xs"
            >
              <Undo2 className="size-3.5" />
              撤销
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={draft.length === 0}
              onClick={() => setDraft([])}
              className="h-8 rounded-lg px-2.5 text-xs"
            >
              <X className="size-3.5" />
              放弃当前区域
            </Button>
          </>
        )}
        <span aria-live="polite" className="text-[11px] text-muted-foreground">
          {editing
            ? draft.length === 0
              ? "在画面上点击开始绘制新的屏蔽区域"
              : draft.length < 3
                ? `已添加 ${draft.length} 个顶点，至少需要 3 个`
                : `已添加 ${draft.length} 个顶点，点击第一个顶点或「完成」闭合`
            : `${zones.length} 个屏蔽区域：中心点落在区域内的人形框不计入人数`}
        </span>
      </div>

      {zones.length > 0 && (
        <ul className="flex flex-wrap gap-1.5" aria-label="屏蔽区域列表">
          {zones.map((zone, idx) => (
            <li
              key={idx}
              onMouseEnter={() => setHighlightZone(idx)}
              onMouseLeave={() => setHighlightZone(null)}
              className="flex items-center gap-1 rounded-lg bg-muted py-0.5 pr-0.5 pl-2 text-[11px] tabular-nums"
            >
              <span>
                区域 {idx + 1} · {zone.length} 点
              </span>
              <Button
                type="button"
                variant="ghost"
                size="icon"
                aria-label={`删除屏蔽区域 ${idx + 1}`}
                onFocus={() => setHighlightZone(idx)}
                onBlur={() => setHighlightZone(null)}
                onClick={() => {
                  setZones((prev) => prev.filter((_, i) => i !== idx));
                  setHighlightZone(null);
                }}
                className="size-6 rounded-md text-muted-foreground hover:text-destructive"
              >
                <Trash2 className="size-3" />
              </Button>
            </li>
          ))}
        </ul>
      )}

      <div className="space-y-2 rounded-xl bg-muted p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-medium">最低置信度</span>
          <span className="text-muted-foreground">
            当前生效 {channel.effective_min_conf?.toFixed(2) ?? "--"}
            {savedMinConf === null ? "（全局默认）" : "（本通道覆盖）"}
          </span>
        </div>
        <InlineSlider
          label="阈值"
          min={MIN_CONF_LO}
          max={MIN_CONF_HI}
          step={0.01}
          value={sliderValue}
          disabled={minConf === null}
          onValueChange={(v) => setMinConf(clampConf(v))}
          format={(v) => v.toFixed(2)}
          showTicks={false}
          className="bg-background"
          aria-label="最低置信度"
        />
        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          <Switch
            checked={minConf === null}
            onCheckedChange={(on) =>
              setMinConf(on ? null : clampConf(channel.effective_min_conf ?? 0.25))
            }
            ariaLabel="使用全局默认置信度"
            className="origin-left scale-75"
          />
          <span>
            使用全局默认
            {savedMinConf === null && channel.effective_min_conf !== undefined
              ? `（${channel.effective_min_conf.toFixed(2)}）`
              : ""}
          </span>
        </label>
      </div>

      <div className="flex flex-wrap items-center justify-end gap-2">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={!dirty || saveState === "loading"}
          onClick={handleReset}
          className="h-8 rounded-lg px-2.5 text-xs"
        >
          <RotateCcw className="size-3.5" />
          还原
        </Button>
        <StatefulButton
          size="sm"
          state={saveState}
          disabled={!dirty && saveState === "idle"}
          loadingText="保存中..."
          successText="已保存"
          errorText="失败"
          icon={<Save className="size-3.5" />}
          onClick={handleSave}
        >
          保存
        </StatefulButton>
      </div>
    </div>
  );
}
