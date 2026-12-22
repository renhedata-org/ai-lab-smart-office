import { Check, ImageOff, Pencil, RefreshCw, Trash2, Undo2, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Button } from "@/components/motion/button/base";
import { Input } from "@/components/motion/input";
import {
  api,
  channelLabel,
  type ChannelItem,
  type IgnoreZone,
  type SafetyChannelZones,
  type SafetyWatchZone,
} from "@/lib/api";
import { cn } from "@/lib/utils";

type DrawMode = "trophy" | "desk" | "fire_ignore";
type Point = [number, number];
type ContentBox = { left: number; top: number; width: number; height: number };

const CLOSE_HIT_MOUSE_PX = 14;
const CLOSE_HIT_TOUCH_PX = 24;
const MAX_ZONES = 20;
const MAX_POINTS = 32;

const MODE_META: Record<
  DrawMode,
  { label: string; short: string; stroke: string; fill: string; hint: string }
> = {
  trophy: {
    label: "奖杯/展架守护区",
    short: "奖杯架",
    stroke: "stroke-amber-500",
    fill: "fill-amber-500/20",
    hint: "物品缺失或倾倒持续 6 秒后告警，自动适应灯光变化（适用于 D2 奖牌/奖杯展示架）",
  },
  desk: {
    label: "桌面/台面守护区",
    short: "桌面区",
    stroke: "stroke-sky-500",
    fill: "fill-sky-500/20",
    hint: "排除人体后检测台面物品快速垂直下落",
  },
  fire_ignore: {
    label: "防火屏蔽区",
    short: "防火屏蔽",
    stroke: "stroke-destructive",
    fill: "fill-destructive/20",
    hint: "屏蔽暖色灯具、鱼池、消防栓箱、水汽等固定误报源",
  },
};

interface SafetyRoiEditorProps {
  channels: ChannelItem[];
  zonesByChannel: Record<string, SafetyChannelZones>;
  onChange: (next: Record<string, SafetyChannelZones>) => void;
  onToast: (title: string, status?: "info" | "success" | "error") => void;
}

export function SafetyRoiEditor({
  channels,
  zonesByChannel,
  onChange,
  onToast,
}: SafetyRoiEditorProps) {
  const [selectedCh, setSelectedCh] = useState<number>(() => channels[1]?.channel_id ?? channels[0]?.channel_id ?? 2);
  const [mode, setMode] = useState<DrawMode>("trophy");
  const [zoneName, setZoneName] = useState("");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<Point[]>([]);
  const [snapshotNonce, setSnapshotNonce] = useState(() => Date.now());
  const [imgError, setImgError] = useState(false);
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [contentBox, setContentBox] = useState<ContentBox | null>(null);
  const [resetting, setResetting] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const chKey = String(selectedCh);
  const currentChannel = channels.find((c) => c.channel_id === selectedCh);
  const chZones: SafetyChannelZones = zonesByChannel[chKey] ?? {
    fire_ignore_zones: [],
    watch_zones: [],
  };

  useEffect(() => {
    setDraft([]);
    setEditing(false);
    setImgError(false);
    setMode(selectedCh === 2 ? "trophy" : "desk");
  }, [selectedCh]);

  const snapshotSrc = `/api/channels/${selectedCh}/snapshot.jpg?live=1&t=${snapshotNonce}`;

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

  const updateChannelZones = useCallback(
    (updater: (prev: SafetyChannelZones) => SafetyChannelZones) => {
      const prev = zonesByChannel[chKey] ?? { fire_ignore_zones: [], watch_zones: [] };
      onChange({ ...zonesByChannel, [chKey]: updater(prev) });
    },
    [chKey, onChange, zonesByChannel],
  );

  const commitDraft = useCallback(() => {
    if (draft.length < 3) {
      onToast("区域至少需要 3 个顶点", "error");
      return;
    }
    const pts: IgnoreZone = draft;
    updateChannelZones((prev) => {
      if (mode === "fire_ignore") {
        if (prev.fire_ignore_zones.length >= MAX_ZONES) {
          onToast(`防火屏蔽区最多 ${MAX_ZONES} 个`, "error");
          return prev;
        }
        return { ...prev, fire_ignore_zones: [...prev.fire_ignore_zones, pts] };
      }
      if (prev.watch_zones.length >= MAX_ZONES) {
        onToast(`守护区最多 ${MAX_ZONES} 个`, "error");
        return prev;
      }
      const fallbackName = mode === "trophy" ? `D${selectedCh} 奖杯/展架区` : `D${selectedCh} 桌面守护区`;
      const newZone: SafetyWatchZone = {
        name: zoneName.trim() || fallbackName,
        kind: mode,
        points: pts,
      };
      return { ...prev, watch_zones: [...prev.watch_zones, newZone] };
    });
    setDraft([]);
    setZoneName("");
    setEditing(false);
    onToast("已添加区域，记得点击下方「保存规则与守护区」生效", "info");
  }, [draft, mode, onToast, selectedCh, updateChannelZones, zoneName]);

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
        commitDraft();
        return;
      }
    }
    if (draft.length >= MAX_POINTS) {
      onToast(`单个区域最多 ${MAX_POINTS} 个顶点，请先闭合`, "error");
      return;
    }
    const nx = Math.min(1, Math.max(0, px / rect.width));
    const ny = Math.min(1, Math.max(0, py / rect.height));
    setDraft((d) => [...d, [Number(nx.toFixed(4)), Number(ny.toFixed(4))]]);
  };

  const handleResetBaseline = async () => {
    setResetting(true);
    try {
      await api.resetSafetyBaseline(selectedCh);
      onToast(`已重置 D${selectedCh} 展架/桌面守护基线`, "success");
    } catch (err) {
      onToast(err instanceof Error ? err.message : "重置基线失败", "error");
    } finally {
      setResetting(false);
    }
  };

  const W = contentBox?.width ?? 0;
  const H = contentBox?.height ?? 0;
  const toPoints = (poly: Point[]) => poly.map(([x, y]) => `${x * W},${y * H}`).join(" ");

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {channels.map((ch) => {
          const z = zonesByChannel[String(ch.channel_id)];
          const cnt = (z?.fire_ignore_zones.length ?? 0) + (z?.watch_zones.length ?? 0);
          return (
            <Button
              key={ch.channel_id}
              type="button"
              size="sm"
              variant={selectedCh === ch.channel_id ? "primary" : "secondary"}
              onClick={() => setSelectedCh(ch.channel_id)}
              className="h-7 px-2.5 text-xs"
            >
              {channelLabel(ch.channel_id, ch.name)}
              {cnt > 0 && <span className="opacity-75">({cnt})</span>}
            </Button>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-muted p-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          {(["trophy", "desk", "fire_ignore"] as DrawMode[]).map((m) => (
            <Button
              key={m}
              type="button"
              size="sm"
              variant={mode === m ? "primary" : "outline"}
              onClick={() => {
                setMode(m);
                setDraft([]);
              }}
              className="h-7 px-2.5 text-xs"
            >
              {MODE_META[m].short}
            </Button>
          ))}
          {mode !== "fire_ignore" && (
            <Input
              aria-label="区域名称"
              placeholder={mode === "trophy" ? "区域名，如 D2 奖牌展示架" : "区域名，如 工位长桌"}
              value={zoneName}
              onChange={setZoneName}
              className="w-44"
              classNames={{ field: "h-7 rounded-lg px-2 text-xs" }}
            />
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => {
              setImgError(false);
              setSnapshotNonce(Date.now());
            }}
            className="h-7 px-2 text-xs"
          >
            <RefreshCw className="size-3.5" />
            刷新抓图
          </Button>
          <Button
            type="button"
            size="sm"
            variant="secondary"
            disabled={resetting}
            onClick={handleResetBaseline}
            className="h-7 px-2.5 text-xs"
          >
            重置基线
          </Button>
        </div>
      </div>

      <p className="text-[11px] text-muted-foreground">
        {MODE_META[mode].label}：{MODE_META[mode].hint}
      </p>

      <div
        ref={containerRef}
        className={cn(
          "relative aspect-video w-full overflow-hidden rounded-xl bg-muted",
          editing && "ring-2 ring-primary",
        )}
      >
        <img
          src={snapshotSrc}
          alt={currentChannel ? channelLabel(selectedCh, currentChannel.name) : `D${selectedCh}`}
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
            画面加载失败，请点击「刷新抓图」重试
          </div>
        )}
        {contentBox && (
          <svg
            width={W}
            height={H}
            viewBox={`0 0 ${W} ${H}`}
            onClick={handleCanvasClick}
            className={cn(
              "absolute touch-manipulation select-none",
              editing ? "cursor-crosshair" : "pointer-events-none",
            )}
            style={{ left: contentBox.left, top: contentBox.top }}
          >
            {chZones.fire_ignore_zones.map((poly, idx) => {
              const cx = (poly.reduce((s, p) => s + p[0], 0) / poly.length) * W;
              const cy = (poly.reduce((s, p) => s + p[1], 0) / poly.length) * H;
              return (
                <g key={`fi-${idx}`}>
                  <polygon
                    points={toPoints(poly)}
                    className="fill-destructive/20 stroke-destructive"
                    strokeWidth={2}
                    strokeDasharray="6 4"
                    strokeLinejoin="round"
                  />
                  <text
                    x={cx}
                    y={cy}
                    textAnchor="middle"
                    dominantBaseline="central"
                    className="fill-destructive-foreground stroke-destructive"
                    fontSize={11}
                    fontWeight={700}
                    paintOrder="stroke"
                    strokeWidth={3}
                  >
                    防火屏蔽 {idx + 1}
                  </text>
                </g>
              );
            })}

            {chZones.watch_zones.map((z, idx) => {
              const isTrophy = z.kind === "trophy";
              const cx = (z.points.reduce((s, p) => s + p[0], 0) / z.points.length) * W;
              const cy = (z.points.reduce((s, p) => s + p[1], 0) / z.points.length) * H;
              return (
                <g key={`wz-${idx}`}>
                  <polygon
                    points={toPoints(z.points)}
                    className={isTrophy ? "fill-amber-500/20 stroke-amber-500" : "fill-sky-500/20 stroke-sky-500"}
                    strokeWidth={2}
                    strokeLinejoin="round"
                  />
                  <text
                    x={cx}
                    y={cy}
                    textAnchor="middle"
                    dominantBaseline="central"
                    className={cn(
                      "fill-background",
                      isTrophy ? "stroke-amber-600" : "stroke-sky-600",
                    )}
                    fontSize={11}
                    fontWeight={700}
                    paintOrder="stroke"
                    strokeWidth={3}
                  >
                    {z.name}
                  </text>
                </g>
              );
            })}

            {draft.length > 0 && (
              <>
                <polyline
                  points={toPoints(draft)}
                  className={cn(MODE_META[mode].stroke, draft.length >= 3 ? MODE_META[mode].fill : "fill-none")}
                  strokeWidth={2}
                  strokeDasharray="6 4"
                />
                {draft.map(([x, y], idx) => (
                  <circle
                    key={idx}
                    cx={x * W}
                    cy={y * H}
                    r={idx === 0 && draft.length >= 3 ? 7 : 4}
                    className="fill-primary stroke-background"
                    strokeWidth={1.5}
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
          size="sm"
          variant={editing ? "primary" : "secondary"}
          onClick={() => {
            if (editing) setDraft([]);
            setEditing((v) => !v);
          }}
          className="h-8 rounded-lg px-2.5 text-xs"
        >
          <Pencil className="size-3.5" />
          {editing ? "取消绘制" : `绘制${MODE_META[mode].short}`}
        </Button>
        {editing && (
          <>
            <Button
              type="button"
              size="sm"
              variant="secondary"
              disabled={draft.length < 3}
              onClick={commitDraft}
              className="h-8 rounded-lg px-2.5 text-xs"
            >
              <Check className="size-3.5" />
              闭合区域
            </Button>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              disabled={draft.length === 0}
              onClick={() => setDraft((d) => d.slice(0, -1))}
              className="h-8 rounded-lg px-2.5 text-xs"
            >
              <Undo2 className="size-3.5" />
              撤销
            </Button>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              disabled={draft.length === 0}
              onClick={() => setDraft([])}
              className="h-8 rounded-lg px-2.5 text-xs"
            >
              <X className="size-3.5" />
              清空草稿
            </Button>
          </>
        )}
        <span className="text-[11px] text-muted-foreground">
          {editing
            ? draft.length < 3
              ? `点击画面添加顶点（已选 ${draft.length} 个，至少 3 个）`
              : `已选 ${draft.length} 个顶点，点击首个圆点或「闭合区域」完成`
            : `当前通道：${chZones.watch_zones.length} 个守护区 · ${chZones.fire_ignore_zones.length} 个防火屏蔽区`}
        </span>
      </div>

      {(chZones.watch_zones.length > 0 || chZones.fire_ignore_zones.length > 0) && (
        <ul className="flex flex-wrap gap-1.5">
          {chZones.watch_zones.map((z, idx) => (
            <li
              key={`w-${idx}`}
              className="flex items-center gap-1.5 rounded-lg bg-muted py-0.5 pr-0.5 pl-2 text-[11px]"
            >
              <span
                className={cn(
                  "size-2 rounded-full",
                  z.kind === "trophy" ? "bg-amber-500" : "bg-sky-500",
                )}
              />
              <span>
                {z.kind === "trophy" ? "奖杯架" : "桌面"} · {z.name}
              </span>
              <Button
                type="button"
                size="icon"
                variant="ghost"
                aria-label={`删除 ${z.name}`}
                onClick={() =>
                  updateChannelZones((prev) => ({
                    ...prev,
                    watch_zones: prev.watch_zones.filter((_, i) => i !== idx),
                  }))
                }
                className="size-6 rounded-md text-muted-foreground hover:text-destructive"
              >
                <Trash2 className="size-3" />
              </Button>
            </li>
          ))}
          {chZones.fire_ignore_zones.map((_, idx) => (
            <li
              key={`f-${idx}`}
              className="flex items-center gap-1.5 rounded-lg bg-muted py-0.5 pr-0.5 pl-2 text-[11px]"
            >
              <span className="size-2 rounded-full bg-destructive" />
              <span>防火屏蔽 {idx + 1}</span>
              <Button
                type="button"
                size="icon"
                variant="ghost"
                aria-label={`删除防火屏蔽 ${idx + 1}`}
                onClick={() =>
                  updateChannelZones((prev) => ({
                    ...prev,
                    fire_ignore_zones: prev.fire_ignore_zones.filter((_, i) => i !== idx),
                  }))
                }
                className="size-6 rounded-md text-muted-foreground hover:text-destructive"
              >
                <Trash2 className="size-3" />
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
