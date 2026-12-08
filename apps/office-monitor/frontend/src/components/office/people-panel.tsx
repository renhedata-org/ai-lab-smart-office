import {
  ArrowLeftRight,
  Camera,
  Check,
  Clock,
  DoorOpen,
  History,
  LogIn,
  LogOut,
  MapPin,
  Merge,
  Pencil,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  UserCheck,
  Users,
  Video,
} from "lucide-react";
import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatedBadge } from "@/components/motion/animated-badge";
import { AnimatedNumber } from "@/components/motion/animated-number";
import { Button } from "@/components/motion/button/base";
import { StatefulButton, type ButtonState } from "@/components/motion/button/stateful";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/motion/card";
import {
  CenterMorphModal,
  CenterMorphModalContent,
} from "@/components/motion/center-morph-modal";
import { Checkbox } from "@/components/motion/checkbox";
import { Input } from "@/components/motion/input";
import { Switch } from "@/components/motion/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/motion/tabs";
import {
  api,
  formatTimeShort,
  type ChannelItem,
  type DoorConfig,
  type DoorEventItem,
  type PeopleOverviewResponse,
  type PersonItem,
} from "@/lib/api";
import { cn } from "@/lib/utils";

interface PeoplePanelProps {
  date: string;
  channels: ChannelItem[];
  refreshSignal: number;
  onJumpToVideo: (channelId: number, isoTime: string) => void;
  onToast: ToastFn;
}

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("读取图片文件失败"));
    reader.readAsDataURL(file);
  });
}

/** Large lists render in pages; each "加载更多" appends another page. */
const LIST_PAGE_SIZE = 60;
/** Rows that scroll off-screen skip layout and paint until they come back. */
const OFFSCREEN_SKIP_CLASS = "[content-visibility:auto]";

type ToastFn = (title: string, status?: "info" | "success" | "error") => void;

function matchMethodLabel(method: string): string {
  if (method === "face") return "人脸识别";
  if (method === "reid_day") return "当日衣着 Re-ID";
  if (method === "new_unknown") return "新访客建档";
  return method || "追踪识别";
}

const PersonAvatar = memo(function PersonAvatar({ name, avatarUrl }: { name: string; avatarUrl: string }) {
  if (avatarUrl) {
    return (
      <img
        src={avatarUrl}
        alt={name}
        loading="lazy"
        decoding="async"
        className="size-12 shrink-0 rounded-xl border border-border object-cover"
      />
    );
  }
  return (
    <div className="flex size-12 shrink-0 items-center justify-center rounded-xl border border-border bg-primary/15 text-sm font-bold text-primary">
      {name.slice(0, 2)}
    </div>
  );
});

/** Inline name editor; owns its draft so typing re-renders only this card. */
function InlineRename({
  initial,
  ariaLabel,
  submitLabel,
  onSubmit,
  onCancel,
}: {
  initial: string;
  ariaLabel: string;
  submitLabel?: string;
  onSubmit: (name: string) => void;
  onCancel: () => void;
}) {
  const [value, setValue] = useState(initial);
  return (
    <div className="flex items-center gap-1">
      <Input
        aria-label={ariaLabel}
        value={value}
        onChange={setValue}
        onKeyDown={(e) => {
          if (e.key === "Enter") onSubmit(value);
          else if (e.key === "Escape") {
            e.stopPropagation();
            onCancel();
          }
        }}
        className="w-28"
        classNames={{ field: "h-7 rounded-md px-2 text-xs" }}
      />
      <Button
        type="button"
        variant="primary"
        size="sm"
        aria-label={submitLabel ? undefined : "保存名称"}
        onClick={() => onSubmit(value)}
        className="h-7 px-2 text-xs"
      >
        {submitLabel ?? <Check className="size-3" />}
      </Button>
    </div>
  );
}

/** Resolves true when the rename was saved. */
type RenameFn = (personId: number, name: string) => Promise<boolean>;

function useRenameState(personId: number, onRename: RenameFn) {
  const [editing, setEditing] = useState(false);
  const submit = async (name: string) => {
    if (!name.trim()) {
      setEditing(false);
      return;
    }
    if (await onRename(personId, name)) setEditing(false);
  };
  return { editing, setEditing, submit };
}

const InOfficeCard = memo(function InOfficeCard({
  person: p,
  doorChannelId,
  onRename,
  onTogglePresence,
  onJumpToVideo,
}: {
  person: PersonItem;
  doorChannelId: number;
  onRename: RenameFn;
  onTogglePresence: (person: PersonItem) => void;
  onJumpToVideo: (channelId: number, isoTime: string) => void;
}) {
  const rename = useRenameState(p.id, onRename);
  const arrivedAt = p.first_in_at || p.day_last_event_at;
  return (
    <div
      className={cn(
        "flex flex-col justify-between gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-3 [contain-intrinsic-size:auto_140px]",
        OFFSCREEN_SKIP_CLASS,
      )}
    >
      <div className="flex items-start gap-3">
        <PersonAvatar name={p.name} avatarUrl={p.avatar_url} />
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            {rename.editing ? (
              <InlineRename
                initial={p.name}
                ariaLabel="编辑人物名称"
                onSubmit={rename.submit}
                onCancel={() => rename.setEditing(false)}
              />
            ) : (
              <span className="truncate font-semibold text-sm">{p.name}</span>
            )}
            <AnimatedBadge status={p.is_known ? "success" : "warning"} size="sm" showIcon={false}>
              {p.is_known ? p.role : "待命名"}
            </AnimatedBadge>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
            <span className="inline-flex items-center gap-1">
              <Clock className="size-3" />
              到岗 {formatTimeShort(arrivedAt)} · 累计 {p.dwell_minutes ?? 0} 分钟
            </span>
          </div>
          {p.day_zone_name && (
            <div className="flex items-center gap-1 text-[11px] text-primary">
              <MapPin className="size-3" />
              最近区域：{p.day_zone_name} ({formatTimeShort(p.day_seen_at)})
            </div>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-2">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => rename.setEditing(true)}
          className="h-7 px-2 text-[11px]"
        >
          <Pencil className="size-3" />
          改名
        </Button>
        {arrivedAt && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onJumpToVideo(doorChannelId, arrivedAt)}
            className="h-7 px-2 text-[11px] text-primary"
          >
            <Video className="size-3" />
            回看进门
          </Button>
        )}
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onTogglePresence(p)}
          className="ml-auto h-7 px-2 text-[11px]"
        >
          <LogOut className="size-3" />
          标为已出
        </Button>
      </div>
    </div>
  );
});

const LeftTodayChip = memo(function LeftTodayChip({
  person: p,
  onTogglePresence,
}: {
  person: PersonItem;
  onTogglePresence: (person: PersonItem) => void;
}) {
  return (
    <div className="flex items-center gap-2 rounded-xl border border-border bg-muted/25 px-2.5 py-1.5 text-xs">
      <span className="font-medium">{p.name}</span>
      <span className="text-muted-foreground">
        {formatTimeShort(p.day_last_event_at)} 离开 · {p.dwell_minutes ?? 0} 分钟
      </span>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={() => onTogglePresence(p)}
        className="h-6 px-1.5 text-[11px]"
      >
        标为在场
      </Button>
    </div>
  );
});

const DoorEventRow = memo(function DoorEventRow({
  event: ev,
  onToggleDirection,
  onDelete,
  onJumpToVideo,
}: {
  event: DoorEventItem;
  onToggleDirection: (ev: DoorEventItem) => void;
  onDelete: (ev: DoorEventItem) => void;
  onJumpToVideo: (channelId: number, isoTime: string) => void;
}) {
  const thumb = ev.face_url || ev.snapshot_url;
  const scorePct = (ev.match_score * 100).toFixed(0);
  return (
    <div
      className={cn(
        "flex items-center gap-3 rounded-xl border border-border bg-muted/25 p-2.5 text-xs [contain-intrinsic-size:auto_78px]",
        OFFSCREEN_SKIP_CLASS,
      )}
    >
      {thumb ? (
        <img
          src={thumb}
          alt={ev.person_name}
          loading="lazy"
          decoding="async"
          className="size-14 shrink-0 rounded-lg border border-border object-cover"
        />
      ) : (
        <div className="flex size-14 shrink-0 items-center justify-center rounded-lg border border-border bg-muted text-muted-foreground">
          <DoorOpen className="size-5" />
        </div>
      )}

      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center gap-1.5">
          <AnimatedBadge
            status={ev.direction === "in" ? "success" : "warning"}
            size="sm"
            showIcon={false}
          >
            {ev.direction === "in" ? (
              <span className="inline-flex items-center gap-1">
                <LogIn className="size-3" /> 进入
              </span>
            ) : (
              <span className="inline-flex items-center gap-1">
                <LogOut className="size-3" /> 离开
              </span>
            )}
          </AnimatedBadge>
          <span className="font-semibold text-sm text-foreground">{ev.person_name}</span>
          {ev.match_method === "reid_guess" ? (
            <AnimatedBadge
              status="neutral"
              size="sm"
              showIcon={false}
              title="低置信度推测：按衣着相似度归到当前在场的最相似人员，请核对"
            >
              推测 ({scorePct}%)
            </AnimatedBadge>
          ) : (
            <AnimatedBadge status="info" size="sm" showIcon={false}>
              {matchMethodLabel(ev.match_method)} ({scorePct}%)
            </AnimatedBadge>
          )}
        </div>
        <div className="text-muted-foreground">
          通道 D{ev.channel_id} · {formatTimeShort(ev.event_time)}
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onToggleDirection(ev)}
          title={ev.direction === "in" ? "纠正为离开" : "纠正为进入"}
          className="h-8 rounded-lg px-2 text-xs text-muted-foreground hover:text-foreground"
        >
          <ArrowLeftRight className="size-3.5" />
          {ev.direction === "in" ? "改为离开" : "改为进入"}
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onJumpToVideo(ev.channel_id, ev.event_time)}
          className="h-8 rounded-lg px-2.5 text-xs"
        >
          <Video className="size-3.5" />
          回看录像
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onDelete(ev)}
          title="删除此条记录"
          aria-label={`删除「${ev.person_name}」的该条出入记录`}
          className="h-8 w-8 rounded-lg p-0 text-muted-foreground hover:text-destructive"
        >
          <Trash2 className="size-3.5" />
        </Button>
      </div>
    </div>
  );
});

const ProfileCard = memo(function ProfileCard({
  person: p,
  canMerge,
  onRename,
  onUploadFace,
  onTogglePresence,
  onDelete,
  onOpenMerge,
}: {
  person: PersonItem;
  canMerge: boolean;
  onRename: RenameFn;
  onUploadFace: (personId: number) => void;
  onTogglePresence: (person: PersonItem) => void;
  onDelete: (person: PersonItem) => void;
  onOpenMerge: (person: PersonItem) => void;
}) {
  const rename = useRenameState(p.id, onRename);
  return (
    <div
      className={cn(
        "flex flex-col justify-between gap-3 rounded-xl border border-border bg-muted/25 p-3.5 text-xs [contain-intrinsic-size:auto_170px]",
        OFFSCREEN_SKIP_CLASS,
      )}
    >
      <div className="flex items-start gap-3">
        <PersonAvatar name={p.name} avatarUrl={p.avatar_url} />
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            {rename.editing ? (
              <InlineRename
                initial={p.name}
                ariaLabel="输入姓名"
                submitLabel="保存"
                onSubmit={rename.submit}
                onCancel={() => rename.setEditing(false)}
              />
            ) : (
              <span className="truncate text-sm font-semibold">{p.name}</span>
            )}
            <AnimatedBadge status={p.status === "in" ? "success" : "neutral"} size="sm" showIcon={false}>
              {p.status === "in" ? "在岗" : "不在场"}
            </AnimatedBadge>
          </div>
          <div className="text-muted-foreground">
            {p.role} · 人脸模板 {p.face_count ?? 0} · 当日衣着 {p.body_count ?? 0}
          </div>
          {p.last_event_at && (
            <div className="text-muted-foreground">
              最近门口：{formatTimeShort(p.last_event_at)} ({p.last_direction === "in" ? "进入" : "离开"})
            </div>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-2.5">
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => rename.setEditing(true)}
          className="h-7 px-2 text-[11px]"
        >
          <Pencil className="size-3" />
          重命名
        </Button>

        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onUploadFace(p.id)}
          className="h-7 px-2 text-[11px]"
        >
          <Upload className="size-3" />
          补录人脸
        </Button>

        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onTogglePresence(p)}
          className="h-7 px-2 text-[11px]"
        >
          {p.day_status === "in" ? "标为已出" : "标为在场"}
        </Button>

        {canMerge && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onOpenMerge(p)}
            className="h-7 px-2 text-[11px]"
          >
            <Merge className="size-3" />
            合并到...
          </Button>
        )}

        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={`删除${p.name}`}
          onClick={() => onDelete(p)}
          className="ml-auto size-7 text-destructive hover:bg-destructive/10"
        >
          <Trash2 className="size-3.5" />
        </Button>
      </div>
    </div>
  );
});

function LoadMoreButton({
  shown,
  total,
  onMore,
}: {
  shown: number;
  total: number;
  onMore: () => void;
}) {
  if (shown >= total) return null;
  return (
    <div className="flex justify-center pt-1">
      <Button type="button" variant="secondary" size="sm" onClick={onMore} className="h-8 rounded-full px-4 text-xs">
        加载更多（已显示 {shown} / {total}）
      </Button>
    </div>
  );
}

/** Candidate cap in the merge picker; typing narrows the rest. */
const MERGE_CANDIDATE_LIMIT = 50;

function MergeDialog({
  source,
  persons,
  onClose,
  onConfirm,
}: {
  source: PersonItem | null;
  persons: PersonItem[];
  onClose: () => void;
  onConfirm: (sourceId: number, targetId: number) => Promise<boolean>;
}) {
  const [query, setQuery] = useState("");
  const [targetId, setTargetId] = useState<number | null>(null);
  const [merging, setMerging] = useState(false);

  useEffect(() => {
    setQuery("");
    setTargetId(null);
  }, [source?.id]);

  const candidates = useMemo(() => {
    if (!source) return { items: [] as PersonItem[], total: 0 };
    const q = query.trim().toLowerCase();
    const matches = persons.filter(
      (p) =>
        p.id !== source.id &&
        (!q || p.name.toLowerCase().includes(q) || (p.role || "").toLowerCase().includes(q)),
    );
    // Named employees first; they are the usual merge targets.
    matches.sort((a, b) => Number(b.is_known) - Number(a.is_known));
    return { items: matches.slice(0, MERGE_CANDIDATE_LIMIT), total: matches.length };
  }, [persons, source, query]);

  const target = targetId === null ? null : (persons.find((p) => p.id === targetId) ?? null);

  return (
    <CenterMorphModal
      open={source !== null}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <CenterMorphModalContent ariaLabel="合并人物档案" className="max-w-md">
        {source && (
          <div className="space-y-3 p-5">
            <div className="pr-8">
              <h3 className="text-base font-semibold">合并「{source.name}」到已有人物</h3>
              <p className="text-xs text-muted-foreground">
                合并后该档案的人脸/衣着模板与出入记录归入目标人物，原档案删除
              </p>
            </div>
            <Input
              aria-label="搜索目标人物"
              placeholder="输入姓名或角色筛选..."
              value={query}
              onChange={setQuery}
              classNames={{ field: "h-8 rounded-lg px-2.5 text-xs" }}
            />
            <div role="listbox" aria-label="目标人物" className="max-h-72 space-y-1 overflow-y-auto pr-1">
              {candidates.items.length === 0 ? (
                <div className="py-6 text-center text-xs text-muted-foreground">没有符合条件的人物</div>
              ) : (
                candidates.items.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    role="option"
                    aria-selected={targetId === p.id}
                    onClick={() => setTargetId(p.id)}
                    className={cn(
                      "flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors",
                      targetId === p.id
                        ? "bg-primary/15 text-foreground"
                        : "text-muted-foreground hover:bg-muted hover:text-foreground",
                    )}
                  >
                    <span className="truncate">
                      {p.name} <span className="text-muted-foreground">({p.role || "未设置"})</span>
                    </span>
                    {targetId === p.id ? <Check className="size-3.5 shrink-0" /> : null}
                  </button>
                ))
              )}
            </div>
            {candidates.total > candidates.items.length && (
              <p className="text-[11px] text-muted-foreground">
                仅显示前 {candidates.items.length} / {candidates.total} 个，输入姓名可缩小范围
              </p>
            )}
            <div className="flex justify-end gap-2 pt-1">
              <Button type="button" variant="ghost" size="sm" onClick={onClose}>
                取消
              </Button>
              <Button
                type="button"
                variant="primary"
                size="sm"
                disabled={!target || merging}
                onClick={async () => {
                  if (!target) return;
                  setMerging(true);
                  try {
                    if (await onConfirm(source.id, target.id)) onClose();
                  } finally {
                    setMerging(false);
                  }
                }}
              >
                <Merge className="size-3.5" />
                {merging ? "合并中..." : target ? `合并到「${target.name}」` : "选择目标人物"}
              </Button>
            </div>
          </div>
        )}
      </CenterMorphModalContent>
    </CenterMorphModal>
  );
}

export function PeoplePanel({
  date,
  channels,
  refreshSignal,
  onJumpToVideo,
  onToast,
}: PeoplePanelProps) {
  const [subTab, setSubTab] = useState<"presence" | "profiles" | "door">("presence");
  const [overview, setOverview] = useState<PeopleOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);

  // Add / Rename / Merge modals & actions
  const [addOpen, setAddOpen] = useState(false);
  const [newName, setNewName] = useState("");
  const [newRole, setNewRole] = useState("同事");
  const [newPhotoB64, setNewPhotoB64] = useState("");
  const [creating, setCreating] = useState(false);

  const [profileFilter, setProfileFilter] = useState<"all" | "known" | "unknown">("all");
  const [profileLimit, setProfileLimit] = useState(LIST_PAGE_SIZE);
  const [eventLimit, setEventLimit] = useState(LIST_PAGE_SIZE);
  const [mergeSource, setMergeSource] = useState<PersonItem | null>(null);
  const faceUploadInputRef = useRef<HTMLInputElement | null>(null);
  const uploadTargetPersonIdRef = useRef<number | null>(null);

  // Door Config interactive canvas state
  const [draftConfig, setDraftConfig] = useState<DoorConfig | null>(null);
  const [pickStep, setPickStep] = useState<"idle" | "p1" | "p2">("idle");
  const [saveCfgState, setSaveCfgState] = useState<ButtonState>("idle");
  const [snapTick, setSnapTick] = useState(() => Date.now());

  // Door Backfill state
  const [bfDate, setBfDate] = useState(date);
  const [bfStart, setBfStart] = useState("08:00");
  const [bfEnd, setBfEnd] = useState("23:59");
  const [bfBtnState, setBfBtnState] = useState<ButtonState>("idle");

  const loadOverview = useCallback(async () => {
    try {
      const res = await api.peopleOverview(date);
      setOverview(res);
      setDraftConfig((prev) => prev ?? res.door_config);
    } catch (err) {
      onToast(err instanceof Error ? err.message : "加载人员数据失败", "error");
    } finally {
      setLoading(false);
    }
  }, [date, onToast]);

  useEffect(() => {
    loadOverview();
  }, [loadOverview, refreshSignal]);

  useEffect(() => {
    setBfDate(date);
  }, [date]);

  // Poll door backfill progress briefly while backfill is running
  const bfRunning = Boolean(overview?.door_status?.backfill?.running);
  useEffect(() => {
    if (!bfRunning) return;
    const id = window.setInterval(() => {
      loadOverview();
    }, 3000);
    return () => window.clearInterval(id);
  }, [bfRunning, loadOverview]);

  const knownPersons = useMemo(
    () => (overview?.all_persons ?? []).filter((p) => p.is_known),
    [overview?.all_persons],
  );

  const filteredProfiles = useMemo(() => {
    const all = overview?.all_persons ?? [];
    if (profileFilter === "known") return all.filter((p) => p.is_known);
    if (profileFilter === "unknown") return all.filter((p) => !p.is_known);
    return all;
  }, [overview?.all_persons, profileFilter]);

  useEffect(() => setProfileLimit(LIST_PAGE_SIZE), [profileFilter]);
  useEffect(() => setEventLimit(LIST_PAGE_SIZE), [date]);

  const visibleProfiles = useMemo(
    () => filteredProfiles.slice(0, profileLimit),
    [filteredProfiles, profileLimit],
  );
  const allEvents = overview?.events;
  const visibleEvents = useMemo(() => (allEvents ?? []).slice(0, eventLimit), [allEvents, eventLimit]);
  const doorChannelId = overview?.door_config?.channel_id ?? 6;

  const handleCreatePerson = async () => {
    if (!newName.trim()) {
      onToast("请输入姓名", "error");
      return;
    }
    setCreating(true);
    try {
      await api.createPerson({
        name: newName.trim(),
        role: newRole.trim() || "同事",
        image_base64: newPhotoB64 || undefined,
      });
      setAddOpen(false);
      setNewName("");
      setNewRole("同事");
      setNewPhotoB64("");
      onToast(`已建档人物「${newName.trim()}」`, "success");
      await loadOverview();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "建档失败", "error");
    } finally {
      setCreating(false);
    }
  };

  // Handlers below are identity-stable so memoized rows skip unrelated renders.
  const handleRename = useCallback<RenameFn>(
    async (personId, name) => {
      try {
        await api.patchPerson(personId, { name: name.trim(), is_known: true });
        onToast("人物名称已更新", "success");
        await loadOverview();
        return true;
      } catch (err) {
        onToast(err instanceof Error ? err.message : "改名失败", "error");
        return false;
      }
    },
    [loadOverview, onToast],
  );

  const handleTogglePresence = useCallback(
    async (person: PersonItem) => {
      const next = person.day_status === "in" ? "out" : "in";
      try {
        await api.setPersonPresence(person.id, next);
        onToast(`已将 ${person.name} 标记为${next === "in" ? "在办公室" : "已外出"}`, "success");
        await loadOverview();
      } catch (err) {
        onToast(err instanceof Error ? err.message : "更新状态失败", "error");
      }
    },
    [loadOverview, onToast],
  );

  const handleMerge = useCallback(
    async (sourceId: number, targetId: number) => {
      try {
        await api.mergePersons(sourceId, targetId);
        onToast("已合并人物模板与历史记录", "success");
        await loadOverview();
        return true;
      } catch (err) {
        onToast(err instanceof Error ? err.message : "合并失败", "error");
        return false;
      }
    },
    [loadOverview, onToast],
  );

  const handleDeletePerson = useCallback(
    async (person: PersonItem) => {
      try {
        await api.deletePerson(person.id);
        onToast(`已删除「${person.name}」`, "info");
        await loadOverview();
      } catch (err) {
        onToast(err instanceof Error ? err.message : "删除失败", "error");
      }
    },
    [loadOverview, onToast],
  );

  const handleUploadFace = useCallback((personId: number) => {
    uploadTargetPersonIdRef.current = personId;
    faceUploadInputRef.current?.click();
  }, []);

  const handleCloseMerge = useCallback(() => setMergeSource(null), []);

  const handleToggleEventDirection = useCallback(
    async (ev: DoorEventItem) => {
      const next: "in" | "out" = ev.direction === "in" ? "out" : "in";
      try {
        await api.updateDoorEventDirection(ev.id, next);
        onToast(
          `已将「${ev.person_name}」该条记录更正为${next === "in" ? "进入" : "离开"}`,
          "success",
        );
        await loadOverview();
      } catch (err) {
        onToast(err instanceof Error ? err.message : "更正方向失败", "error");
      }
    },
    [loadOverview, onToast],
  );

  const handleDeleteEvent = useCallback(
    async (ev: DoorEventItem) => {
      try {
        await api.deleteDoorEvent(ev.id);
        onToast(`已删除「${ev.person_name}」的该条出入记录`, "info");
        await loadOverview();
      } catch (err) {
        onToast(err instanceof Error ? err.message : "删除记录失败", "error");
      }
    },
    [loadOverview, onToast],
  );

  const handleFaceFileSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    const targetId = uploadTargetPersonIdRef.current;
    if (!file || !targetId) return;
    try {
      const b64 = await readFileAsBase64(file);
      const res = await api.uploadPersonFace(targetId, b64);
      onToast(`人脸模板已录入（质量评分 ${res.face_quality}）`, "success");
      await loadOverview();
    } catch (err) {
      onToast(err instanceof Error ? err.message : "录入人脸失败", "error");
    }
  };

  const handleSaveDoorConfig = async () => {
    if (!draftConfig) return;
    setSaveCfgState("loading");
    try {
      const saved = await api.saveDoorConfig(draftConfig);
      setDraftConfig(saved);
      setSaveCfgState("success");
      onToast("大门门线与办公区追踪配置已生效", "success");
      await loadOverview();
      setTimeout(() => setSaveCfgState("idle"), 1500);
    } catch (err) {
      setSaveCfgState("error");
      onToast(err instanceof Error ? err.message : "保存配置失败", "error");
      setTimeout(() => setSaveCfgState("idle"), 1800);
    }
  };

  const handleStartDoorBackfill = async () => {
    setBfBtnState("loading");
    try {
      await api.startDoorBackfill({
        date: bfDate,
        start_time: bfStart.trim() || "08:00",
        end_time: bfEnd.trim() || "23:59",
      });
      setBfBtnState("success");
      onToast("已启动 D6 大门历史录像人物回溯", "success");
      await loadOverview();
      setTimeout(() => setBfBtnState("idle"), 1500);
    } catch (err) {
      setBfBtnState("error");
      onToast(err instanceof Error ? err.message : "启动门禁回溯失败", "error");
      setTimeout(() => setBfBtnState("idle"), 2000);
    }
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!draftConfig || pickStep === "idle") return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const nx = Number(Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width)).toFixed(4));
    const ny = Number(Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height)).toFixed(4));
    if (pickStep === "p1") {
      setDraftConfig({ ...draftConfig, line_x1: nx, line_y1: ny });
      setPickStep("p2");
    } else {
      setDraftConfig({ ...draftConfig, line_x2: nx, line_y2: ny });
      setPickStep("idle");
      onToast("已选定新门线坐标，请核对室内方向后点击保存", "info");
    }
  };

  // Normal direction vector for SVG IN/OUT label placement
  const lineOverlayGeom = useMemo(() => {
    if (!draftConfig) return null;
    const x1 = draftConfig.line_x1 * 1000;
    const y1 = draftConfig.line_y1 * 1000;
    const x2 = draftConfig.line_x2 * 1000;
    const y2 = draftConfig.line_y2 * 1000;
    const mx = 0.5 * (x1 + x2);
    const my = 0.5 * (y1 + y2);
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.max(1, Math.hypot(dx, dy));
    // Positive cross side normal: (-dy, dx)
    const sign = draftConfig.in_side === "positive" ? 1 : -1;
    const nx = (-dy / len) * 65 * sign;
    const ny = (dx / len) * 65 * sign;
    return {
      x1,
      y1,
      x2,
      y2,
      mx,
      my,
      inX: mx + nx,
      inY: my + ny,
      outX: mx - nx,
      outY: my - ny,
    };
  }, [draftConfig]);

  const doorStateText =
    overview?.door_status?.state === "running"
      ? "D6 主流追踪运行中"
      : overview?.door_status?.state === "paused"
        ? "已暂停"
        : overview?.door_status?.state === "connecting" || overview?.door_status?.state === "reconnecting"
          ? "连接中"
          : "未运行";

  return (
    <div className="space-y-6 p-4 md:p-6">
      <input
        ref={faceUploadInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={handleFaceFileSelected}
      />

      {/* Top KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card size="compact" className="border-primary/40 bg-primary/5">
          <CardHeader>
            <CardDescription>当前真实在办公室人数</CardDescription>
            <CardTitle className="text-3xl font-bold">
              <AnimatedNumber value={overview?.in_office_count ?? 0} /> 人
            </CardTitle>
            <CardAction>
              <UserCheck className="size-5 text-primary" />
            </CardAction>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            由 D{overview?.door_config?.channel_id ?? 6} 大门进出流核定真实人员名单
          </CardContent>
        </Card>

        <Card size="compact">
          <CardHeader>
            <CardDescription>当日累计实到人数</CardDescription>
            <CardTitle className="text-3xl font-bold">
              <AnimatedNumber value={overview?.today_arrived_count ?? 0} /> 人
            </CardTitle>
            <CardAction>
              <Users className="size-5 text-emerald-500" />
            </CardAction>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            已识别员工 {knownPersons.length} 人 · 全部档案 {overview?.all_persons.length ?? 0} 个
          </CardContent>
        </Card>

        <Card size="compact">
          <CardHeader>
            <CardDescription>今日进门 / 出门人次</CardDescription>
            <CardTitle className="text-3xl font-bold">
              <AnimatedNumber value={overview?.today_in_events ?? 0} /> /{" "}
              <AnimatedNumber value={overview?.today_out_events ?? 0} />
            </CardTitle>
            <CardAction>
              <DoorOpen className="size-5 text-amber-500" />
            </CardAction>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            人脸识别 + 当天衣着 Re-ID 自动配对进出
          </CardContent>
        </Card>

        <Card size="compact">
          <CardHeader>
            <CardDescription>门口分析与识别引擎</CardDescription>
            <CardTitle className="text-base font-semibold">{doorStateText}</CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            最后帧时间：{formatTimeShort(overview?.door_status?.last_frame_at) || "--"}
          </CardContent>
        </Card>
      </section>

      {/* Sub-Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Tabs value={subTab} onValueChange={(v) => setSubTab(v as typeof subTab)} variant="segment">
          <TabsList>
            <TabsTrigger value="presence" className="text-xs">
              <UserCheck className="size-3.5" />
              实时在场与出入 ({overview?.events.length ?? 0})
            </TabsTrigger>
            <TabsTrigger value="profiles" className="text-xs">
              <Users className="size-3.5" />
              人员档案与聚类 ({overview?.all_persons.length ?? 0})
            </TabsTrigger>
            <TabsTrigger value="door" className="text-xs">
              <DoorOpen className="size-3.5" />
              大门门线与历史回溯
            </TabsTrigger>
          </TabsList>
        </Tabs>

        <div className="flex items-center gap-2">
          <Button type="button" variant="secondary" size="sm" onClick={loadOverview}>
            <RefreshCw className="size-3.5" />
            刷新数据
          </Button>
          <Button type="button" variant="primary" size="sm" onClick={() => setAddOpen(true)}>
            <Plus className="size-3.5" />
            新增员工
          </Button>
        </div>
      </div>

      {/* Sub-tab 1: Real Presence & Door Events */}
      {subTab === "presence" && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1.05fr_0.95fr]">
          {/* Left: In-Office Real People + Left Today */}
          <Card>
            <CardHeader>
              <div>
                <CardTitle>办公室真实在场人员</CardTitle>
                <CardDescription>
                  进门优先通过人脸识别确认身份，出门背影自动通过当日穿搭 Re-ID 消除在场状态
                </CardDescription>
              </div>
              <CardAction>
                <AnimatedBadge status="success" size="sm">
                  当前 {overview?.in_office_count ?? 0} 人在岗
                </AnimatedBadge>
              </CardAction>
            </CardHeader>
            <CardContent className="space-y-5">
              {loading && !overview ? (
                <div className="py-10 text-center text-sm text-muted-foreground">正在加载人物分析数据...</div>
              ) : (overview?.in_office_persons.length ?? 0) === 0 ? (
                <div className="rounded-xl border border-dashed border-border p-8 text-center text-sm text-muted-foreground">
                  当前暂无经 D6 大门核定的在场人员；可前往「大门门线与历史回溯」一键补跑今早 D6 录像找回已到岗同事，或手动标记在场。
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {overview?.in_office_persons.map((p) => (
                    <InOfficeCard
                      key={p.id}
                      person={p}
                      doorChannelId={doorChannelId}
                      onRename={handleRename}
                      onTogglePresence={handleTogglePresence}
                      onJumpToVideo={onJumpToVideo}
                    />
                  ))}
                </div>
              )}

              {(overview?.left_today_persons.length ?? 0) > 0 && (
                <div className="space-y-2 border-t border-border pt-4">
                  <div className="text-xs font-semibold text-muted-foreground">今日已外出 / 离开记录</div>
                  <div className="flex flex-wrap gap-2">
                    {overview?.left_today_persons.map((p) => (
                      <LeftTodayChip key={p.id} person={p} onTogglePresence={handleTogglePresence} />
                    ))}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Right: Door Crossing Event Log */}
          <Card>
            <CardHeader>
              <div>
                <CardTitle>D6 大门双向出入流水</CardTitle>
                <CardDescription>
                  实时抓拍每次进/出大门的正面人脸或全身照，支持点击一键回看当时大门录像
                </CardDescription>
              </div>
            </CardHeader>
            <CardContent>
              <div className="max-h-[660px] space-y-2.5 overflow-y-auto pr-1">
                {visibleEvents.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
                    当日暂无 D6 出入事件记录。人员走过前厅玻璃门线后会自动生成记录。
                  </div>
                ) : (
                  visibleEvents.map((ev) => (
                    <DoorEventRow
                      key={ev.id}
                      event={ev}
                      onToggleDirection={handleToggleEventDirection}
                      onDelete={handleDeleteEvent}
                      onJumpToVideo={onJumpToVideo}
                    />
                  ))
                )}
                <LoadMoreButton
                  shown={visibleEvents.length}
                  total={allEvents?.length ?? 0}
                  onMore={() => setEventLimit((n) => n + LIST_PAGE_SIZE)}
                />
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {/* Sub-tab 2: Person Profiles & Unknown Clustering Management */}
      {subTab === "profiles" && (
        <Card>
          <CardHeader>
            <div>
              <CardTitle>人员档案库与陌生人聚类管理</CardTitle>
              <CardDescription>
                可提前上传同事照片建档，或将大门自动抓拍的「未命名人物」一键重命名/合并到已有员工
              </CardDescription>
            </div>
            <CardAction className="flex flex-wrap gap-1.5">
              {(["all", "known", "unknown"] as const).map((f) => (
                <Button
                  key={f}
                  type="button"
                  variant={profileFilter === f ? "primary" : "secondary"}
                  size="sm"
                  aria-pressed={profileFilter === f}
                  onClick={() => setProfileFilter(f)}
                  className="h-8 rounded-full px-3 text-xs"
                >
                  {f === "all" ? "全部" : f === "known" ? "已建档" : "待命名聚类"}
                </Button>
              ))}
            </CardAction>
          </CardHeader>
          <CardContent className="space-y-3">
            {filteredProfiles.length === 0 ? (
              <div className="rounded-xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
                暂无符合条件的人物档案，可点击右上角「新增员工」上传照片建档。
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
                {visibleProfiles.map((p) => (
                  <ProfileCard
                    key={p.id}
                    person={p}
                    canMerge={(overview?.all_persons.length ?? 0) > 1}
                    onRename={handleRename}
                    onUploadFace={handleUploadFace}
                    onTogglePresence={handleTogglePresence}
                    onDelete={handleDeletePerson}
                    onOpenMerge={setMergeSource}
                  />
                ))}
              </div>
            )}
            <LoadMoreButton
              shown={visibleProfiles.length}
              total={filteredProfiles.length}
              onMore={() => setProfileLimit((n) => n + LIST_PAGE_SIZE)}
            />
          </CardContent>
        </Card>
      )}

      <MergeDialog
        source={mergeSource}
        persons={overview?.all_persons ?? []}
        onClose={handleCloseMerge}
        onConfirm={handleMerge}
      />

      {/* Sub-tab 3: Door Line Calibration + D6 Historical Backfill */}
      {subTab === "door" && draftConfig && (
        <div className="grid grid-cols-1 gap-6 xl:grid-cols-[1.2fr_0.8fr]">
          {/* Left: Interactive D6 Gate Line Config */}
          <Card>
            <CardHeader>
              <div>
                <CardTitle>D{draftConfig.channel_id} 主大门虚拟门线标定与联动区配置</CardTitle>
                <CardDescription>
                  黄线为进出判别门槛线：跨越到绿色箭头侧计为「进入办公室」，跨到红色箭头侧计为「离开」
                </CardDescription>
              </div>
              <CardAction>
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  onClick={() => setSnapTick(Date.now())}
                  className="h-8 text-xs"
                >
                  <RefreshCw className="size-3.5" />
                  刷新实景图
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  variant={pickStep !== "idle" ? "primary" : "secondary"}
                  size="sm"
                  onClick={() => setPickStep((s) => (s === "idle" ? "p1" : "idle"))}
                >
                  <Camera className="size-3.5" />
                  {pickStep === "p1"
                    ? "请点击门线起点..."
                    : pickStep === "p2"
                      ? "请点击门线终点..."
                      : "在画面上重绘门线"}
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() =>
                    setDraftConfig({
                      ...draftConfig,
                      in_side: draftConfig.in_side === "positive" ? "negative" : "positive",
                    })
                  }
                >
                  <ArrowLeftRight className="size-3.5" />
                  反转进/出方向
                </Button>
                <label className="ml-auto flex items-center gap-2 text-xs">
                  <Switch
                    checked={draftConfig.enabled}
                    onCheckedChange={(val) => setDraftConfig({ ...draftConfig, enabled: val })}
                    ariaLabel="开启 D6 实时出入追踪"
                  />
                  <span>实时追踪开启</span>
                </label>
              </div>

              <div
                onClick={handleCanvasClick}
                className={`relative aspect-video w-full overflow-hidden rounded-xl border border-border bg-black ${
                  pickStep !== "idle" ? "cursor-crosshair ring-2 ring-primary" : ""
                }`}
              >
                <img
                  src={`/api/channels/${draftConfig.channel_id}/snapshot.jpg?live=1&t=${snapTick}`}
                  alt="D6 大门标定画面"
                  className="h-full w-full object-fill select-none"
                  draggable={false}
                />
                {lineOverlayGeom && (
                  <svg
                    viewBox="0 0 1000 1000"
                    preserveAspectRatio="none"
                    className="pointer-events-none absolute inset-0 h-full w-full"
                  >
                    <line
                      x1={lineOverlayGeom.x1}
                      y1={lineOverlayGeom.y1}
                      x2={lineOverlayGeom.x2}
                      y2={lineOverlayGeom.y2}
                      stroke="#facc15"
                      strokeWidth={6}
                      strokeLinecap="round"
                    />
                    <circle cx={lineOverlayGeom.x1} cy={lineOverlayGeom.y1} r={9} fill="#facc15" />
                    <circle cx={lineOverlayGeom.x2} cy={lineOverlayGeom.y2} r={9} fill="#facc15" />
                    <line
                      x1={lineOverlayGeom.mx}
                      y1={lineOverlayGeom.my}
                      x2={lineOverlayGeom.inX}
                      y2={lineOverlayGeom.inY}
                      stroke="#10b981"
                      strokeWidth={4}
                    />
                    <rect
                      x={lineOverlayGeom.inX - 52}
                      y={lineOverlayGeom.inY - 16}
                      width={104}
                      height={32}
                      rx={8}
                      fill="#10b981"
                    />
                    <text
                      x={lineOverlayGeom.inX}
                      y={lineOverlayGeom.inY + 6}
                      textAnchor="middle"
                      fill="#052e16"
                      fontSize={16}
                      fontWeight={700}
                    >
                      室内 IN
                    </text>

                    <line
                      x1={lineOverlayGeom.mx}
                      y1={lineOverlayGeom.my}
                      x2={lineOverlayGeom.outX}
                      y2={lineOverlayGeom.outY}
                      stroke="#f59e0b"
                      strokeWidth={4}
                    />
                    <rect
                      x={lineOverlayGeom.outX - 54}
                      y={lineOverlayGeom.outY - 16}
                      width={108}
                      height={32}
                      rx={8}
                      fill="#f59e0b"
                    />
                    <text
                      x={lineOverlayGeom.outX}
                      y={lineOverlayGeom.outY + 6}
                      textAnchor="middle"
                      fill="#451a03"
                      fontSize={16}
                      fontWeight={700}
                    >
                      门外 OUT
                    </text>
                  </svg>
                )}
              </div>

              <div className="space-y-2">
                <div className="text-xs font-medium text-muted-foreground">
                  方案 B · 办公区人物定位联动通道（定期匹配已到岗/已建档员工并关联至对话纪要）
                </div>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                  {channels.map((ch) => {
                    const checked = draftConfig.zone_channels.includes(ch.channel_id);
                    return (
                      <div key={ch.channel_id} className="rounded-xl border border-border bg-muted/25 px-2.5 py-2">
                        <Checkbox
                          checked={checked}
                          onCheckedChange={(on) => {
                            const next = on
                              ? Array.from(new Set([...draftConfig.zone_channels, ch.channel_id]))
                              : draftConfig.zone_channels.filter((id) => id !== ch.channel_id);
                            setDraftConfig({ ...draftConfig, zone_channels: next });
                          }}
                          label={`D${ch.channel_id} ${ch.name}`}
                          className="text-xs"
                        />
                      </div>
                    );
                  })}
                </div>
              </div>

              <StatefulButton
                state={saveCfgState}
                loadingText="保存中..."
                successText="已生效"
                errorText="失败"
                onClick={handleSaveDoorConfig}
                className="w-full"
              >
                保存大门门线与办公区配置
              </StatefulButton>
            </CardContent>
          </Card>

          {/* Right: D6 Historical Backfill */}
          <Card>
            <CardHeader>
              <div>
                <CardTitle>D6 大门历史录像补跑回溯</CardTitle>
                <CardDescription>
                  高速扫描今日或历史 NVR D6 录像，自动补全系统部署前已进门上班的同事档案与到岗时间
                </CardDescription>
              </div>
              <CardAction>
                <History className="size-4 text-primary" />
              </CardAction>
            </CardHeader>
            <CardContent className="space-y-4">
              <Input
                label="回溯日期"
                type="date"
                value={bfDate}
                onChange={setBfDate}
              />
              <div className="grid grid-cols-2 gap-3">
                <Input
                  label="开始时间 (HH:MM)"
                  value={bfStart}
                  onChange={setBfStart}
                  placeholder="08:00"
                />
                <Input
                  label="结束时间 (HH:MM)"
                  value={bfEnd}
                  onChange={setBfEnd}
                  placeholder="23:59"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    setBfStart("08:00");
                    setBfEnd("23:59");
                  }}
                >
                  今日全天 (08:00-当前)
                </Button>
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    const now = new Date();
                    const past = new Date(now.getTime() - 60 * 60_000);
                    setBfStart(
                      `${String(past.getHours()).padStart(2, "0")}:${String(past.getMinutes()).padStart(2, "0")}`,
                    );
                    setBfEnd(
                      `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`,
                    );
                  }}
                >
                  最近 1 小时
                </Button>
              </div>

              <StatefulButton
                state={bfBtnState}
                loadingText="启动中..."
                successText="已启动"
                errorText="失败"
                onClick={handleStartDoorBackfill}
                className="w-full"
              >
                开始回溯 D6 大门历史录像
              </StatefulButton>

              {overview?.door_status?.backfill?.text && (
                <div className="rounded-xl border border-border bg-muted/30 p-3 text-xs space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">回溯状态</span>
                    <AnimatedBadge
                      status={overview.door_status.backfill.running ? "loading" : "success"}
                      size="sm"
                    >
                      {overview.door_status.backfill.running ? "分析中" : "已完成"}
                    </AnimatedBadge>
                  </div>
                  <p className="text-muted-foreground">
                    {overview.door_status.backfill.text}（累计事件 {overview.door_status.backfill.events_added}）
                  </p>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* Add Employee Modal */}
      <CenterMorphModal open={addOpen} onOpenChange={setAddOpen}>
        <CenterMorphModalContent ariaLabel="新增办公室员工档案" className="max-w-md">
          <div className="space-y-4 p-5">
            <div>
              <h3 className="text-base font-semibold">新增员工人脸档案</h3>
              <p className="text-xs text-muted-foreground">
                上传 1 张清晰正面照后，系统会在 D6 大门和办公区内自动识别该同事
              </p>
            </div>
            <Input
              label="姓名"
              placeholder="例如：张三"
              value={newName}
              onChange={setNewName}
            />
            <Input
              label="部门 / 角色"
              placeholder="例如：研发、商务、访客"
              value={newRole}
              onChange={setNewRole}
            />
            <div className="space-y-2">
              <div className="text-xs font-medium text-muted-foreground">正面人像照片（建议上传，也可后续在大门记录改名）</div>
              <label className="flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-dashed border-border bg-muted/25 p-4 text-xs text-muted-foreground hover:bg-muted/40">
                <Upload className="size-4" />
                <span>{newPhotoB64 ? "已选择照片（点击可更换）" : "点击选择本地照片 (JPG / PNG)"}</span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={async (e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setNewPhotoB64(await readFileAsBase64(f));
                    }
                  }}
                />
              </label>
              {newPhotoB64 && (
                <img
                  src={newPhotoB64}
                  alt="预览"
                  className="mx-auto size-24 rounded-xl border border-border object-cover"
                />
              )}
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <Button type="button" variant="ghost" size="sm" onClick={() => setAddOpen(false)}>
                取消
              </Button>
              <Button type="button" variant="primary" size="sm" disabled={creating} onClick={handleCreatePerson}>
                {creating ? "建档中..." : "确认建档"}
              </Button>
            </div>
          </div>
        </CenterMorphModalContent>
      </CenterMorphModal>
    </div>
  );
}
