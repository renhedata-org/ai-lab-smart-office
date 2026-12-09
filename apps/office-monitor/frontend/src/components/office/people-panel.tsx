import {
  Activity,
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
  ScanFace,
  Trash2,
  Upload,
  UserCheck,
  UserRound,
  Users,
  Video,
} from "lucide-react";
import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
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
import { Loader } from "@/components/motion/loader";
import { Switch } from "@/components/motion/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/motion/tabs";
import { TextShimmer } from "@/components/motion/text-shimmer";
import {
  api,
  channelLabel,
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
type SubTab = "presence" | "profiles" | "door";
type ProfileFilter = "all" | "known" | "unknown";

function matchMethodLabel(method: string): string {
  if (method === "face") return "人脸识别";
  if (method === "reid_day") return "当日衣着 Re-ID";
  if (method === "new_unknown") return "新访客建档";
  return method || "追踪识别";
}

function formatDwell(minutes?: number): string {
  const total = Math.max(0, Math.round(minutes ?? 0));
  if (total < 60) return `${total} 分钟`;
  const rest = total % 60;
  return rest ? `${Math.floor(total / 60)} 小时 ${rest} 分` : `${total / 60} 小时`;
}

/** Zone text as "D3 · 办公区"; the backend may already prefix the channel code. */
function zoneLabel(person: PersonItem, channelNames: ReadonlyMap<number, string>): string {
  const raw = person.day_zone_name?.trim() ?? "";
  const id = person.day_zone_channel_id;
  if (id == null) return raw;
  const zone = raw.replace(/^D\d+\s*·\s*/, "");
  return channelLabel(id, zone || channelNames.get(id));
}

/** Auto-created clusters are named "未命名人物 #n"; they get an icon, not a letter. */
const UNNAMED_RE = /^(未命名|未知|陌生|unknown)/i;

function avatarInitial(name: string, known?: boolean): string | null {
  const trimmed = name.trim();
  if (known === false || !trimmed || UNNAMED_RE.test(trimmed)) return null;
  return Array.from(trimmed)[0] ?? null;
}

const AVATAR_SIZE_CLASS = {
  md: "size-11 rounded-lg text-sm",
  lg: "size-12 rounded-xl text-base",
} as const;

/** Photo when it loads; otherwise the name's first character or a person glyph. */
const PersonAvatar = memo(function PersonAvatar({
  name,
  src,
  known,
  size = "lg",
}: {
  name: string;
  src: string;
  known?: boolean;
  size?: keyof typeof AVATAR_SIZE_CLASS;
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const sizeClass = AVATAR_SIZE_CLASS[size];
  if (src && failedSrc !== src) {
    return (
      <img
        src={src}
        alt=""
        loading="lazy"
        decoding="async"
        onError={() => setFailedSrc(src)}
        className={cn(sizeClass, "shrink-0 bg-background object-cover")}
      />
    );
  }
  const initial = avatarInitial(name, known);
  return (
    <div
      aria-hidden
      className={cn(
        sizeClass,
        "flex shrink-0 items-center justify-center font-semibold",
        initial ? "bg-primary/10 text-primary" : "bg-background text-muted-foreground",
      )}
    >
      {initial ?? <UserRound className={size === "lg" ? "size-5" : "size-4"} />}
    </div>
  );
});

function StatTile({
  label,
  icon,
  hint,
  className,
  children,
}: {
  label: string;
  icon: ReactNode;
  hint: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <Card variant="muted" size="compact" className={cn("min-w-0", className)}>
      <CardContent className="flex min-w-0 flex-col gap-2">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span className="truncate" title={label}>
            {label}
          </span>
          <span className="shrink-0 [&_svg]:size-4">{icon}</span>
        </div>
        <div className="flex h-9 min-w-0 items-center gap-1.5 text-3xl leading-none font-semibold text-foreground tabular-nums">
          {children}
        </div>
        <p className="truncate text-xs text-muted-foreground" title={hint}>
          {hint}
        </p>
      </CardContent>
    </Card>
  );
}

function PanelLoading({ text }: { text: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-12 text-sm text-muted-foreground">
      <Loader size={24} label={text} className="text-muted-foreground" />
      <TextShimmer>{text}</TextShimmer>
    </div>
  );
}

function EmptyState({
  icon,
  children,
  action,
}: {
  icon: ReactNode;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-xl bg-muted px-6 py-10 text-center">
      <span className="flex size-10 items-center justify-center rounded-full bg-background text-muted-foreground [&_svg]:size-5">
        {icon}
      </span>
      <p className="max-w-sm text-sm text-muted-foreground">{children}</p>
      {action}
    </div>
  );
}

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
    <div className="flex min-w-0 items-center gap-1">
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
        className="w-32 min-w-0"
        classNames={{ field: "h-7 rounded-md px-2 text-xs" }}
      />
      <Button
        type="button"
        variant="primary"
        size="sm"
        aria-label={submitLabel ? undefined : "保存名称"}
        onClick={() => onSubmit(value)}
        className="h-7 shrink-0 px-2 text-xs"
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

const ACTION_BUTTON_CLASS = "h-7 shrink-0 justify-center gap-1 whitespace-nowrap px-1.5 text-xs";

const InOfficeCard = memo(function InOfficeCard({
  person: p,
  zoneText,
  doorChannelId,
  onRename,
  onTogglePresence,
  onJumpToVideo,
}: {
  person: PersonItem;
  zoneText: string;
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
        "flex min-w-0 flex-col gap-3 rounded-xl bg-muted p-3 [contain-intrinsic-size:auto_150px]",
        OFFSCREEN_SKIP_CLASS,
      )}
    >
      <div className="flex min-w-0 items-start gap-3">
        <PersonAvatar name={p.name} src={p.avatar_url} known={p.is_known} />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex min-w-0 items-center gap-1.5">
            {rename.editing ? (
              <InlineRename
                initial={p.name}
                ariaLabel="编辑人物名称"
                onSubmit={rename.submit}
                onCancel={() => rename.setEditing(false)}
              />
            ) : (
              <span className="truncate text-sm font-semibold text-foreground" title={p.name}>
                {p.name}
              </span>
            )}
            {p.is_known ? (
              <AnimatedBadge status="neutral" size="sm" showIcon={false} title={p.role}>
                <span className="block max-w-[6rem] truncate">{p.role || "同事"}</span>
              </AnimatedBadge>
            ) : (
              <AnimatedBadge status="warning" size="sm">
                待命名
              </AnimatedBadge>
            )}
          </div>
          <dl className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-1.5 gap-y-1 text-xs">
            <dt className="text-muted-foreground">
              <Clock className="size-3.5" aria-label="到岗与累计" />
            </dt>
            <dd className="min-w-0 truncate text-muted-foreground">
              到岗 <span className="text-foreground tabular-nums">{formatTimeShort(arrivedAt)}</span>
              <span className="mx-1.5 text-border-strong">|</span>
              累计 <span className="text-foreground tabular-nums">{formatDwell(p.dwell_minutes)}</span>
            </dd>
            {zoneText && (
              <>
                <dt className="text-muted-foreground">
                  <MapPin className="size-3.5" aria-label="最近区域" />
                </dt>
                <dd className="flex min-w-0 items-center gap-1.5 text-muted-foreground">
                  <span className="truncate text-foreground" title={zoneText}>
                    {zoneText}
                  </span>
                  {p.day_seen_at && (
                    <span className="shrink-0 tabular-nums">{formatTimeShort(p.day_seen_at)}</span>
                  )}
                </dd>
              </>
            )}
          </dl>
        </div>
      </div>

      <div className="flex min-w-0 items-center gap-1 border-t border-border pt-2.5">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => rename.setEditing(true)}
          className={ACTION_BUTTON_CLASS}
        >
          <Pencil className="size-3.5" />
          改名
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={!arrivedAt}
          onClick={() => arrivedAt && onJumpToVideo(doorChannelId, arrivedAt)}
          className={ACTION_BUTTON_CLASS}
        >
          <Video className="size-3.5" />
          回看进门
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onTogglePresence(p)}
          className={cn(ACTION_BUTTON_CLASS, "ml-auto px-2")}
        >
          <LogOut className="size-3.5" />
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
    <div className="inline-flex max-w-full min-w-0 items-center gap-2 rounded-full bg-muted py-1 pr-1 pl-3 text-xs">
      <span className="max-w-[8rem] truncate font-medium text-foreground" title={p.name}>
        {p.name}
      </span>
      <span className="shrink-0 whitespace-nowrap text-muted-foreground tabular-nums">
        {formatTimeShort(p.day_last_event_at)} 离开 · {formatDwell(p.dwell_minutes)}
      </span>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        onClick={() => onTogglePresence(p)}
        className="h-6 shrink-0 rounded-full px-2 text-[11px]"
      >
        标为在场
      </Button>
    </div>
  );
});

const DoorEventRow = memo(function DoorEventRow({
  event: ev,
  channelText,
  onToggleDirection,
  onDelete,
  onJumpToVideo,
}: {
  event: DoorEventItem;
  channelText: string;
  onToggleDirection: (ev: DoorEventItem) => void;
  onDelete: (ev: DoorEventItem) => void;
  onJumpToVideo: (channelId: number, isoTime: string) => void;
}) {
  const scorePct = (ev.match_score * 100).toFixed(0);
  const isIn = ev.direction === "in";
  return (
    <div
      className={cn(
        "grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-2 rounded-xl bg-muted p-2.5 [contain-intrinsic-size:auto_96px]",
        "@lg:grid-cols-[auto_minmax(0,1fr)_auto] @lg:[contain-intrinsic-size:auto_64px]",
        OFFSCREEN_SKIP_CLASS,
      )}
    >
      <div className="row-span-2 self-start @lg:row-span-1 @lg:self-center">
        <PersonAvatar name={ev.person_name} src={ev.face_url || ev.snapshot_url} size="md" />
      </div>

      <div className="min-w-0 space-y-1">
        <div className="flex min-w-0 items-center gap-1.5">
          <AnimatedBadge
            status={isIn ? "success" : "warning"}
            size="sm"
            icon={isIn ? <LogIn className="size-3" /> : <LogOut className="size-3" />}
          >
            {isIn ? "进入" : "离开"}
          </AnimatedBadge>
          <span className="truncate text-sm font-medium text-foreground" title={ev.person_name}>
            {ev.person_name}
          </span>
        </div>
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
          {ev.match_method === "reid_guess" ? (
            <AnimatedBadge
              status="warning"
              size="sm"
              showIcon={false}
              title="低置信度推测：按衣着相似度归到当前在场的最相似人员，请核对"
            >
              待确认 · {scorePct}%
            </AnimatedBadge>
          ) : (
            <AnimatedBadge status="info" size="sm" showIcon={false}>
              {matchMethodLabel(ev.match_method)} · {scorePct}%
            </AnimatedBadge>
          )}
          <span className="whitespace-nowrap tabular-nums">
            {channelText} · {formatTimeShort(ev.event_time)}
          </span>
        </div>
      </div>

      <div className="col-start-2 flex items-center gap-1 @lg:col-start-3 @lg:row-start-1">
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onToggleDirection(ev)}
          title={isIn ? "纠正为离开" : "纠正为进入"}
          className="h-7 gap-1 whitespace-nowrap px-2 text-xs text-muted-foreground hover:text-foreground"
        >
          <ArrowLeftRight className="size-3.5" />
          {isIn ? "改为离开" : "改为进入"}
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onJumpToVideo(ev.channel_id, ev.event_time)}
          className="h-7 gap-1 whitespace-nowrap px-2 text-xs"
        >
          <Video className="size-3.5" />
          回看录像
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          onClick={() => onDelete(ev)}
          title="删除此条记录"
          aria-label={`删除「${ev.person_name}」的该条出入记录`}
          className="size-7 shrink-0 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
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
  const presentToday = p.day_status === "in";
  return (
    <div
      className={cn(
        "flex min-w-0 flex-col gap-3 rounded-xl bg-muted p-3 [contain-intrinsic-size:auto_150px]",
        OFFSCREEN_SKIP_CLASS,
      )}
    >
      <div className="flex min-w-0 items-start gap-3">
        <PersonAvatar name={p.name} src={p.avatar_url} known={p.is_known} />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex min-w-0 items-center gap-1.5">
            {rename.editing ? (
              <InlineRename
                initial={p.name}
                ariaLabel="输入姓名"
                submitLabel="保存"
                onSubmit={rename.submit}
                onCancel={() => rename.setEditing(false)}
              />
            ) : (
              <>
                <span className="truncate text-sm font-semibold text-foreground" title={p.name}>
                  {p.name}
                </span>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label={`重命名${p.name}`}
                  title="重命名"
                  onClick={() => rename.setEditing(true)}
                  className="size-6 shrink-0 text-muted-foreground hover:text-foreground"
                >
                  <Pencil className="size-3" />
                </Button>
              </>
            )}
            <span className="ml-auto flex shrink-0 items-center gap-1">
              {!p.is_known && (
                <AnimatedBadge status="warning" size="sm" showIcon={false}>
                  待命名
                </AnimatedBadge>
              )}
              <AnimatedBadge status={p.status === "in" ? "success" : "neutral"} size="sm" showIcon={false}>
                {p.status === "in" ? "在岗" : "不在场"}
              </AnimatedBadge>
            </span>
          </div>
          <p className="truncate text-xs text-muted-foreground" title={p.role}>
            {p.role || "未设置角色"}
          </p>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1 whitespace-nowrap">
              <ScanFace className="size-3.5" />
              人脸 <span className="text-foreground tabular-nums">{p.face_count ?? 0}</span>
            </span>
            <span className="whitespace-nowrap">
              当日衣着 <span className="text-foreground tabular-nums">{p.body_count ?? 0}</span>
            </span>
            {p.last_event_at && (
              <span className="inline-flex items-center gap-1 whitespace-nowrap">
                {p.last_direction === "in" ? <LogIn className="size-3.5" /> : <LogOut className="size-3.5" />}
                <span className="text-foreground tabular-nums">{formatTimeShort(p.last_event_at)}</span>
                {p.last_direction === "in" ? "进入" : "离开"}
              </span>
            )}
          </div>
        </div>
      </div>

      <div className="flex min-w-0 items-center gap-1 border-t border-border pt-2.5">
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onUploadFace(p.id)}
          className={ACTION_BUTTON_CLASS}
        >
          <Upload className="size-3.5" />
          补录人脸
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={() => onTogglePresence(p)}
          className={ACTION_BUTTON_CLASS}
        >
          {presentToday ? <LogOut className="size-3.5" /> : <LogIn className="size-3.5" />}
          {presentToday ? "标为已出" : "标为在场"}
        </Button>
        {canMerge && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onOpenMerge(p)}
            className={ACTION_BUTTON_CLASS}
          >
            <Merge className="size-3.5" />
            合并
          </Button>
        )}
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={`删除${p.name}`}
          title="删除档案"
          onClick={() => onDelete(p)}
          className="ml-auto size-7 shrink-0 text-muted-foreground hover:bg-destructive/10 hover:text-destructive"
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
        加载更多（已显示 <span className="tabular-nums">{shown} / {total}</span>）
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
          <div className="flex flex-col gap-4 p-5">
            <div className="space-y-1 pr-8">
              <h3 className="truncate text-base font-semibold" title={source.name}>
                合并「{source.name}」
              </h3>
              <p className="text-xs text-muted-foreground">
                合并后该档案的人脸 / 衣着模板与出入记录归入目标人物，原档案删除
              </p>
            </div>
            <Input
              aria-label="搜索目标人物"
              placeholder="输入姓名或角色筛选..."
              value={query}
              onChange={setQuery}
              classNames={{ field: "h-9 rounded-lg px-3 text-sm" }}
            />
            <div
              role="listbox"
              aria-label="目标人物"
              className="max-h-72 space-y-1 overflow-y-auto overscroll-contain rounded-xl bg-muted p-1"
            >
              {candidates.items.length === 0 ? (
                <div className="py-8 text-center text-xs text-muted-foreground">没有符合条件的人物</div>
              ) : (
                candidates.items.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    role="option"
                    aria-selected={targetId === p.id}
                    onClick={() => setTargetId(p.id)}
                    className={cn(
                      "flex w-full min-w-0 items-center gap-2.5 rounded-lg px-2 py-1.5 text-left text-sm transition-colors",
                      targetId === p.id
                        ? "bg-primary/10 text-foreground"
                        : "text-muted-foreground hover:bg-background hover:text-foreground",
                    )}
                  >
                    <PersonAvatar name={p.name} src={p.avatar_url} known={p.is_known} size="md" />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate font-medium text-foreground" title={p.name}>
                        {p.name}
                      </span>
                      <span className="block truncate text-xs text-muted-foreground">{p.role || "未设置角色"}</span>
                    </span>
                    {targetId === p.id ? <Check className="size-4 shrink-0 text-primary" /> : null}
                  </button>
                ))
              )}
            </div>
            {candidates.total > candidates.items.length && (
              <p className="text-xs text-muted-foreground">
                仅显示前 <span className="tabular-nums">{candidates.items.length} / {candidates.total}</span>{" "}
                个，输入姓名可缩小范围
              </p>
            )}
            <div className="flex flex-wrap justify-end gap-2">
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
                className="max-w-full"
              >
                <Merge className="size-3.5 shrink-0" />
                <span className="truncate">
                  {merging ? "合并中..." : target ? `合并到「${target.name}」` : "选择目标人物"}
                </span>
              </Button>
            </div>
          </div>
        )}
      </CenterMorphModalContent>
    </CenterMorphModal>
  );
}

const PROFILE_FILTERS: { value: ProfileFilter; label: string }[] = [
  { value: "all", label: "全部" },
  { value: "known", label: "已建档" },
  { value: "unknown", label: "待命名" },
];

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

export function PeoplePanel({
  date,
  channels,
  refreshSignal,
  onJumpToVideo,
  onToast,
}: PeoplePanelProps) {
  const [subTab, setSubTab] = useState<SubTab>("presence");
  const [overview, setOverview] = useState<PeopleOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);

  // Add / Rename / Merge modals & actions
  const [addOpen, setAddOpen] = useState(false);
  const [newName, setNewName] = useState("");
  const [newRole, setNewRole] = useState("同事");
  const [newPhotoB64, setNewPhotoB64] = useState("");
  const [creating, setCreating] = useState(false);

  const [profileFilter, setProfileFilter] = useState<ProfileFilter>("all");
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

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await loadOverview();
    } finally {
      setRefreshing(false);
    }
  };

  const channelNames = useMemo(
    () => new Map(channels.map((ch) => [ch.channel_id, ch.name])),
    [channels],
  );

  const allPersons = overview?.all_persons;
  const profileCounts = useMemo(() => {
    const all = allPersons ?? [];
    const known = all.filter((p) => p.is_known).length;
    return { all: all.length, known, unknown: all.length - known };
  }, [allPersons]);

  const filteredProfiles = useMemo(() => {
    const all = allPersons ?? [];
    if (profileFilter === "known") return all.filter((p) => p.is_known);
    if (profileFilter === "unknown") return all.filter((p) => !p.is_known);
    return all;
  }, [allPersons, profileFilter]);

  useEffect(() => setProfileLimit(LIST_PAGE_SIZE), [profileFilter]);
  useEffect(() => setEventLimit(LIST_PAGE_SIZE), [date]);

  const visibleProfiles = useMemo(
    () => filteredProfiles.slice(0, profileLimit),
    [filteredProfiles, profileLimit],
  );
  const allEvents = overview?.events;
  const visibleEvents = useMemo(() => (allEvents ?? []).slice(0, eventLimit), [allEvents, eventLimit]);
  const doorChannelId = overview?.door_config?.channel_id ?? 6;
  const doorLabel = channelLabel(doorChannelId, channelNames.get(doorChannelId));
  const inOfficePersons = overview?.in_office_persons ?? [];
  const leftTodayPersons = overview?.left_today_persons ?? [];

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
      onToast(`已启动 ${doorLabel} 历史录像人物回溯`, "success");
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

  const doorState = overview?.door_status?.state;
  const engine =
    doorState === "running"
      ? { text: "运行中", dot: "bg-success" }
      : doorState === "paused"
        ? { text: "已暂停", dot: "bg-warning" }
        : doorState === "connecting" || doorState === "reconnecting"
          ? { text: "连接中", dot: "animate-pulse bg-primary" }
          : { text: "未运行", dot: "bg-muted-foreground" };

  const backfill = overview?.door_status?.backfill;

  return (
    <div className="flex flex-col gap-5 p-4 md:p-6">
      <input
        ref={faceUploadInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={handleFaceFileSelected}
      />

      <section aria-label="人员概况" className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <StatTile
          label="当前在办公室"
          icon={<UserCheck className="text-primary" />}
          hint={`由 ${doorLabel} 出入流核定`}
          className="bg-primary/10"
        >
          <AnimatedNumber value={overview?.in_office_count ?? 0} />
          <span className="text-sm font-normal text-muted-foreground">人</span>
        </StatTile>
        <StatTile
          label="今日累计到岗"
          icon={<Users className="text-success" />}
          hint={`已识别员工 ${profileCounts.known} · 档案 ${profileCounts.all}`}
        >
          <AnimatedNumber value={overview?.today_arrived_count ?? 0} />
          <span className="text-sm font-normal text-muted-foreground">人</span>
        </StatTile>
        <StatTile
          label="今日进 / 出人次"
          icon={<DoorOpen className="text-warning" />}
          hint="人脸 + 当日衣着 Re-ID 自动配对"
        >
          <AnimatedNumber value={overview?.today_in_events ?? 0} />
          <span className="text-xl font-normal text-muted-foreground">/</span>
          <AnimatedNumber value={overview?.today_out_events ?? 0} />
        </StatTile>
        <StatTile
          label="门口识别引擎"
          icon={<Activity className="text-muted-foreground" />}
          hint={`${doorLabel} · 最后帧 ${formatTimeShort(overview?.door_status?.last_frame_at)}`}
        >
          <span aria-hidden className={cn("size-2.5 shrink-0 rounded-full", engine.dot)} />
          <span className="truncate text-2xl">{engine.text}</span>
        </StatTile>
      </section>

      <Tabs
        value={subTab}
        onValueChange={(v) => setSubTab(v as SubTab)}
        variant="pill"
        className="flex flex-col gap-5"
      >
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div className="min-w-0 md:flex-1">
            <TabsList aria-label="人员子页">
              <TabsTrigger value="presence" icon={<UserCheck className="size-4" />}>
                实时在场与出入
                <span className="ml-1.5 opacity-70 tabular-nums">{allEvents?.length ?? 0}</span>
              </TabsTrigger>
              <TabsTrigger value="profiles" icon={<Users className="size-4" />}>
                人员档案与聚类
                <span className="ml-1.5 opacity-70 tabular-nums">{profileCounts.all}</span>
              </TabsTrigger>
              <TabsTrigger value="door" icon={<DoorOpen className="size-4" />}>
                大门门线与历史回溯
              </TabsTrigger>
            </TabsList>
          </div>

          <div className="grid shrink-0 grid-cols-2 gap-2 md:flex">
            <Button type="button" variant="secondary" size="sm" onClick={handleRefresh} disabled={refreshing}>
              <RefreshCw className={cn("size-3.5", refreshing && "animate-spin")} />
              刷新数据
            </Button>
            <Button type="button" variant="primary" size="sm" onClick={() => setAddOpen(true)}>
              <Plus className="size-3.5" />
              新增员工
            </Button>
          </div>
        </div>

        {subTab === "presence" && (
          <TabsContent
            value="presence"
            className="mt-0 grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)] xl:items-start"
          >
            <Card size="compact" className="min-w-0">
              <CardHeader>
                <CardTitle as="h3">办公室在场人员</CardTitle>
                <CardDescription>进门优先人脸确认身份，出门由当日衣着 Re-ID 自动消除在场</CardDescription>
                <CardAction>
                  <AnimatedBadge status="success" size="sm">
                    {overview?.in_office_count ?? 0} 人在岗
                  </AnimatedBadge>
                </CardAction>
              </CardHeader>
              <CardContent className="flex flex-col gap-5">
                {loading && !overview ? (
                  <PanelLoading text="正在加载人员数据…" />
                ) : inOfficePersons.length === 0 ? (
                  <EmptyState
                    icon={<UserCheck />}
                    action={
                      <Button type="button" variant="secondary" size="sm" onClick={() => setSubTab("door")}>
                        <History className="size-3.5" />
                        回溯大门录像
                      </Button>
                    }
                  >
                    暂无经 {doorLabel} 核定的在场人员。可回溯今早的大门录像找回已到岗同事，或在档案中手动标为在场。
                  </EmptyState>
                ) : (
                  <div className="@container">
                    <div className="grid grid-cols-1 gap-3 @lg:grid-cols-2">
                    {inOfficePersons.map((p) => (
                      <InOfficeCard
                        key={p.id}
                        person={p}
                        zoneText={zoneLabel(p, channelNames)}
                        doorChannelId={doorChannelId}
                        onRename={handleRename}
                        onTogglePresence={handleTogglePresence}
                        onJumpToVideo={onJumpToVideo}
                      />
                    ))}
                    </div>
                  </div>
                )}

                {leftTodayPersons.length > 0 && (
                  <section className="space-y-2 border-t border-border pt-4">
                    <h4 className="text-xs font-medium text-muted-foreground">
                      今日已离开 <span className="tabular-nums">{leftTodayPersons.length}</span> 人
                    </h4>
                    <div className="flex flex-wrap gap-2">
                      {leftTodayPersons.map((p) => (
                        <LeftTodayChip key={p.id} person={p} onTogglePresence={handleTogglePresence} />
                      ))}
                    </div>
                  </section>
                )}
              </CardContent>
            </Card>

            <Card size="compact" className="min-w-0">
              <CardHeader>
                <CardTitle as="h3">大门出入流水</CardTitle>
                <CardDescription>{doorLabel} 抓拍每次进出的人脸或全身照，可一键回看当时录像</CardDescription>
                <CardAction>
                  <AnimatedBadge status="neutral" size="sm" showIcon={false}>
                    {allEvents?.length ?? 0} 条
                  </AnimatedBadge>
                </CardAction>
              </CardHeader>
              <CardContent>
                {loading && !overview ? (
                  <PanelLoading text="正在加载出入记录…" />
                ) : visibleEvents.length === 0 ? (
                  <EmptyState
                    icon={<DoorOpen />}
                    action={
                      <Button type="button" variant="secondary" size="sm" onClick={() => setSubTab("door")}>
                        <History className="size-3.5" />
                        回溯历史录像
                      </Button>
                    }
                  >
                    当日暂无出入记录，有人跨过 {doorLabel} 门线后会自动出现在这里。
                  </EmptyState>
                ) : (
                  <div className="@container -mr-2 max-h-[min(640px,70vh)] space-y-2 overflow-y-auto overscroll-contain pr-2">
                    {visibleEvents.map((ev) => (
                      <DoorEventRow
                        key={ev.id}
                        event={ev}
                        channelText={channelLabel(ev.channel_id, channelNames.get(ev.channel_id))}
                        onToggleDirection={handleToggleEventDirection}
                        onDelete={handleDeleteEvent}
                        onJumpToVideo={onJumpToVideo}
                      />
                    ))}
                    <LoadMoreButton
                      shown={visibleEvents.length}
                      total={allEvents?.length ?? 0}
                      onMore={() => setEventLimit((n) => n + LIST_PAGE_SIZE)}
                    />
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>
        )}

        {subTab === "profiles" && (
          <TabsContent value="profiles" className="mt-0">
            <Card size="compact">
              <CardHeader>
                <CardTitle as="h3">人员档案与陌生人聚类</CardTitle>
                <CardDescription>
                  可提前上传同事照片建档，或把大门自动抓拍的「未命名人物」重命名、合并到已有员工
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-col gap-4">
                <Tabs
                  value={profileFilter}
                  onValueChange={(v) => setProfileFilter(v as ProfileFilter)}
                  variant="segment"
                >
                  <TabsList aria-label="档案筛选">
                    {PROFILE_FILTERS.map((f) => (
                      <TabsTrigger key={f.value} value={f.value} className="px-3 py-1 text-xs">
                        {f.label}
                        <span className="ml-1.5 opacity-70 tabular-nums">{profileCounts[f.value]}</span>
                      </TabsTrigger>
                    ))}
                  </TabsList>
                </Tabs>

                {loading && !overview ? (
                  <PanelLoading text="正在加载人员档案…" />
                ) : filteredProfiles.length === 0 ? (
                  <EmptyState
                    icon={<Users />}
                    action={
                      <Button type="button" variant="primary" size="sm" onClick={() => setAddOpen(true)}>
                        <Plus className="size-3.5" />
                        新增员工
                      </Button>
                    }
                  >
                    {profileFilter === "unknown"
                      ? "没有待命名的聚类，大门抓拍到的新面孔会自动出现在这里。"
                      : "暂无符合条件的人物档案，上传一张正面照即可建档。"}
                  </EmptyState>
                ) : (
                  <div className="@container">
                    <div className="grid grid-cols-1 gap-3 @xl:grid-cols-2 @4xl:grid-cols-3">
                    {visibleProfiles.map((p) => (
                      <ProfileCard
                        key={p.id}
                        person={p}
                        canMerge={profileCounts.all > 1}
                        onRename={handleRename}
                        onUploadFace={handleUploadFace}
                        onTogglePresence={handleTogglePresence}
                        onDelete={handleDeletePerson}
                        onOpenMerge={setMergeSource}
                      />
                    ))}
                    </div>
                  </div>
                )}
                <LoadMoreButton
                  shown={visibleProfiles.length}
                  total={filteredProfiles.length}
                  onMore={() => setProfileLimit((n) => n + LIST_PAGE_SIZE)}
                />
              </CardContent>
            </Card>
          </TabsContent>
        )}

        {subTab === "door" && (
          <TabsContent
            value="door"
            className="mt-0 grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,0.8fr)] xl:items-start"
          >
            {!draftConfig ? (
              <Card size="compact" className="xl:col-span-2">
                <CardContent>
                  {loading ? (
                    <PanelLoading text="正在加载大门配置…" />
                  ) : (
                    <EmptyState
                      icon={<DoorOpen />}
                      action={
                        <Button type="button" variant="secondary" size="sm" onClick={handleRefresh}>
                          <RefreshCw className="size-3.5" />
                          重新加载
                        </Button>
                      }
                    >
                      未能读取大门门线配置，请稍后重新加载。
                    </EmptyState>
                  )}
                </CardContent>
              </Card>
            ) : (
              <>
                <Card size="compact" className="min-w-0">
                  <CardHeader>
                    <CardTitle as="h3">
                      {channelLabel(draftConfig.channel_id, channelNames.get(draftConfig.channel_id))} 门线标定
                    </CardTitle>
                    <CardDescription>
                      黄线为进出判别线：跨到「室内 IN」一侧计为进入，跨到「门外 OUT」一侧计为离开
                    </CardDescription>
                    <CardAction>
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setSnapTick(Date.now())}
                        className="h-8 gap-1 px-2 text-xs"
                        title="刷新实景图"
                      >
                        <RefreshCw className="size-3.5" />
                        <span className="hidden sm:inline">刷新实景图</span>
                      </Button>
                    </CardAction>
                  </CardHeader>
                  <CardContent className="flex flex-col gap-4">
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
                        反转进 / 出方向
                      </Button>
                      <label className="flex items-center gap-2 text-sm text-foreground sm:ml-auto">
                        <Switch
                          checked={draftConfig.enabled}
                          onCheckedChange={(val) => setDraftConfig({ ...draftConfig, enabled: val })}
                          ariaLabel={`开启 ${doorLabel} 实时出入追踪`}
                        />
                        <span>实时追踪</span>
                      </label>
                    </div>

                    <div
                      onClick={handleCanvasClick}
                      className={cn(
                        "relative aspect-video w-full overflow-hidden rounded-xl bg-muted",
                        pickStep !== "idle" && "cursor-crosshair ring-2 ring-primary",
                      )}
                    >
                      <img
                        src={`/api/channels/${draftConfig.channel_id}/snapshot.jpg?live=1&t=${snapTick}`}
                        alt={`${doorLabel} 标定画面`}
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
                            stroke="var(--warning)"
                            strokeWidth={6}
                            strokeLinecap="round"
                          />
                          <circle cx={lineOverlayGeom.x1} cy={lineOverlayGeom.y1} r={9} fill="var(--warning)" />
                          <circle cx={lineOverlayGeom.x2} cy={lineOverlayGeom.y2} r={9} fill="var(--warning)" />
                          <line
                            x1={lineOverlayGeom.mx}
                            y1={lineOverlayGeom.my}
                            x2={lineOverlayGeom.inX}
                            y2={lineOverlayGeom.inY}
                            stroke="var(--success)"
                            strokeWidth={4}
                          />
                          <rect
                            x={lineOverlayGeom.inX - 52}
                            y={lineOverlayGeom.inY - 16}
                            width={104}
                            height={32}
                            rx={8}
                            fill="var(--success)"
                          />
                          <text
                            x={lineOverlayGeom.inX}
                            y={lineOverlayGeom.inY + 6}
                            textAnchor="middle"
                            fill="var(--primary-foreground)"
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
                            stroke="var(--destructive)"
                            strokeWidth={4}
                          />
                          <rect
                            x={lineOverlayGeom.outX - 54}
                            y={lineOverlayGeom.outY - 16}
                            width={108}
                            height={32}
                            rx={8}
                            fill="var(--destructive)"
                          />
                          <text
                            x={lineOverlayGeom.outX}
                            y={lineOverlayGeom.outY + 6}
                            textAnchor="middle"
                            fill="var(--primary-foreground)"
                            fontSize={16}
                            fontWeight={700}
                          >
                            门外 OUT
                          </text>
                        </svg>
                      )}
                    </div>

                    <fieldset className="flex flex-col gap-2">
                      <legend className="mb-2 text-xs font-medium text-muted-foreground">
                        办公区人物定位联动通道（定期匹配已到岗 / 已建档员工并关联至对话纪要）
                      </legend>
                      {channels.length === 0 ? (
                        <p className="rounded-xl bg-muted px-3 py-4 text-center text-xs text-muted-foreground">
                          暂无可联动的通道
                        </p>
                      ) : (
                        <div className="grid grid-cols-1 gap-2 min-[420px]:grid-cols-2 lg:grid-cols-3">
                          {channels.map((ch) => {
                            const checked = draftConfig.zone_channels.includes(ch.channel_id);
                            const label = channelLabel(ch.channel_id, ch.name);
                            return (
                              <div
                                key={ch.channel_id}
                                title={label}
                                className="flex min-w-0 rounded-lg bg-muted px-3 py-2"
                              >
                                <Checkbox
                                  checked={checked}
                                  onCheckedChange={(on) => {
                                    const next = on
                                      ? Array.from(new Set([...draftConfig.zone_channels, ch.channel_id]))
                                      : draftConfig.zone_channels.filter((id) => id !== ch.channel_id);
                                    setDraftConfig({ ...draftConfig, zone_channels: next });
                                  }}
                                  label={label}
                                  className="w-full min-w-0 [&>span>span]:truncate"
                                />
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </fieldset>

                    <StatefulButton
                      state={saveCfgState}
                      loadingText="保存中..."
                      successText="已生效"
                      errorText="失败"
                      onClick={handleSaveDoorConfig}
                      className="w-full"
                    >
                      保存门线与联动配置
                    </StatefulButton>
                  </CardContent>
                </Card>

                <Card size="compact" className="min-w-0">
                  <CardHeader>
                    <CardTitle as="h3">大门历史录像回溯</CardTitle>
                    <CardDescription>
                      高速扫描 {doorLabel} 的 NVR 录像，补全系统部署前已进门同事的档案与到岗时间
                    </CardDescription>
                    <CardAction>
                      <History className="size-4 text-muted-foreground" />
                    </CardAction>
                  </CardHeader>
                  <CardContent className="flex flex-col gap-4">
                    <Input label="回溯日期" type="date" value={bfDate} onChange={setBfDate} />
                    <div className="grid grid-cols-2 gap-3">
                      <Input
                        label="开始 (HH:MM)"
                        value={bfStart}
                        onChange={setBfStart}
                        placeholder="08:00"
                        inputMode="numeric"
                      />
                      <Input
                        label="结束 (HH:MM)"
                        value={bfEnd}
                        onChange={setBfEnd}
                        placeholder="23:59"
                        inputMode="numeric"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() => {
                          setBfStart("08:00");
                          setBfEnd("23:59");
                        }}
                      >
                        全天 08:00–23:59
                      </Button>
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() => {
                          const now = new Date();
                          const past = new Date(now.getTime() - 60 * 60_000);
                          setBfStart(`${pad2(past.getHours())}:${pad2(past.getMinutes())}`);
                          setBfEnd(`${pad2(now.getHours())}:${pad2(now.getMinutes())}`);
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
                      开始回溯
                    </StatefulButton>

                    {backfill?.text && (
                      <div className="space-y-1.5 rounded-xl bg-muted p-3 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-foreground">回溯状态</span>
                          <AnimatedBadge status={backfill.running ? "loading" : "success"} size="sm">
                            {backfill.running ? "分析中" : "已完成"}
                          </AnimatedBadge>
                        </div>
                        <p className="text-muted-foreground">
                          {backfill.text}
                          <span className="ml-1 whitespace-nowrap">
                            · 累计事件 <span className="text-foreground tabular-nums">{backfill.events_added}</span>
                          </span>
                        </p>
                      </div>
                    )}
                  </CardContent>
                </Card>
              </>
            )}
          </TabsContent>
        )}
      </Tabs>

      <MergeDialog
        source={mergeSource}
        persons={allPersons ?? []}
        onClose={handleCloseMerge}
        onConfirm={handleMerge}
      />

      <CenterMorphModal open={addOpen} onOpenChange={setAddOpen}>
        <CenterMorphModalContent ariaLabel="新增办公室员工档案" className="max-w-md">
          <div className="flex flex-col gap-4 p-5">
            <div className="space-y-1 pr-8">
              <h3 className="text-base font-semibold">新增员工档案</h3>
              <p className="text-xs text-muted-foreground">
                上传 1 张清晰正面照后，系统会在 {doorLabel} 和办公区内自动识别该同事
              </p>
            </div>
            <Input label="姓名" placeholder="例如：张三" value={newName} onChange={setNewName} />
            <Input
              label="部门 / 角色"
              placeholder="例如：研发、商务、访客"
              value={newRole}
              onChange={setNewRole}
            />
            <div className="space-y-2">
              <div className="text-xs font-medium text-muted-foreground">正面人像照片（建议上传，也可之后补录）</div>
              <label className="flex cursor-pointer items-center gap-3 rounded-xl bg-muted p-3 text-sm text-muted-foreground transition-colors hover:text-foreground">
                {newPhotoB64 ? (
                  <img src={newPhotoB64} alt="照片预览" className="size-14 shrink-0 rounded-lg object-cover" />
                ) : (
                  <span className="flex size-14 shrink-0 items-center justify-center rounded-lg bg-background">
                    <Upload className="size-5" />
                  </span>
                )}
                <span className="min-w-0">
                  <span className="block text-foreground">{newPhotoB64 ? "已选择照片" : "选择本地照片"}</span>
                  <span className="block text-xs">{newPhotoB64 ? "点击可更换" : "支持 JPG / PNG"}</span>
                </span>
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
            </div>
            <div className="flex justify-end gap-2">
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
