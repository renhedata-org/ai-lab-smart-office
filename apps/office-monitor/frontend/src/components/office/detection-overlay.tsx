import { memo } from "react";
import type { DetectionBox } from "@/lib/api";

interface DetectionBoxesOverlayProps {
  boxes?: DetectionBox[];
  /** Boxes dropped by an ignore zone; drawn gray and dashed, without labels. */
  ignoredBoxes?: DetectionBox[];
  visible?: boolean;
}

/** Normalized detection boxes stretched over a media element that fills its parent. */
export const DetectionBoxesOverlay = memo(function DetectionBoxesOverlay({
  boxes,
  ignoredBoxes,
  visible = true,
}: DetectionBoxesOverlayProps) {
  if (!visible || (!boxes?.length && !ignoredBoxes?.length)) return null;
  return (
    <svg
      aria-hidden
      className="pointer-events-none absolute inset-0 h-full w-full"
      viewBox="0 0 1000 1000"
      preserveAspectRatio="none"
    >
      {ignoredBoxes?.map((b, idx) => (
        <rect
          key={`i${idx}`}
          x={Math.round(b.x1 * 1000)}
          y={Math.round(b.y1 * 1000)}
          width={Math.max(6, Math.round((b.x2 - b.x1) * 1000))}
          height={Math.max(6, Math.round((b.y2 - b.y1) * 1000))}
          fill="rgba(148, 163, 184, 0.08)"
          stroke="#94a3b8"
          strokeWidth={3}
          strokeDasharray="14 10"
          rx={6}
        />
      ))}
      {boxes?.map((b, idx) => {
        const x = Math.round(b.x1 * 1000);
        const y = Math.round(b.y1 * 1000);
        const w = Math.max(6, Math.round((b.x2 - b.x1) * 1000));
        const h = Math.max(6, Math.round((b.y2 - b.y1) * 1000));
        const confStr = `${Math.round((b.conf || 0) * 100)}%`;
        const label = b.person_name ? `${b.person_name} ${confStr}` : confStr;
        const pillW = Math.max(56, Math.min(260, label.length * 14 + 18));
        return (
          <g key={idx}>
            <rect
              x={x}
              y={y}
              width={w}
              height={h}
              fill="rgba(16, 185, 129, 0.14)"
              stroke="#10b981"
              strokeWidth={4}
              rx={6}
            />
            <rect x={x} y={Math.max(0, y - 26)} width={pillW} height={24} fill="#10b981" rx={4} />
            <text x={x + 7} y={Math.max(17, y - 8)} fill="#051b11" fontSize={16} fontWeight={700}>
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
});
