"use client";
// asharca.github.io/ui/components/motion/number

import { animate, useInView, useReducedMotion } from "motion/react";
import { useEffect, useRef, useState } from "react";
import { EASE_OUT } from "@/lib/ease";
import { cn } from "@/lib/utils";

export interface AnimatedNumberProps {
  value: number;
  duration?: number;
  format?: (n: number) => string;
  className?: string;
  startOnView?: boolean;
}

export function AnimatedNumber({
  value,
  duration = 1.2,
  format = (n) => Math.round(n).toLocaleString(),
  className,
  startOnView = true,
}: AnimatedNumberProps) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.6 });
  const reduce = useReducedMotion();
  const [display, setDisplay] = useState(0);
  // What is on screen right now (mid-flight included) and where it is headed.
  const shownRef = useRef(0);
  const targetRef = useRef(0);

  useEffect(() => {
    if (startOnView && !inView) return;
    // Parent refreshes hand the same value back; nothing to animate.
    if (value === targetRef.current && shownRef.current === value) return;
    targetRef.current = value;
    if (reduce) {
      shownRef.current = value;
      setDisplay(value);
      return;
    }
    // Start from the displayed number so an interrupted roll does not jump.
    const controls = animate(shownRef.current, value, {
      duration,
      ease: EASE_OUT,
      onUpdate: (v) => {
        shownRef.current = v;
        setDisplay(v);
      },
    });
    return () => controls.stop();
  }, [value, duration, inView, startOnView, reduce]);

  return (
    <span ref={ref} className={cn("tabular-nums", className)}>
      {format(display)}
    </span>
  );
}
