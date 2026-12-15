import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const statusBadgeVariants = cva(
  "inline-flex items-center gap-x-2 rounded-tremor-full bg-[#131922] px-2.5 py-1 text-tremor-label border border-[#253041]",
  {
    variants: {
      status: {
        success: "border-emerald-500/30",
        warning: "border-amber-500/30",
        error: "border-rose-500/40",
        default: "border-[#253041]",
      },
    },
    defaultVariants: {
      status: "default",
    },
  }
);

export interface StatusBadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof statusBadgeVariants> {
  leftIcon?: React.ReactNode;
  rightIcon?: React.ReactNode;
  leftLabel: string;
  rightLabel: string;
}

export function StatusBadge({
  className,
  status,
  leftIcon,
  rightIcon,
  leftLabel,
  rightLabel,
  ...props
}: StatusBadgeProps) {
  return (
    <span className={cn(statusBadgeVariants({ status }), className)} {...props}>
      <span
        className={cn(
          "inline-flex items-center gap-1.5 font-medium",
          status === "success" && "text-emerald-400",
          status === "warning" && "text-amber-400",
          status === "error" && "text-rose-400",
          (!status || status === "default") && "text-slate-200"
        )}
      >
        {leftIcon}
        {leftLabel}
      </span>
      <span className="h-3.5 w-px bg-[#263142]" />
      <span className="inline-flex items-center gap-1.5 text-slate-400 tabular-nums">
        {rightIcon}
        {rightLabel}
      </span>
    </span>
  );
}
