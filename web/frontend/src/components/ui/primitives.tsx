import type { ButtonHTMLAttributes, HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "brand" | "secondary" | "outline" | "ghost" | "dark";
  size?: "sm" | "md" | "lg" | "icon";
}

export function Button({
  className,
  variant = "outline",
  size = "md",
  ...props
}: ButtonProps) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-md text-sm font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed",
        variant === "brand" &&
          "bg-brand text-white hover:bg-brand-hover",
        variant === "secondary" &&
          "bg-brand-soft text-brand hover:bg-brand-line",
        variant === "outline" &&
          "border border-rule bg-field text-ink hover:bg-wash",
        variant === "ghost" &&
          "bg-transparent text-muted hover:bg-brand-soft/70 hover:text-ink",
        variant === "dark" &&
          "bg-transparent text-muted hover:bg-wash hover:text-ink",
        size === "sm" && "h-9 px-2.5 text-xs",
        size === "md" && "h-10 px-3.5 text-sm",
        size === "lg" && "h-11 px-4 text-base",
        size === "icon" && "h-9 w-9 p-0",
        className
      )}
      {...props}
    />
  );
}

export function Badge({
  className,
  variant = "neutral",
  ...props
}: HTMLAttributes<HTMLSpanElement> & {
  variant?: "neutral" | "pass" | "warn" | "brand" | "danger";
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-medium leading-tight",
        variant === "neutral" && "bg-wash text-muted",
        variant === "pass" && "bg-emerald-50 text-emerald-800 border border-emerald-200",
        variant === "warn" && "bg-amber-50 text-amber-800 border border-amber-200",
        variant === "brand" && "bg-brand-soft text-brand-hover",
        variant === "danger" && "bg-rose-50 text-rose-700 border border-rose-200",
        className
      )}
      {...props}
    />
  );
}

export function Panel({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "rounded-lg border border-rule bg-panel",
        className
      )}
      {...props}
    />
  );
}
