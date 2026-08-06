import {
  Toaster as Sonner,
  type ToastClassnames,
  type ToasterProps,
} from "sonner";

const toastClassNames = {
  toast:
    "flex w-[var(--width)] items-center gap-1.5 rounded-lg border border-toast-border bg-toast p-4 text-[13px] text-toast-foreground shadow-lg data-[expanded=false]:data-[front=false]:[&>*]:opacity-0",
  title: "font-medium leading-[1.5]",
  description: "font-normal leading-[1.4] text-toast-muted-foreground",
  content: "flex min-w-0 flex-1 flex-col gap-0.5",
  icon: "relative ms-[var(--toast-icon-margin-start)] me-[var(--toast-icon-margin-end)] flex size-4 shrink-0 items-center justify-start [&>*]:shrink-0 [&_svg]:ms-[var(--toast-svg-margin-start)] [&_svg]:me-[var(--toast-svg-margin-end)]",
  actionButton:
    "ms-[var(--toast-button-margin-start)] me-[var(--toast-button-margin-end)] flex h-6 shrink-0 cursor-pointer items-center rounded-sm border-0 bg-toast-action px-2 text-xs font-medium text-toast-action-foreground outline-none transition-[opacity,box-shadow] focus-visible:ring-2 focus-visible:ring-toast-border",
  cancelButton:
    "ms-[var(--toast-button-margin-start)] me-[var(--toast-button-margin-end)] flex h-6 shrink-0 cursor-pointer items-center rounded-sm border-0 bg-toast-cancel px-2 text-xs font-medium text-toast-cancel-foreground outline-none transition-[opacity,box-shadow] focus-visible:ring-2 focus-visible:ring-toast-border",
  closeButton:
    "absolute top-0 z-1 flex size-5 cursor-pointer items-center justify-center rounded-full border border-toast-border bg-toast p-0 text-toast-foreground [inset-inline-end:var(--toast-close-button-end)] [inset-inline-start:var(--toast-close-button-start)] [transform:var(--toast-close-button-transform)] transition-colors hover:bg-toast-cancel focus-visible:ring-2 focus-visible:ring-toast-border data-[disabled=true]:cursor-not-allowed",
  loader: "text-toast-foreground",
} satisfies ToastClassnames;

const Toaster = ({ ...props }: ToasterProps) => {
  return (
    <Sonner
      // Application tokens own both color modes; Sonner's dark theme still
      // injects a description color even when its visual styles are disabled.
      theme="light"
      className="toaster"
      toastOptions={{
        unstyled: true,
        classNames: toastClassNames,
      }}
      {...props}
    />
  );
};

export { Toaster };
