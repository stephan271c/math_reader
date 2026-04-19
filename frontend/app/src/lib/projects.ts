export function projectNameFromFileName(fileName: string): string {
  const trimmed = fileName.trim();
  if (!trimmed) {
    return "Untitled Project";
  }

  const withoutPath = trimmed.split(/[/\\]/).pop() ?? trimmed;
  const withoutExtension = withoutPath.replace(/\.[^/.\\]+$/, "").trim();
  return (withoutExtension || "Untitled Project").slice(0, 255);
}
