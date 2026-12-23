const PNG_PREFIX = "data:image/png;base64,";

export function pngDataUrlToBlob(dataUrl: string): Blob {
  if (!dataUrl.startsWith(PNG_PREFIX)) throw new Error("导出内容不是 PNG 图像");
  const bytes = Uint8Array.from(atob(dataUrl.slice(PNG_PREFIX.length)), c => c.charCodeAt(0));
  return new Blob([bytes], { type: "image/png" });
}

export function downloadFile(href: string, filename: string) {
  // Blob URLs support browser downloads consistently, including embedded viewers.
  const isPng = href.startsWith(PNG_PREFIX);
  const url = isPng ? URL.createObjectURL(pngDataUrlToBlob(href)) : href;
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  if (isPng) setTimeout(() => URL.revokeObjectURL(url), 1000);
}
