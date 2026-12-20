// Keep file generation in the click handler so both builds work without a server.
export function downloadText(file: string, text: string, type: "text/plain" | "text/csv" | "text/html" | "application/json") {
  const url = URL.createObjectURL(new Blob([text], { type: type + ";charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = file;
  document.body.append(link);
  try {
    link.click();
  } finally {
    link.remove();
    // Allow the browser to start the download before releasing the file.
    window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
  }
}
