// Treat the public build setting as a link, never as HTML or a secret.
export function checkoutUrl(value?: string): string | null {
  const raw = value?.trim();
  if (!raw || !/^https:\/\//i.test(raw) || /[<>"\\\s]/.test(raw)) return null;
  try {
    const url = new URL(raw);
    return url.username || url.password ? null : url.href;
  } catch {
    return null;
  }
}
