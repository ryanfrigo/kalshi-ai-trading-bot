const paths = {
  arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
  northeast: <path d="M6 18 18 6M6 6h12v12" />,
  down: <path d="M6 9l6 6 6-6" />,
  search: <><circle cx="10.5" cy="10.5" r="6.9"/><path d="m16 16 4.5 4.5"/></>,
  menu: <path d="M3 7.5h18M3 16.5h18" />,
  close: <path d="m5 5 14 14M19 5 5 19" />,
  download: <path d="M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5"/>,
  copy: <><rect x="8.5" y="8.5" width="12" height="12" rx="2" /><path d="M15 5.5V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h.5" /></>,
  check: <path d="m4 12 5 5L20 6"/>,
  play: <path fill="currentColor" stroke="none" d="M6 4.8a1.3 1.3 0 0 1 1.97-1.12L20 10.87a1.3 1.3 0 0 1 0 2.26L7.97 20.32A1.3 1.3 0 0 1 6 19.2Z"/>,
  pause: <path strokeWidth="4.5" d="M8 5v14M16 5v14"/>,
  replay: <path d="M3 10a9 9 0 1 1 2 8m-2-8V4m0 6h6"/>,
  steps: <path d="M3 19h18M4 15l6-7 4 4 6-8m-4 0h4v4"/>,
  terminal: <path d="m3 6 6 6-6 6m9 0h9"/>,
  lab: <path d="M8 3h8m-6 0v7l-6 9a1.4 1.4 0 0 0 1 2h14a1.4 1.4 0 0 0 1-2l-6-9V3M8 14h8"/>,
  controls: <><path d="M3 7h4m4 0h10M3 17h10m4 0h4"/><circle cx="9" cy="7" r="2.5"/><circle cx="15" cy="17" r="2.5"/></>,
  layers: <path d="m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5"/>,
  book: <path d="M5 19a2 2 0 0 1 2-2h12V3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12m-1-4v4M9 7h6"/>,
  code: <path d="m7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16"/>,
  pie: <path d="M10 3a9 9 0 1 0 11 11H10Zm4 6h7a8 8 0 0 0-7-7Z"/>,
  bars: <path d="M4 20v-6m5 6V9m6 11V4m5 16V7"/>,
  swap: <path d="M3 7h17l-4-4m5 14H4l4 4"/>,
  calculator: <><rect x="4.5" y="2" width="15" height="20" rx="2" /><path d="M8 6h8M8 11h.1m3.9 0h.1m3.9 0h.1M8 15h.1m3.9 0h.1m3.9 0h.1M8 19h.1m3.9 0h.1m3.9 0h.1"/></>,
  messages: <path d="M4 4h12a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H8l-5 4V6a2 2 0 0 1 1-2Zm10 14h3l4 3V9"/>,
  star: <path d="m12 2.5 2.9 6 6.6 1-4.8 4.6 1.1 6.5-5.8-3-5.8 3 1.1-6.5-4.8-4.6 6.6-1Z" />,
  github: <path stroke="none" fill="currentColor" d="M12 0C5.374 0 0 5.373 0 12c0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23A11.509 11.509 0 0112 5.803c1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576C20.566 21.797 24 17.3 24 12c0-6.627-5.373-12-12-12z" />,
};

export type SymbolName = keyof typeof paths;

export function Icon({ name, size = 18 }: { name: SymbolName; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>;
}

export function Mark() {
  return <svg aria-hidden="true" width="29" height="29" viewBox="0 0 32 32"><path fill="currentColor" d="M2 3.5h7.8v25H2zM11.6 15.9 21.8 3.5h9.4L20.5 15.9l10.9 12.6h-9.9z"/></svg>;
}
