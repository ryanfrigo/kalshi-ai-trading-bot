"use client";

import { createContext, useContext, useState, type ReactNode } from "react";

// A one-shot selection belongs to this tab. Only a fixed vocabulary entry
// travels to the next page, never the original input or a query parameter.
type Entry = { kind: "Warning" | "API field"; title: string };
type Selection = [Entry | null, (entry: Entry | null) => void];

const SelectionContext = createContext<Selection>([null, () => {}]);

export function ReferenceSelection({ children }: { children: ReactNode }) {
  const state = useState<Entry | null>(null);
  return <SelectionContext.Provider value={state}>{children}</SelectionContext.Provider>;
}

export function useReferenceSelection() {
  return useContext(SelectionContext);
}
