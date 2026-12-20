"use client";

import { createContext, useContext, useState, type Dispatch, type ReactNode } from "react";
import { maxFills, type FeeModel, type Rounding } from "@/lib/quotes";

export const initial = {
  price: "40", contracts: "10", probability: "48", bankroll: "1000",
  fees: "taker" as FeeModel, extra: 0, fills: maxFills, rounding: "cent" as Rounding,
};

type State = [typeof initial, Dispatch<typeof initial>];
const Context = createContext<State | null>(null);

// Same example on both routes while this layout is mounted. No storage or URL state.
export function Assumptions({ children }: { children: ReactNode }) {
  const state = useState(initial);
  return <Context.Provider value={state}>{children}</Context.Provider>;
}

export function useAssumptions() {
  const state = useContext(Context);
  if (!state) throw new Error("Missing calculator layout");
  return state;
}
