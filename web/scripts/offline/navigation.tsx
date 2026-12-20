import { locationParts } from "./links";

// The parent rerenders on hashchange, as do the navigation and page modules.
export function usePathname() {
  return locationParts(window.location.hash)[0];
}

export default function Link({ prefetch: _prefetch, ...props }: React.ComponentProps<"a"> & { prefetch?: boolean }) {
  return <a {...props} />;
}
