// Translate both <a> and the local stand-in for Next's Link at render time.
// A plain link still supports keyboard, context-menu and open-in-new-tab actions.
import { jsx, jsxs } from "react/jsx-runtime";
import { localHref } from "./links.ts";

export { Fragment } from "react/jsx-runtime";

function adapt(render) {
  return (type, props, key) => {
    if (type === "a" && typeof props.href === "string") {
      const href = localHref(props.href, window.location.hash);
      // A lesson is already on disk. Some browsers navigate to a local
      // HTML file instead of honoring the download attribute.
      if (props.download && href?.startsWith("./lessons/")) return null;
      return render(type, { ...props, href }, key);
    }
    return render(type, props, key);
  };
}

const single = adapt(jsx);
const several = adapt(jsxs);
export { single as jsx, several as jsxs };
