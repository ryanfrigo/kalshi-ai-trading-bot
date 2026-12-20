import { checkoutUrl } from "./checkout";
import { GITHUB_URL, PREVIEW } from "./quickstart";

export { GITHUB_URL, PREVIEW };
export const DOCS_URL = GITHUB_URL + "/tree/" + PREVIEW + "#readme";
export const DISCUSSIONS_URL = `${GITHUB_URL}/discussions`;
export const PLAYBOOK_URL = "/playbook.html";
export const INVESTIGATION_URL = "/investigation.html";
export const DEPTH_URL = "/book-lab.html";
export const ORDER_EFFECT_URL = "/order-effects.html";
export const ISSUES_URL = `${GITHUB_URL}/issues`;

// A public link for the workbook page only. Keep the free exercises accessible
// in both preview and configured builds. No payment is processed by this site.
export const GUIDE_URL = checkoutUrl(process.env.NEXT_PUBLIC_GUIDE_URL);
