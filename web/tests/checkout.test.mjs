import test from "node:test";
import assert from "node:assert/strict";
import { checkoutUrl } from "../lib/checkout.ts";

test("no purchase link on a missing or unsafe configuration", () => {
  for (const value of [undefined, " ", "/guide", "//example.org", "http://example.org",
    "javascript:alert(1)", "https://", "https://user:pass@example.org",
    "https://example.org/bad path", "https://example.org/</script>"]) {
    assert.equal(checkoutUrl(value), null);
  }
});

test("an HTTPS checkout retains its product identifier", () => {
  assert.equal(checkoutUrl(" https://example.org/item?id=abc "), "https://example.org/item?id=abc");
});
