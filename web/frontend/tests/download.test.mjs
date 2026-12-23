import assert from "node:assert/strict";
import test from "node:test";
import { downloadFile, pngDataUrlToBlob } from "../src/lib/download.ts";

const png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jX1kAAAAASUVORK5CYII=";

test("PNG export preserves the binary image instead of serializing its data URL", async () => {
  const blob = pngDataUrlToBlob(png);
  assert.equal(blob.type, "image/png");
  assert.deepEqual(Buffer.from(await blob.arrayBuffer()), Buffer.from(png.split(",")[1], "base64"));
  assert.throws(() => pngDataUrlToBlob("data:text/html;base64,WA=="));
});

test("download uses a temporary blob URL and preserves the requested filename", async (t) => {
  let savedBlob;
  let clicked = false;
  let removed = false;
  let cleanup;
  let revoked;
  const link = { href: "", download: "", click() { clicked = true; }, remove() { removed = true; } };
  const previous = globalThis.document;
  globalThis.document = { createElement: () => link, body: { appendChild: () => {} } };
  t.after(() => { if (previous === undefined) delete globalThis.document; else globalThis.document = previous; });
  t.mock.method(URL, "createObjectURL", blob => { savedBlob = blob; return "blob:test-png"; });
  t.mock.method(URL, "revokeObjectURL", url => { revoked = url; });
  t.mock.method(globalThis, "setTimeout", callback => { cleanup = callback; });
  downloadFile(png, "original-size-mask.png");
  assert.equal(link.href, "blob:test-png");
  assert.equal(link.download, "original-size-mask.png");
  assert.ok(clicked && removed);
  assert.equal(savedBlob.type, "image/png");
  cleanup();
  assert.equal(revoked, "blob:test-png");
});
