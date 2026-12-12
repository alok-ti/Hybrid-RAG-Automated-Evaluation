import assert from "node:assert/strict";

const configuredUrl = process.env.FRONTEND_SMOKE_URL;
const port = process.env.FRONTEND_PORT || "3000";
const origin = new URL(configuredUrl || `http://127.0.0.1:${port}`);
const signal = AbortSignal.timeout(15_000);

const page = await fetch(origin, { signal });
assert.equal(page.status, 200, `frontend page returned HTTP ${page.status}`);
assert.equal(page.headers.get("x-content-type-options"), "nosniff");
assert.equal(page.headers.get("x-frame-options"), "DENY");
assert.equal(page.headers.get("referrer-policy"), "strict-origin-when-cross-origin");
assert.match(page.headers.get("content-security-policy") || "", /default-src 'self'/);
const html = await page.text();
assert.match(html, /Ask the codebase|Repository management/);
console.log("[compose-smoke] frontend page rendered");

const liveness = await fetch(new URL("/api/proxy/health/live", origin), { signal });
assert.equal(liveness.status, 200, `proxied liveness returned HTTP ${liveness.status}`);
const livePayload = await liveness.json();
assert.equal(livePayload.status, "ok");
console.log("[compose-smoke] server-side proxy reached backend liveness");

const repositories = await fetch(new URL("/api/proxy/repos", origin), {
  headers: { Accept: "application/json" },
  signal,
});
assert.equal(repositories.status, 200, `authenticated repository proxy returned HTTP ${repositories.status}`);
const repositoryPayload = await repositories.json();
assert.ok(Array.isArray(repositoryPayload.repos), "repository proxy response is missing repos[]");
console.log(`[compose-smoke] repository API returned ${repositoryPayload.repos.length} record(s)`);
