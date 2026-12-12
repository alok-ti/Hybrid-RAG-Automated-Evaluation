export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const revalidate = 0;
export const fetchCache = "force-no-store";

const HOP_BY_HOP_HEADERS = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "content-length",
  "set-cookie",
]);
const ALLOWED_METHODS = new Set(["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]);

type ProxyRouteContext = {
  params: Promise<{ path: string[] }>;
};

async function proxy(request: Request, context: ProxyRouteContext): Promise<Response> {
  const backendUrl = process.env.BACKEND_URL?.trim();
  if (!backendUrl) {
    return proxyError(503, "proxy_not_configured", "The backend proxy is not configured.");
  }

  let baseUrl: URL;
  try {
    baseUrl = new URL(backendUrl);
  } catch {
    return proxyError(503, "proxy_not_configured", "The backend proxy is not configured.");
  }
  if (
    !["http:", "https:"].includes(baseUrl.protocol) ||
    baseUrl.username.length > 0 ||
    baseUrl.password.length > 0
  ) {
    return proxyError(503, "proxy_not_configured", "The backend proxy is not configured.");
  }

  const { path } = await context.params;
  if (
    path.length === 0 ||
    path.some(
      (segment) =>
        segment.length === 0 ||
        segment === "." ||
        segment === ".." ||
        segment.includes("/") ||
        segment.includes("\\") ||
        /[\u0000-\u001f\u007f]/.test(segment),
    )
  ) {
    return proxyError(400, "invalid_proxy_path", "The backend path is invalid.");
  }
  if (!ALLOWED_METHODS.has(request.method)) {
    return proxyError(405, "method_not_allowed", "This request method is not supported.");
  }

  const basePath = baseUrl.pathname.endsWith("/") ? baseUrl.pathname : `${baseUrl.pathname}/`;
  const encodedPath = path.map((segment) => encodeURIComponent(segment)).join("/");
  const target = new URL(encodedPath, `${baseUrl.origin}${basePath}`);
  target.search = new URL(request.url).search;
  target.hash = "";

  const headers = new Headers();
  for (const name of ["accept", "content-type", "if-match", "if-none-match", "last-event-id"]) {
    const value = request.headers.get(name);
    if (value !== null) headers.set(name, value);
  }
  const apiKey = process.env.BACKEND_API_KEY?.trim();
  if (apiKey) headers.set("X-API-Key", apiKey);

  const init: RequestInit & { duplex?: "half" } = {
    method: request.method,
    headers,
    cache: "no-store",
    redirect: "error",
    signal: request.signal,
  };
  if (request.method !== "GET" && request.method !== "HEAD" && request.body !== null) {
    init.body = request.body;
    init.duplex = "half";
  }

  try {
    const upstream = await fetch(target, init);
    const responseHeaders = copyResponseHeaders(upstream.headers);
    const bodyAllowed = request.method !== "HEAD" && upstream.status !== 204 && upstream.status !== 304;
    return new Response(bodyAllowed ? upstream.body : null, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers: responseHeaders,
    });
  } catch {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    return proxyError(502, "backend_unavailable", "The backend is temporarily unavailable.");
  }
}

function copyResponseHeaders(source: Headers): Headers {
  const blocked = new Set(HOP_BY_HOP_HEADERS);
  for (const value of (source.get("connection") ?? "").split(",")) {
    const header = value.trim().toLowerCase();
    if (header) blocked.add(header);
  }

  const output = new Headers();
  source.forEach((value, name) => {
    if (!blocked.has(name.toLowerCase())) output.append(name, value);
  });
  return output;
}

function proxyError(status: number, code: string, message: string): Response {
  return Response.json({ error: { code, message, request_id: null } }, { status });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
export const HEAD = proxy;
export const OPTIONS = proxy;
