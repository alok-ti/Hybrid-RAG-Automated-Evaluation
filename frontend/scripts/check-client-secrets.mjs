import { readdir, readFile } from "node:fs/promises";
import { join, relative } from "node:path";
import process from "node:process";

const root = join(process.cwd(), ".next", "static");
const forbiddenMarkers = [
  "BACKEND_API_KEY",
  "FRONTEND_API_KEY",
  "API_KEYS",
  "BACKEND_URL",
];
const matches = [];

async function visit(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  for (const entry of entries) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      await visit(path);
      continue;
    }
    const content = await readFile(path, "utf8");
    for (const marker of forbiddenMarkers) {
      if (content.includes(marker)) matches.push({ file: relative(root, path), marker });
    }
  }
}

try {
  await visit(root);
} catch (error) {
  const code = error instanceof Error && "code" in error ? error.code : undefined;
  if (code === "ENOENT") {
    console.error("Client bundle is missing. Run npm run build before this check.");
  } else {
    console.error("Could not inspect the client bundle.");
  }
  process.exitCode = 2;
}

if (matches.length > 0) {
  for (const match of matches) {
    console.error(`Forbidden server-only marker ${match.marker} found in .next/static/${match.file}`);
  }
  process.exitCode = 1;
} else if (process.exitCode !== 2) {
  console.log("No server-only configuration markers found in .next/static.");
}
