import type { Root } from "mdast";
import type { Plugin } from "unified";

export type CitationTextPart =
  | { kind: "text"; value: string }
  | { kind: "citation"; value: string; numbers: number[] };

interface MutableMarkdownNode {
  type: string;
  value?: string;
  children?: MutableMarkdownNode[];
  data?: {
    hName?: string;
    hProperties?: Record<string, string | number | boolean>;
  };
}

const MARKER_PATTERN = /\[(\s*\d+(?:\s*,\s*\d+)*\s*)\]/g;
const NON_TEXT_CONTAINERS = new Set([
  "code",
  "inlineCode",
  "html",
  "link",
  "linkReference",
  "image",
  "imageReference",
]);

export function splitCitationMarkers(text: string): CitationTextPart[] {
  const parts: CitationTextPart[] = [];
  let cursor = 0;

  for (const match of text.matchAll(MARKER_PATTERN)) {
    const matchedText = match[0];
    const markerBody = match[1];
    const matchIndex = match.index;
    if (matchIndex === undefined || markerBody === undefined) continue;
    const numbers = markerBody.split(",").map((part) => Number(part.trim()));
    if (numbers.some((number) => !Number.isSafeInteger(number) || number < 1)) continue;

    if (matchIndex > cursor) {
      parts.push({ kind: "text", value: text.slice(cursor, matchIndex) });
    }
    parts.push({ kind: "citation", value: matchedText, numbers });
    cursor = matchIndex + matchedText.length;
  }

  if (cursor < text.length || parts.length === 0) {
    parts.push({ kind: "text", value: text.slice(cursor) });
  }
  return parts;
}

export const remarkCitationMarkers: Plugin<[], Root> = () => (tree) => {
  transformChildren(tree as unknown as MutableMarkdownNode);
};

function transformChildren(parent: MutableMarkdownNode): void {
  if (!parent.children || NON_TEXT_CONTAINERS.has(parent.type)) return;

  const transformed: MutableMarkdownNode[] = [];
  for (const child of parent.children) {
    if (child.type !== "text" || typeof child.value !== "string") {
      transformChildren(child);
      transformed.push(child);
      continue;
    }

    for (const part of splitCitationMarkers(child.value)) {
      if (part.kind === "text") {
        if (part.value.length > 0) transformed.push({ type: "text", value: part.value });
      } else {
        transformed.push({
          type: "citationMarker",
          data: { hName: "span" },
          children: [{ type: "text", value: part.value }],
        });
      }
    }
  }
  parent.children = transformed;
}
