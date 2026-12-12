import type { Root } from "mdast";
import { describe, expect, it } from "vitest";
import remarkParse from "remark-parse";
import { unified } from "unified";
import { isRecord } from "./errors";
import { remarkCitationMarkers, splitCitationMarkers } from "./citation-markers";

describe("citation marker transformation", () => {
  it("splits grouped citation numbers while preserving ordinary text", () => {
    expect(splitCitationMarkers("See [1] then [2, 3].")).toEqual([
      { kind: "text", value: "See " },
      { kind: "citation", value: "[1]", numbers: [1] },
      { kind: "text", value: " then " },
      { kind: "citation", value: "[2, 3]", numbers: [2, 3] },
      { kind: "text", value: "." },
    ]);
  });

  it("transforms prose citations but leaves inline and fenced code spans untouched", () => {
    const processor = unified().use(remarkParse).use(remarkCitationMarkers);
    const tree = processor.parse(
      "Use [1] for the call and [2, 3] for the contract; keep `[4]` literal.\n\n```ts\nconst marker = '[5]';\n```",
    ) as Root;
    const transformed = processor.runSync(tree) as Root;
    const markers = collectType(transformed, "citationMarker");
    const inlineCode = collectType(transformed, "inlineCode");
    const fencedCode = collectType(transformed, "code");

    expect(markers).toHaveLength(2);
    expect(markers.map((node) => collectText(node))).toEqual(["[1]", "[2, 3]"]);
    expect(inlineCode.map((node) => node.value)).toEqual(["[4]"]);
    expect(fencedCode.map((node) => node.value)).toEqual(["const marker = '[5]';"]);
  });

  it("does not convert zero or unsafe integer source labels", () => {
    expect(splitCitationMarkers("[0] [9007199254740992]")).toEqual([
      { kind: "text", value: "[0] [9007199254740992]" },
    ]);
  });
});

function collectType(root: unknown, type: string): Array<Record<string, unknown>> {
  const found: Array<Record<string, unknown>> = [];
  const visit = (node: unknown) => {
    if (!isRecord(node)) return;
    if (node.type === type) found.push(node);
    if (Array.isArray(node.children)) node.children.forEach(visit);
  };
  visit(root);
  return found;
}

function collectText(node: Record<string, unknown>): string {
  if (typeof node.value === "string") return node.value;
  if (!Array.isArray(node.children)) return "";
  return node.children.map((child) => (isRecord(child) ? collectText(child) : "")).join("");
}
