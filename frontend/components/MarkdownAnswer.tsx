"use client";

import { useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import { PrismLight as SyntaxHighlighter } from "react-syntax-highlighter";
import bash from "react-syntax-highlighter/dist/esm/languages/prism/bash";
import css from "react-syntax-highlighter/dist/esm/languages/prism/css";
import go from "react-syntax-highlighter/dist/esm/languages/prism/go";
import html from "react-syntax-highlighter/dist/esm/languages/prism/markup";
import java from "react-syntax-highlighter/dist/esm/languages/prism/java";
import javascript from "react-syntax-highlighter/dist/esm/languages/prism/javascript";
import json from "react-syntax-highlighter/dist/esm/languages/prism/json";
import markdown from "react-syntax-highlighter/dist/esm/languages/prism/markdown";
import python from "react-syntax-highlighter/dist/esm/languages/prism/python";
import rust from "react-syntax-highlighter/dist/esm/languages/prism/rust";
import sql from "react-syntax-highlighter/dist/esm/languages/prism/sql";
import tsx from "react-syntax-highlighter/dist/esm/languages/prism/tsx";
import typescript from "react-syntax-highlighter/dist/esm/languages/prism/typescript";
import yaml from "react-syntax-highlighter/dist/esm/languages/prism/yaml";
import { vscDarkPlus } from "react-syntax-highlighter/dist/esm/styles/prism";
import rehypeSanitize, { defaultSchema } from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import { remarkCitationMarkers } from "@/lib/citation-markers";
import type { SourceCitation } from "@/lib/types";

SyntaxHighlighter.registerLanguage("bash", bash);
SyntaxHighlighter.registerLanguage("css", css);
SyntaxHighlighter.registerLanguage("go", go);
SyntaxHighlighter.registerLanguage("html", html);
SyntaxHighlighter.registerLanguage("java", java);
SyntaxHighlighter.registerLanguage("javascript", javascript);
SyntaxHighlighter.registerLanguage("json", json);
SyntaxHighlighter.registerLanguage("markdown", markdown);
SyntaxHighlighter.registerLanguage("python", python);
SyntaxHighlighter.registerLanguage("rust", rust);
SyntaxHighlighter.registerLanguage("sql", sql);
SyntaxHighlighter.registerLanguage("tsx", tsx);
SyntaxHighlighter.registerLanguage("typescript", typescript);
SyntaxHighlighter.registerLanguage("yaml", yaml);

const SANITIZE_SCHEMA = {
  ...defaultSchema,
  tagNames: [...(defaultSchema.tagNames ?? []), "span"],
};
const SUPPORTED_LANGUAGES = new Set([
  "bash",
  "css",
  "go",
  "html",
  "java",
  "javascript",
  "json",
  "markdown",
  "python",
  "rust",
  "sql",
  "tsx",
  "typescript",
  "yaml",
]);
const LANGUAGE_ALIASES: Record<string, string> = {
  cjs: "javascript",
  js: "javascript",
  jsx: "javascript",
  py: "python",
  sh: "bash",
  shell: "bash",
  ts: "typescript",
  yml: "yaml",
};

interface MarkdownAnswerProps {
  content: string;
  citations: SourceCitation[];
  onCitationClick: (numbers: number[]) => void;
}

export function MarkdownAnswer({ content, citations, onCitationClick }: MarkdownAnswerProps) {
  const availableNumbers = useMemo(() => new Set(citations.map((citation) => citation.n)), [citations]);
  const components: Components = {
    a({ href, children, ...props }) {
      if (!href) return <span>{children}</span>;
      return (
        <a href={href} target="_blank" rel="noreferrer noopener" {...props}>
          {children}
        </a>
      );
    },
    code({ className, children, ...props }) {
      const languageClass = /(?:^|\s)language-([\w+-]+)/.exec(className ?? "");
      const requestedLanguage = languageClass?.[1]?.toLowerCase();
      const language = requestedLanguage
        ? (LANGUAGE_ALIASES[requestedLanguage] ?? requestedLanguage)
        : null;
      const value = String(children).replace(/\n$/, "");

      if (language && SUPPORTED_LANGUAGES.has(language)) {
        return (
          <SyntaxHighlighter
            language={language}
            style={vscDarkPlus}
            PreTag="div"
            CodeTag="code"
            customStyle={{
              margin: 0,
              padding: "15px 16px",
              borderRadius: 0,
              background: "#1e1e1e",
              fontSize: "11px",
              lineHeight: 1.7,
              overflowX: "auto",
            }}
            codeTagProps={{ className: `language-${language}` }}
            wrapLongLines
          >
            {value}
          </SyntaxHighlighter>
        );
      }

      return (
        <code className={className ? `code-block-content ${className}` : "code-block-content"} {...props}>
          {children}
        </code>
      );
    },
    pre({ children }) {
      return <div className="markdown-code-frame">{children}</div>;
    },
    span({ children }) {
      const markerText = getPlainText(children);
      const match = /^\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]$/.exec(markerText);
      if (!match?.[1]) return <span>{children}</span>;
      const numbers = match[1].split(",").map((number) => Number(number.trim()));
      const available = numbers.filter((number) => availableNumbers.has(number));
      const label = numbers.join(", ");
      return (
        <button
          type="button"
          className="citation-marker"
          disabled={available.length === 0}
          aria-label={
            available.length === numbers.length
              ? `Open source citation${numbers.length === 1 ? "" : "s"} ${label}`
              : `Source citation ${label} is not available`
          }
          title={available.length === numbers.length ? "Open cited source" : "Source details are unavailable"}
          onClick={() => onCitationClick(available)}
        >
          {`[${label}]`}
        </button>
      );
    },
  };

  return (
    <div className="answer-text">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkCitationMarkers]}
        rehypePlugins={[[rehypeSanitize, SANITIZE_SCHEMA]]}
        components={components}
        skipHtml
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}

function getPlainText(value: React.ReactNode): string {
  if (typeof value === "string" || typeof value === "number") return String(value);
  if (Array.isArray(value)) return value.map(getPlainText).join("");
  return "";
}
