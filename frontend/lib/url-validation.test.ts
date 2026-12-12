import { describe, expect, it } from "vitest";
import { validateGitHubRepositoryUrl } from "./url-validation";

describe("GitHub URL client validation", () => {
  it.each([
    "https://github.com/owner/repository",
    "https://github.com/owner/repository.git",
    "https://github.com/owner/repository/",
    "https://github.com/owner/repository.git/",
  ])("accepts canonical repository URL %s", (url) => {
    expect(validateGitHubRepositoryUrl(url)).toBeNull();
  });

  it.each([
    "http://github.com/owner/repository",
    "https://github.com.evil.example/owner/repository",
    "https://github.com/owner/repository?tab=readme",
    "https://github.com/owner/repository/tree/main",
    " https://github.com/owner/repository",
    "https://github.com/../repository",
    "https://github.com/-owner/repository",
  ])("rejects non-canonical URL %s", (url) => {
    expect(validateGitHubRepositoryUrl(url)).not.toBeNull();
  });
});
