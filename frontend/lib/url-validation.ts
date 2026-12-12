const URL_PATTERN =
  /^https:\/\/github\.com\/([A-Za-z0-9._-]{1,100})\/([A-Za-z0-9._-]{1,104})(?:\.git)?\/?$/;
const COMPONENT_PATTERN = /^[A-Za-z0-9._-]{1,100}$/;

export function validateGitHubRepositoryUrl(value: string): string | null {
  if (
    value.length === 0 ||
    value.length > 2048 ||
    value !== value.trim() ||
    /[\u0000-\u001f\u007f]/.test(value)
  ) {
    return "Enter a canonical GitHub HTTPS repository URL.";
  }

  const match = URL_PATTERN.exec(value);
  if (!match) {
    return "Use https://github.com/owner/repository (an optional .git suffix is allowed).";
  }

  const [rawOwner, rawRepository] = match.slice(1);
  const repository = rawRepository.endsWith(".git")
    ? rawRepository.slice(0, -4)
    : rawRepository;
  if (!isValidComponent(rawOwner) || !isValidComponent(repository)) {
    return "The GitHub owner and repository must be valid ASCII path components.";
  }
  return null;
}

function isValidComponent(value: string): boolean {
  return (
    COMPONENT_PATTERN.test(value) &&
    !value.startsWith("-") &&
    value !== "." &&
    value !== ".."
  );
}
