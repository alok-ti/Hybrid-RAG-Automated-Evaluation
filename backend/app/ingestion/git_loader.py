"""Safe, shallow Git operations and validated repository-tree enumeration."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import UUID

from app.core.config import Settings
from app.core.errors import (
    GitOperationError,
    InvalidRepositoryUrlError,
    LocalRepositoryDisabledError,
    RepositoryLimitError,
)
from app.core.logging import get_logger
from app.ingestion.url_validator import GitHubRepository, parse_github_url

logger = get_logger(__name__)
_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})\Z")
_BRANCH_RE = re.compile(r"[A-Za-z0-9._/-]+\Z")


@dataclass(frozen=True, slots=True)
class TreeFile:
    """A tracked tree entry and its safe checked-out path, when it is a file."""

    path: str
    absolute_path: Path | None
    size_bytes: int
    mode: str
    is_symlink: bool = False
    is_submodule: bool = False


@dataclass(frozen=True, slots=True)
class ChangedFiles:
    """Git diff paths grouped as additions, modifications, and deletions."""

    added: tuple[str, ...] = ()
    modified: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()


class GitLoader:
    """Clone and update one shallow repository under ``REPOS_DIR/{repo_id}``."""

    def __init__(
        self,
        settings: Settings,
        *,
        allow_local: bool | None = None,
    ) -> None:
        self.settings = settings
        self.allow_local = settings.ALLOW_LOCAL if allow_local is None else allow_local
        self.repo_root = settings.REPOS_DIR
        self.timeout_seconds = settings.GIT_TIMEOUT_SECONDS
        self._active_repo_id: str | None = None

    async def ensure_clone(
        self,
        url: str,
        branch: str | None = None,
        *,
        revision: str | None = None,
        local_path: Path | None = None,
    ) -> str:
        """Clone or shallow-sync a repository, optionally checking out an exact SHA.

        A local source is accepted only when ``allow_local`` is enabled. The
        public GitHub URL remains the repository identity even in local tests.
        ``revision`` accepts only a full lowercase SHA-1; it is fetched by that
        object ID and verified after checkout rather than interpreted as a ref.
        """
        repository = parse_github_url(url)
        if local_path is not None and not self.allow_local:
            raise LocalRepositoryDisabledError("Local Git sources are disabled")
        if branch is not None and revision is not None:
            raise GitOperationError("Branch and exact revision selection are mutually exclusive")
        if branch is not None:
            await self._validate_branch(branch, repository.repo_id)
        if revision is not None and re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise GitOperationError("Pinned revision must be a full lowercase SHA-1")

        source = repository.canonical_url
        local_source: Path | None = None
        if local_path is not None:
            try:
                local_source = local_path.resolve(strict=True)
            except OSError as exc:
                logger.error(
                    "local_repository_path_invalid",
                    repo_id=repository.repo_id,
                    stage="clone_validate",
                )
                raise GitOperationError("Local repository path does not exist") from exc
            if not local_source.is_dir():
                raise GitOperationError("Local repository source must be a Git work tree")
            source = str(local_source)
            await self._validate_local_source(local_source, repository.repo_id)

        checkout_started = False
        repo_dir = self.repo_root / repository.repo_id
        try:
            await asyncio.to_thread(self.repo_root.mkdir, parents=True, exist_ok=True)
            checkout_started = True
            self._active_repo_id = repository.repo_id
            if repo_dir.exists():
                await self._sync_existing(
                    repo_dir, source, branch, repository.repo_id, local_source
                )
            else:
                await self._clone_new(repo_dir, source, branch, repository.repo_id, local_source)
            if revision is not None:
                await self._checkout_revision(
                    repo_dir,
                    revision,
                    repository.repo_id,
                    allow_file_protocol=local_source is not None,
                )
            head_sha = await self._head_sha(repo_dir, repository.repo_id)
            if revision is not None and head_sha != revision:
                raise GitOperationError("Repository checkout did not match the pinned SHA")
            await self.list_files(head_sha, repository=repository)
            return head_sha
        except RepositoryLimitError:
            await self._remove_failed_checkout(repository.repo_id)
            raise
        except GitOperationError:
            if checkout_started:
                await self._remove_failed_checkout(repository.repo_id)
            raise
        except OSError as exc:
            if checkout_started:
                await self._remove_failed_checkout(repository.repo_id)
            logger.exception(
                "repository_checkout_failed",
                repo_id=repository.repo_id,
                stage="clone_or_sync",
            )
            raise GitOperationError("Repository checkout could not be prepared") from exc

    async def changed_files(
        self,
        from_sha: str,
        to_sha: str,
        *,
        repo_id: str | None = None,
    ) -> ChangedFiles:
        """Return added, modified, and deleted paths from ``git diff -M``.

        Renames become a deletion of the old path and an addition of the new
        path. A missing/shallow-boundary source SHA raises ``GitOperationError``
        so the pipeline can safely fall back to a full reindex.
        """
        _validate_sha(from_sha)
        _validate_sha(to_sha)
        repo_id = self._resolve_repo_id(repo_id)
        repo_dir = self.repo_root / repo_id
        output = await self._run_git(
            [
                "diff",
                "--name-status",
                "-M",
                "-z",
                "--end-of-options",
                from_sha,
                to_sha,
                "--",
            ],
            cwd=repo_dir,
            repo_id=repo_id,
            stage="diff",
        )
        return await asyncio.to_thread(_parse_changed_files, output)

    async def read_file_at_sha(
        self,
        repo_id: str,
        sha: str,
        path: str,
    ) -> bytes:
        """Read one regular tracked blob by immutable object ID and literal Git path.

        The caller-supplied path is validated and resolved through ``ls-tree``;
        it is never joined to the checkout filesystem or used as a revision.
        Symlinks, submodules, missing paths, and oversized files are rejected.
        """
        _validate_sha(sha)
        normalized_repo_id = self._resolve_repo_id(repo_id)
        validate_repository_path(path)
        repo_dir = self.repo_root / normalized_repo_id
        output = await self._run_git(
            [
                "ls-tree",
                "-r",
                "-z",
                "-l",
                "--full-tree",
                "--end-of-options",
                sha,
                "--",
                f":(literal){path}",
            ],
            cwd=repo_dir,
            repo_id=normalized_repo_id,
            stage="safe_context_tree_lookup",
        )
        matches = [entry for entry in output.split(b"\0") if entry]
        if len(matches) != 1:
            raise GitOperationError("Git context path is not a single tracked file")
        metadata, separator, raw_path = matches[0].partition(b"\t")
        if not separator or _decode_git_path(raw_path) != path:
            raise GitOperationError("Git context path did not match its tree entry")
        try:
            fields = metadata.decode("ascii", errors="strict").split(" ", 3)
        except UnicodeDecodeError as exc:
            raise GitOperationError("Git returned malformed context metadata") from exc
        if len(fields) != 4:
            raise GitOperationError("Git returned incomplete context metadata")
        mode, object_type, object_id, raw_size = fields
        if mode in {"120000", "160000"} or object_type != "blob":
            raise GitOperationError("Git context path is not a regular source file")
        _validate_sha(object_id)
        try:
            size_bytes = 0 if raw_size == "-" else int(raw_size)
        except ValueError as exc:
            raise GitOperationError("Git returned an invalid context file size") from exc
        if size_bytes > self.settings.MAX_FILE_BYTES:
            raise GitOperationError("Git context file exceeds the configured size limit")
        return await self._run_git(
            ["cat-file", "blob", object_id],
            cwd=repo_dir,
            repo_id=normalized_repo_id,
            stage="safe_context_blob_read",
        )

    async def remove_clone(self, repo_id: str) -> bool:
        """Remove a repository checkout only when it resolves beneath ``REPOS_DIR``."""
        normalized_repo_id = self._resolve_repo_id(repo_id)
        try:
            root = await asyncio.to_thread(self.repo_root.resolve, True)
            candidate = root / normalized_repo_id
            if not candidate.exists() and not candidate.is_symlink():
                return False
            resolved = await asyncio.to_thread(candidate.resolve, True)
            resolved.relative_to(root)
            if resolved == root or resolved.is_symlink():
                raise ValueError("repository checkout is not a removable directory")
            if not resolved.is_dir():
                raise ValueError("repository checkout is not a directory")
            await asyncio.to_thread(shutil.rmtree, resolved)
            return True
        except (OSError, ValueError) as exc:
            logger.error(
                "repository_checkout_cleanup_failed",
                repo_id=normalized_repo_id,
                stage="repo_cleanup",
                error_type=type(exc).__name__,
            )
            raise GitOperationError("Repository checkout could not be safely removed") from exc

    async def list_files(
        self,
        sha: str,
        *,
        repository: GitHubRepository | None = None,
        repo_id: str | None = None,
    ) -> list[TreeFile]:
        """List safe tracked blob paths for ``sha`` using ``git ls-tree``."""
        _validate_sha(sha)
        selected_repo_id = repository.repo_id if repository is not None else repo_id
        repo_id = self._resolve_repo_id(selected_repo_id)
        repo_dir = self.repo_root / repo_id
        output = await self._run_git(
            ["ls-tree", "-r", "-z", "-l", "--full-tree", "--end-of-options", sha],
            cwd=repo_dir,
            repo_id=repo_id,
            stage="list_files",
        )
        return await asyncio.to_thread(self._parse_tree_output, output, repo_dir, repo_id)

    def _parse_tree_output(self, output: bytes, repo_dir: Path, repo_id: str) -> list[TreeFile]:
        try:
            root = repo_dir.resolve(strict=True)
        except OSError as exc:
            logger.exception(
                "repository_checkout_path_invalid", repo_id=repo_id, stage="list_files"
            )
            raise GitOperationError("Repository checkout path could not be verified") from exc
        entries: list[TreeFile] = []
        total_size = 0
        for raw_entry in output.split(b"\0"):
            if not raw_entry:
                continue
            metadata, separator, raw_path = raw_entry.partition(b"\t")
            if not separator:
                raise GitOperationError("Git returned a malformed tree entry")
            try:
                metadata_fields = metadata.decode("ascii", errors="strict").split(" ", 3)
            except UnicodeDecodeError as exc:
                raise GitOperationError("Git returned non-ASCII tree metadata") from exc
            if len(metadata_fields) != 4:
                raise GitOperationError("Git returned an incomplete tree entry")
            mode, object_type, _, raw_size = metadata_fields
            path = _decode_git_path(raw_path)
            validate_repository_path(path)
            if object_type not in {"blob", "commit"}:
                continue
            try:
                size_bytes = 0 if raw_size == "-" else int(raw_size)
            except ValueError as exc:
                raise GitOperationError("Git returned an invalid tracked file size") from exc
            total_size += size_bytes
            candidate = repo_dir.joinpath(*PurePosixPath(path).parts)
            if not _is_inside_lexically(candidate, root):
                raise GitOperationError("A tracked path escaped the repository checkout")

            is_symlink = mode == "120000"
            is_submodule = mode == "160000" or object_type == "commit"
            absolute_path: Path | None = None
            if not is_symlink and not is_submodule:
                try:
                    if candidate.is_symlink():
                        is_symlink = True
                    else:
                        resolved = candidate.resolve(strict=True)
                        resolved.relative_to(root)
                        if not resolved.is_file():
                            raise OSError("tracked tree entry is not a regular file")
                        absolute_path = resolved
                except (OSError, ValueError) as exc:
                    logger.error(
                        "tracked_file_path_invalid",
                        repo_id=repo_id,
                        path=path,
                        stage="list_files",
                        error_type=type(exc).__name__,
                    )
                    raise GitOperationError("A tracked file path could not be verified") from exc
            entries.append(
                TreeFile(
                    path=path,
                    absolute_path=absolute_path,
                    size_bytes=size_bytes,
                    mode=mode,
                    is_symlink=is_symlink,
                    is_submodule=is_submodule,
                )
            )
            if len(entries) > self.settings.MAX_FILES:
                logger.error(
                    "repository_file_limit_exceeded",
                    repo_id=repo_id,
                    stage="list_files",
                    files_seen=len(entries),
                    limit=self.settings.MAX_FILES,
                )
                raise RepositoryLimitError("Repository exceeds the configured tracked-file limit")

        size_limit = self.settings.MAX_REPO_MB * 1024 * 1024
        if total_size > size_limit:
            logger.error(
                "repository_size_limit_exceeded",
                repo_id=repo_id,
                stage="list_files",
                size_bytes=total_size,
                limit_bytes=size_limit,
            )
            raise RepositoryLimitError("Repository exceeds the configured source-size limit")
        return entries

    async def _remove_failed_checkout(self, repo_id: str) -> None:
        """Best-effort remove partial or over-limit state without hiding the cause."""
        try:
            await self.remove_clone(repo_id)
        except GitOperationError as exc:
            logger.error(
                "failed_repository_checkout_cleanup_failed",
                repo_id=repo_id,
                stage="clone_cleanup",
                error_type=type(exc).__name__,
            )

    async def _clone_new(
        self,
        repo_dir: Path,
        source: str,
        branch: str | None,
        repo_id: str,
        local_source: Path | None,
    ) -> None:
        await asyncio.to_thread(repo_dir.parent.mkdir, parents=True, exist_ok=True)
        args = [
            "clone",
            "--depth=1",
            "--single-branch",
            "--no-tags",
            "--no-recurse-submodules",
        ]
        if branch is not None:
            args.extend(["--branch", branch])
        args.extend(["--", source, str(repo_dir)])
        await self._run_git(
            args,
            cwd=None,
            repo_id=repo_id,
            stage="clone",
            allow_file_protocol=local_source is not None,
        )

    async def _sync_existing(
        self,
        repo_dir: Path,
        source: str,
        branch: str | None,
        repo_id: str,
        local_source: Path | None,
    ) -> None:
        if not repo_dir.is_dir():
            raise GitOperationError("Repository checkout path exists but is not a directory")
        remote = await self._run_git(
            ["remote", "get-url", "origin"], cwd=repo_dir, repo_id=repo_id, stage="remote_check"
        )
        existing_remote = os.fsdecode(remote).strip()
        if local_source is None:
            try:
                existing_identity = parse_github_url(existing_remote).canonical_url
                expected_identity = parse_github_url(source).canonical_url
            except InvalidRepositoryUrlError as exc:
                logger.error("repository_remote_invalid", repo_id=repo_id, stage="remote_check")
                raise GitOperationError("Existing clone origin is not a valid GitHub URL") from exc
        else:
            try:
                existing_identity = str(Path(existing_remote).resolve(strict=True))
            except OSError as exc:
                raise GitOperationError("Existing local clone source is unavailable") from exc
            expected_identity = str(local_source)
        if existing_identity != expected_identity:
            logger.error("repository_remote_mismatch", repo_id=repo_id, stage="remote_check")
            raise GitOperationError("Existing clone origin does not match the requested repository")

        fetch_args = ["fetch", "--depth=1", "--no-tags", "--no-recurse-submodules", "origin"]
        if branch is not None:
            fetch_args.append(branch)
        await self._run_git(
            fetch_args,
            cwd=repo_dir,
            repo_id=repo_id,
            stage="fetch",
            allow_file_protocol=local_source is not None,
        )
        await self._run_git(
            ["reset", "--hard", "FETCH_HEAD"],
            cwd=repo_dir,
            repo_id=repo_id,
            stage="checkout_reset",
            allow_file_protocol=local_source is not None,
        )

    async def _checkout_revision(
        self,
        repo_dir: Path,
        revision: str,
        repo_id: str,
        *,
        allow_file_protocol: bool,
    ) -> None:
        """Fetch and detach at one exact commit object ID, never a symbolic ref."""
        await self._run_git(
            ["fetch", "--depth=1", "--no-tags", "--no-recurse-submodules", "origin", revision],
            cwd=repo_dir,
            repo_id=repo_id,
            stage="fetch_pinned_revision",
            allow_file_protocol=allow_file_protocol,
        )
        await self._run_git(
            ["reset", "--hard", "FETCH_HEAD"],
            cwd=repo_dir,
            repo_id=repo_id,
            stage="checkout_pinned_revision",
            allow_file_protocol=allow_file_protocol,
        )

    async def _head_sha(self, repo_dir: Path, repo_id: str) -> str:
        output = await self._run_git(
            ["rev-parse", "--verify", "HEAD^{commit}"],
            cwd=repo_dir,
            repo_id=repo_id,
            stage="head_sha",
        )
        sha = os.fsdecode(output).strip()
        _validate_sha(sha)
        return sha.lower()

    async def _validate_branch(self, branch: str, repo_id: str) -> None:
        if not branch or branch.startswith("-") or _BRANCH_RE.fullmatch(branch) is None:
            raise GitOperationError("Branch name is invalid")
        await self._run_git(
            ["check-ref-format", "--branch", branch],
            cwd=None,
            repo_id=repo_id,
            stage="validate_branch",
        )

    async def _validate_local_source(self, local_source: Path, repo_id: str) -> None:
        await self._run_git(
            ["rev-parse", "--is-inside-work-tree"],
            cwd=local_source,
            repo_id=repo_id,
            stage="validate_local_source",
            allow_file_protocol=True,
        )

    async def _run_git(
        self,
        arguments: Sequence[str],
        *,
        cwd: Path | None,
        repo_id: str,
        stage: str,
        allow_file_protocol: bool = False,
    ) -> bytes:
        """Run Git without a shell, with a bounded timeout and isolated config."""
        with tempfile.TemporaryDirectory(prefix="codebase-rag-hooks-") as hooks_dir:
            git_arguments = ["-c", f"core.hooksPath={hooks_dir}"]
            if allow_file_protocol:
                git_arguments.extend(["-c", "protocol.file.allow=always"])
            if cwd is not None:
                git_arguments.extend(["-C", str(cwd)])
            git_arguments.extend(arguments)
            env = _git_environment(allow_file_protocol=allow_file_protocol)
            try:
                process = await asyncio.create_subprocess_exec(
                    "git",
                    *git_arguments,
                    cwd=None,
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=(os.name == "posix"),
                )
            except OSError as exc:
                logger.exception("git_process_start_failed", repo_id=repo_id, stage=stage)
                raise GitOperationError("Git could not be started") from exc
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(), timeout=self.timeout_seconds
                )
            except TimeoutError as exc:
                _kill_process(process)
                await process.communicate()
                logger.error(
                    "git_operation_timed_out",
                    repo_id=repo_id,
                    stage=stage,
                    timeout_seconds=self.timeout_seconds,
                )
                raise GitOperationError(f"Git {stage} exceeded its hard timeout") from exc
            except asyncio.CancelledError:
                _kill_process(process)
                await process.communicate()
                logger.warning("git_operation_cancelled", repo_id=repo_id, stage=stage)
                raise
            if process.returncode != 0:
                logger.error(
                    "git_command_failed",
                    repo_id=repo_id,
                    stage=stage,
                    returncode=process.returncode,
                    stderr_bytes=len(stderr),
                )
                raise GitOperationError(f"Git {stage} failed (exit {process.returncode})")
            return stdout

    def _resolve_repo_id(self, repo_id: str | None) -> str:
        if repo_id is None:
            repo_id = self._active_repo_id
        if repo_id is None:
            raise GitOperationError("Git operation requires a repository identity")
        try:
            return str(UUID(repo_id))
        except ValueError as exc:
            raise GitOperationError("Repository identity must be a UUID") from exc


def _git_environment(*, allow_file_protocol: bool) -> dict[str, str]:
    """Build a minimal Git environment without inheriting application secrets."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key in {"PATH", "HOME", "TMPDIR", "TEMP", "LANG", "LC_ALL", "SYSTEMROOT"}
    }
    env.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ALLOW_PROTOCOL": "https:file" if allow_file_protocol else "https",
        }
    )
    return env


def _kill_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
    else:
        process.kill()


def _validate_sha(sha: str) -> None:
    if _SHA_RE.fullmatch(sha) is None:
        raise GitOperationError("Git revision must be a full hexadecimal object ID")


def validate_repository_path(path: str) -> None:
    pure_path = PurePosixPath(path)
    if (
        not path
        or "\x00" in path
        or "\\" in path
        or pure_path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise GitOperationError("Git returned an unsafe tracked path")


def _decode_git_path(raw_path: bytes) -> str:
    path = os.fsdecode(raw_path)
    validate_repository_path(path)
    return path


def _is_inside_lexically(candidate: Path, root: Path) -> bool:
    try:
        candidate.absolute().relative_to(root.absolute())
    except ValueError:
        return False
    return True


def _parse_changed_files(output: bytes) -> ChangedFiles:
    fields = output.split(b"\0")
    added: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []
    index = 0
    while index < len(fields) and fields[index]:
        try:
            status = fields[index].decode("ascii", errors="strict")
        except UnicodeDecodeError as exc:
            raise GitOperationError("Git returned a malformed diff status") from exc
        index += 1
        if status.startswith(("R", "C")):
            if index + 1 >= len(fields):
                raise GitOperationError("Git returned an incomplete rename record")
            old_path = _decode_git_path(fields[index])
            new_path = _decode_git_path(fields[index + 1])
            deleted.append(old_path)
            added.append(new_path)
            index += 2
            continue
        if index >= len(fields):
            raise GitOperationError("Git returned an incomplete diff record")
        path = _decode_git_path(fields[index])
        index += 1
        status_code = status[:1]
        if status_code == "A":
            added.append(path)
        elif status_code == "D":
            deleted.append(path)
        elif status_code in {"M", "T"}:
            modified.append(path)
        else:
            raise GitOperationError(f"Unsupported Git diff status: {status_code}")

    return ChangedFiles(
        added=tuple(sorted(set(added))),
        modified=tuple(sorted(set(modified))),
        deleted=tuple(sorted(set(deleted))),
    )
