# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contains commands to manage skills for AI assistants."""

import os
import shutil
from pathlib import Path
from typing import Annotated

from click import Command, Context, Group

from huggingface_hub import constants
from huggingface_hub.errors import CLIError

from ..utils import disable_progress_bars
from . import _skills
from ._cli_utils import TokenOpt, _has_local_formatting_option, get_hf_api, typer_factory
from ._framework import Argument, Option
from ._output import out
from ._skills import DEFAULT_SKILL_ID


_SKILL_DESCRIPTION = (
    "Requires a terminal. Hugging Face Hub CLI (`hf`) for downloading, uploading, and managing"
    " models, datasets, spaces, buckets, repos, papers, jobs, and more on the Hugging Face Hub."
    " Use when: handling authentication;"
    " managing local cache;"
    " managing Hugging Face Buckets;"
    " running or scheduling jobs on Hugging Face infrastructure;"
    " managing Hugging Face repos;"
    " discussions and pull requests;"
    " browsing models, datasets and spaces;"
    " reading, searching, or browsing academic papers;"
    " managing collections;"
    " querying datasets;"
    " configuring spaces;"
    " setting up webhooks;"
    " or deploying and managing HF Inference Endpoints."
    " Make sure to use this skill whenever the user mentions"
    " 'hf', 'huggingface', 'Hugging Face', 'huggingface-cli', or 'hugging face cli',"
    " or wants to do anything related to the Hugging Face ecosystem."
    " Also use for cloud storage needs like training checkpoints, data pipelines, or agent traces."
    " Use even if the user doesn't explicitly ask for a CLI command."
    " Replaces the deprecated `huggingface-cli`."
)

_SKILL_YAML_PREFIX = f"""\
---
name: hf-cli
description: "{_SKILL_DESCRIPTION}"
compatibility: Requires a terminal where the `hf` CLI can be installed and run.
---

Install: `curl -LsSf https://hf.co/cli/install.sh | bash -s`.

The Hugging Face Hub CLI tool `hf` is available. IMPORTANT: The `hf` command replaces the deprecated `huggingface-cli` command.

Use `hf --help` to view available functions. Note that auth commands are now all under `hf auth` e.g. `hf auth whoami`.
"""

_SKILL_TIPS = """
## Scripting with `--json` and `jq`

Every `hf` command accepts `--format json` (or `--json`) and prints structured JSON to stdout (hints and warnings go to stderr). Pipe it into `jq` to extract exactly the fields you need instead of parsing tables or reading a large dump. Use `-q` when you only need IDs.

Examples:
```
# get the status of a Job (e.g. to poll it) without printing its whole spec
hf jobs inspect <job_id> --json | jq -r '.[0].status.stage'

# list the files of a repo
hf models info openai-community/gpt2 --json | jq -r '.siblings[].rfilename'

# pick a few fields from a search
hf models ls --search qwen --sort downloads --limit 5 --json | jq -r '.[] | "\\(.id)\\t\\(.downloads)"'

# check whether a Space is running
hf spaces info <space_id> --json | jq -r '.runtime.stage'
```

## Mounting repos as local filesystems

To mount Hub repositories or buckets as local filesystems — no download, no copy, no waiting — use `hf-mount`. Files are fetched on demand. GitHub: https://github.com/huggingface/hf-mount

Install: `brew install hf-mount`, or download a binary from https://github.com/huggingface/hf-mount/releases

Some command examples:
- `hf-mount start repo openai-community/gpt2 /tmp/gpt2` — mount a repo (read-only)
- `hf-mount start --hf-token $HF_TOKEN bucket myuser/my-bucket /tmp/data` — mount a bucket (read-write)
- `hf-mount status` / `hf-mount stop /tmp/data` — list or unmount

## Uploading agent session traces

The Hub renders raw `.jsonl` / `.json` session traces in its trace viewer, no conversion needed. Upload one with `hf upload myuser/agent-sessions <session.jsonl> --type dataset --private`, or `hf sync` a sessions folder to a bucket to keep sharing as you work.

Always default to `--private` unless asked otherwise: session traces can contain secrets, tokens, local paths, or private code, so review or redact before making them public.

How to pick between a dataset and a bucket? Choose a Storage Bucket for quick one-off sharing of a session trace or syncing sessions as you work, and a dataset for more structured publishing of multiple traces (for instance, to use them for model fine-tuning or RL post-training, or for statistical analysis)

## Tips

- Use `hf <command> --help` for full options, descriptions, usage, and real-world examples
- Authenticate with `hf auth login` or the `HF_TOKEN` env var
- If the user needs to create a scoped token for you, send a prefilled link instead of steps, e.g. `https://huggingface.co/settings/tokens/new?displayName=my-sync&repos=bucket:user/my-bucket&repoPermissions=repo.write`. They review it and click Create token. All params: https://huggingface.co/docs/hub/security-tokens#prefill-the-new-token-form-with-a-link
- Update the CLI with `hf update` (uses the correct command for the detected install method)
- Print this skill with `hf --skills`
"""

# Flags worth explaining in the common-options glossary. Self-explanatory flags
# (--namespace, --yes, --private, …) are omitted even if they appear frequently.
_COMMON_FLAG_ALLOWLIST = {"--quiet", "--type", "--format", "--revision"}
# Keep token out of inline command signatures to encourage env based auth, and formatting flags (documented once).
_INLINE_FLAG_EXCLUDE = {"--token", "--format", "--json", "--quiet"}

_COMMON_FLAG_HELP_OVERRIDES: dict[str, str] = {
    "--format": (
        "Output format: `auto` (default), `human`, `agent`, `json` or `quiet`; `--json` and `-q` are shortcuts. "
        "Accepted by every command except `hf sandbox exec`, `hf sandbox spawn` and `hf extensions exec`."
    ),
    "--type": "Repository type. Accepted values depend on the command: see the choices in its signature.",
}

# Consumed globally by `_consume_format_flags_for_leaf`, so documented once in the common-options glossary.
_GLOBAL_COMMON_FLAGS: dict[str, tuple[str, str]] = {
    "--format": ("--format", "Output format."),
    "--quiet": ("-q / --quiet", "Quiet output (one ID per line)."),
    "--no-truncate": ("--no-truncate", "Do not truncate values in human tables."),
}

skills_cli = typer_factory(help="Manage skills for AI assistants.")


def _type_hint(param) -> str:
    """Value hint for an option: enum choices inline as ``[a|b|c]``, otherwise the TYPE name.

    e.g. `--sort [downloads|likes|trending_score]` instead of `--sort CHOICE`.
    """
    choices = getattr(param.type, "choices", None)
    if choices:
        return "[" + "|".join(str(c) for c in choices) + "]"
    return getattr(param.type, "name", "").upper() or "VALUE"


def _format_params(cmd: Command) -> str:
    """Format positional params as UPPER_CASE (``[UPPER_CASE]`` if optional) and required options as ``--name TYPE``."""
    parts = []
    for p in cmd.params:
        if p.human_readable_name == "--help" or (p.name and p.name.startswith("_")):
            continue
        if not p.required:
            if p.param_type_name == "argument":
                parts.append(f"[{p.human_readable_name}]")
            continue
        long_name = next((o for o in getattr(p, "opts", []) if o.startswith("--")), None)
        if long_name is not None:
            type_name = _type_hint(p)
            parts.append(f"{long_name} {type_name}")
        elif p.name:
            parts.append(p.human_readable_name)
    return " ".join(parts)


def _alias_map(group: Group) -> dict[str, list[str]]:
    """Map each command name of a group to its aliases (e.g. ``{"list": ["ls"]}``)."""
    return getattr(group, "_alias_map", dict)()


def _collect_leaf_commands(
    group: Group, ctx: Context, path_parts: list[str]
) -> list[tuple[list[str], Command, list[str]]]:
    """Recursively walk a Click Group, returning (full_path_parts, cmd, aliases) for every leaf command."""
    leaves: list[tuple[list[str], Command, list[str]]] = []
    aliases = _alias_map(group)
    sub_ctx = Context(group, parent=ctx, info_name=path_parts[-1])
    for name in group.list_commands(sub_ctx):
        cmd = group.get_command(sub_ctx, name)
        if cmd is None or cmd.hidden:
            continue
        if materialize := getattr(cmd, "materialize", None):
            cmd = materialize()
        assert cmd is not None
        child_path = [*path_parts, name]
        if isinstance(cmd, Group):
            leaves.extend(_collect_leaf_commands(cmd, sub_ctx, child_path))
        else:
            leaves.append((child_path, cmd, aliases.get(name, [])))
    return leaves


def _iter_optional_params(cmd: Command):
    """Yield (param, long_name, short_name) for each optional, non-internal param."""
    for p in cmd.params:
        if p.required or p.human_readable_name == "--help":
            continue
        if p.name and p.name.startswith("_"):
            continue
        long_name = None
        short_name = None
        for opt in getattr(p, "opts", []):
            if opt.startswith("--"):
                long_name = long_name or opt
            elif opt.startswith("-"):
                short_name = opt
        if long_name:
            yield p, long_name, short_name


def _accepts_global_format_flags(cmd: Command) -> bool:
    """Return True if the leaf command accepts the global '--format' / '--json' / '-q' flags."""
    if cmd.context_settings.get("ignore_unknown_options"):
        return False
    return not _has_local_formatting_option(cmd)


def _get_flag_names(cmd: Command, *, exclude: set[str] | None = None) -> list[str]:
    """Return long-form flag names (--foo) for optional, non-internal params.

    Boolean flags are bare ('--dry-run').  Value-taking options include a type hint ('--include TEXT', '--max-workers INTEGER').
    """
    flags: list[str] = []
    for p, long_name, _short in _iter_optional_params(cmd):
        if exclude and long_name in exclude:
            continue
        if getattr(p, "is_flag", False):
            flags.append(long_name)
        else:
            type_name = _type_hint(p)
            flags.append(f"{long_name} {type_name}")
    return flags


def _compute_common_flags(
    leaf_commands: list[tuple[list[str], Command, list[str]]],
) -> dict[str, tuple[str, str]]:
    """Collect display info for flags in the allowlist."""
    flag_info: dict[str, tuple[str, str]] = {}

    for _path, cmd, _aliases in leaf_commands:
        for p, long_name, short_name in _iter_optional_params(cmd):
            if long_name not in _COMMON_FLAG_ALLOWLIST:
                continue
            # Prefer the version with a short form (e.g. "-q / --quiet" over just "--quiet")
            if long_name not in flag_info or (short_name and " / " not in flag_info[long_name][0]):
                display = f"{short_name} / {long_name}" if short_name else long_name
                help_text = (getattr(p, "help", None) or "").split("\n")[0].strip()
                flag_info[long_name] = (display, help_text)

    # Inject the global formatting flags as common flags whenever any leaf
    # command accepts them (the vast majority do).
    if any(_accepts_global_format_flags(cmd) for _path, cmd, _aliases in leaf_commands):
        for long_name, entry in _GLOBAL_COMMON_FLAGS.items():
            flag_info.setdefault(long_name, entry)

    return flag_info


def _render_leaf(path_parts: list[str], cmd: Command, aliases: list[str]) -> str:
    """Render a single leaf command as a markdown list entry."""
    help_text = (cmd.help or "").split("\n")[0].strip()
    if aliases:
        help_text = f"{help_text} [alias: {', '.join(aliases)}]"
    params = _format_params(cmd)
    parts = ["hf", *path_parts] + ([params] if params else [])
    entry = f"- `{' '.join(parts)}` — {help_text}"
    flags = _get_flag_names(cmd, exclude=_INLINE_FLAG_EXCLUDE)
    if flags:
        entry += f" `[{' '.join(flags)}]`"
    return entry


def build_skill_md() -> str:
    # Lazy import to avoid circular dependency (hf.py imports skills_cli from this module)
    from huggingface_hub import __version__
    from huggingface_hub.cli.hf import app

    click_app = app  # the app is already a click.Group
    ctx = Context(click_app, info_name="hf")

    top_level_aliases = _alias_map(click_app)
    top_level: list[tuple[list[str], Command, list[str]]] = []
    groups: list[tuple[str, Group]] = []
    for name in sorted(click_app.list_commands(ctx)):  # type: ignore[attr-defined]
        cmd = click_app.get_command(ctx, name)  # type: ignore[attr-defined]
        if cmd is None or cmd.hidden:
            continue
        if materialize := getattr(cmd, "materialize", None):
            cmd = materialize()
        assert cmd is not None
        if isinstance(cmd, Group):
            groups.append((name, cmd))
        else:
            top_level.append(([name], cmd, top_level_aliases.get(name, [])))

    group_leaves: list[tuple[str, list[tuple[list[str], Command, list[str]]]]] = []
    all_leaf_commands: list[tuple[list[str], Command, list[str]]] = list(top_level)
    for name, group in groups:
        leaves = _collect_leaf_commands(group, ctx, [name])
        group_leaves.append((name, leaves))
        all_leaf_commands.extend(leaves)

    common_flags = _compute_common_flags(all_leaf_commands)

    # wrap in list to widen list[LiteralString] -> list[str] for `ty`
    lines: list[str] = list(_SKILL_YAML_PREFIX.splitlines())
    lines.append("")
    lines.append(
        f"Generated with `huggingface_hub v{__version__}`. Run `hf skills update hf-cli -g` to regenerate (drop `-g` for a project-level install)."
    )
    lines.append("")
    lines.append("## Commands")
    lines.append("")

    for path_parts, cmd, aliases in top_level:
        lines.append(_render_leaf(path_parts, cmd, aliases))

    groups_dict = dict(groups)
    for name, leaves in group_leaves:
        group_cmd = groups_dict[name]
        help_text = (group_cmd.help or "").split("\n")[0].strip()
        if group_aliases := top_level_aliases.get(name):
            help_text = f"{help_text} [alias: {', '.join(group_aliases)}]"
        lines.append("")
        lines.append(f"### `hf {name}` — {help_text}")
        lines.append("")
        for path_parts, cmd, aliases in leaves:
            lines.append(_render_leaf(path_parts, cmd, aliases))

    if common_flags:
        lines.append("")
        lines.append("## Common options")
        lines.append("")
        for long_name, (display, help_text) in sorted(common_flags.items()):
            help_text = _COMMON_FLAG_HELP_OVERRIDES.get(long_name, help_text)
            if help_text:
                lines.append(f"- `{display}` — {help_text}")
            else:
                lines.append(f"- `{display}`")

    lines.extend(_SKILL_TIPS.splitlines())

    return "\n".join(lines)


def _remove_existing(path: Path, force: bool) -> None:
    """Remove existing file/directory/symlink if force is True, otherwise raise an error."""
    if not (path.exists() or path.is_symlink()):
        return
    if not force:
        raise CLIError(f"Skill already exists at {path}.\nRe-run with --force to overwrite.")
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _install_to(skills_dir: Path, skill_name: str, force: bool) -> Path:
    """Install a marketplace skill into a skills directory. Returns the installed path."""
    try:
        if skill_name.strip() == DEFAULT_SKILL_ID:
            return _skills.install_generated_skill(build_skill_md(), skills_dir, force=force)
        return _skills.add_skill(skill_name, skills_dir, force=force)
    except FileExistsError as exc:
        raise CLIError(f"{exc}\nRe-run with --force to overwrite.") from exc


def _create_symlink(agent_skills_dir: Path, skill_name: str, central_skill_path: Path, force: bool) -> Path:
    """Create a relative symlink from agent directory to the central skill location."""
    agent_skills_dir = agent_skills_dir.expanduser().resolve()
    agent_skills_dir.mkdir(parents=True, exist_ok=True)
    link_path = agent_skills_dir / skill_name

    _remove_existing(link_path, force)
    try:
        link_path.symlink_to(os.path.relpath(central_skill_path, agent_skills_dir))
    except OSError:
        # Windows needs Developer Mode or admin rights for symlinks.
        # Fall back to a copy: `hf skills update` walks both roots, so the copy stays in sync.
        shutil.copytree(central_skill_path, link_path)

    return link_path


def _resolve_update_roots(*, global_: bool, dest: Path | None) -> list[Path]:
    if dest is not None:
        if global_:
            raise CLIError("--dest cannot be combined with --global.")
        return [dest.expanduser().resolve()]

    if global_:
        roots = [constants.AGENTS_SKILLS_GLOBAL_PATH, constants.CLAUDE_SKILLS_GLOBAL_PATH]
    else:
        roots = [constants.AGENTS_SKILLS_LOCAL_PATH, constants.CLAUDE_SKILLS_LOCAL_PATH]
    return [root.expanduser().resolve() for root in roots]


@skills_cli.command("preview")
def skills_preview() -> None:
    """Print the generated `hf-cli` SKILL.md to stdout."""
    print(build_skill_md())


@skills_cli.command(
    "list | ls",
    examples=[
        "hf skills list",
        "hf skills list --format json",
    ],
)
def skills_list(
    token: TokenOpt = None,
) -> None:
    """List available skills from the Hugging Face marketplace."""
    install_locations: list[tuple[str, Path]] = [
        ("project", constants.AGENTS_SKILLS_LOCAL_PATH),
        ("project (claude)", constants.CLAUDE_SKILLS_LOCAL_PATH),
        ("global", constants.AGENTS_SKILLS_GLOBAL_PATH),
        ("global (claude)", constants.CLAUDE_SKILLS_GLOBAL_PATH),
    ]
    installed: dict[str, set[str]] = {}
    for label, root in install_locations:
        for skill_dir in _skills._iter_unique_skill_dirs([root]):
            installed.setdefault(skill_dir.name.lower(), set()).add(label)

    api = get_hf_api(token=token)
    with disable_progress_bars():
        skills = _skills._load_marketplace_skills(api)
    results = [
        {
            "name": skill.name,
            "description": skill.description or "",
            **{
                label: "yes" if label in installed.get(skill.name.lower(), set()) else ""
                for label, _ in install_locations
            },
        }
        for skill in skills
    ]
    out.table(
        results,
        id_key="name",
        alignments={"project": "right", "global": "right", "project (claude)": "right", "global (claude)": "right"},
    )


@skills_cli.command(
    "add",
    examples=[
        "hf skills add",
        "hf skills add huggingface-gradio --dest=~/my-skills",
        "hf skills add --global",
        "hf skills add huggingface-gradio --global",
    ],
)
def skills_add(
    name: Annotated[
        str,
        Argument(help="Marketplace skill name.", show_default=False),
    ] = DEFAULT_SKILL_ID,
    global_: Annotated[
        bool,
        Option(
            "--global",
            "-g",
            help="Install globally (user-level) instead of in the current project directory.",
        ),
    ] = False,
    dest: Annotated[
        Path | None,
        Option(
            help="Install into a custom destination (path to skills directory).",
        ),
    ] = None,
    force: Annotated[
        bool,
        Option(
            "--force",
            help="Overwrite existing skills in the destination.",
        ),
    ] = False,
) -> None:
    """Install a Hugging Face skill for an AI assistant.

    The default `hf-cli` skill is generated locally from the installed CLI version;
    other skills are downloaded from the Hugging Face marketplace.
    Default location is in the current directory (.agents/skills) or user-level (~/.agents/skills).
    The skill is also symlinked into Claude Code's skills directory (`.claude/skills` or `~/.claude/skills`,
    honoring `CLAUDE_CONFIG_DIR` when set), unless `--dest` is used.
    """
    if dest is not None:
        if global_:
            raise CLIError("--dest cannot be combined with --global.")
        skill_dest = _install_to(dest, name, force)
        print(f"Installed '{name}' to {skill_dest}")
        return

    # Install to central location, then expose it to Claude Code which only reads `.claude/skills`
    central_path = constants.AGENTS_SKILLS_GLOBAL_PATH if global_ else constants.AGENTS_SKILLS_LOCAL_PATH
    central_skill_path = _install_to(central_path, name, force)
    print(f"Installed '{name}' to central location: {central_skill_path}")

    claude_path = constants.CLAUDE_SKILLS_GLOBAL_PATH if global_ else constants.CLAUDE_SKILLS_LOCAL_PATH
    if claude_path.expanduser().resolve() == central_path.expanduser().resolve():
        print(f"{claude_path.expanduser()} already points to {central_path.expanduser()}, skipping symlink.")
    else:
        link_path = _create_symlink(claude_path, name, central_skill_path, force)
        print(f"Created symlink: {link_path}" if link_path.is_symlink() else f"Copied '{name}' to {link_path}")
    if not global_:
        out.hint(f"Run `hf skills add {name} --global` to install the skill globally instead.")


@skills_cli.command(
    "update",
    examples=[
        "hf skills update",
        "hf skills update hf-cli",
        "hf skills update huggingface-gradio --dest=~/my-skills",
        "hf skills update -g",
    ],
)
def skills_update(
    name: Annotated[
        str | None,
        Argument(help="Optional installed skill name to update.", show_default=False),
    ] = None,
    global_: Annotated[
        bool,
        Option(
            "--global",
            "-g",
            help="Use global skills directories instead of the current project.",
        ),
    ] = False,
    dest: Annotated[
        Path | None,
        Option(
            help="Update skills in a custom skills directory.",
        ),
    ] = None,
) -> None:
    """Update installed Hugging Face marketplace skills."""
    roots = _resolve_update_roots(global_=global_, dest=dest)

    results = _skills.update_skills(roots, selector=name, hf_cli_content=build_skill_md())
    if not results:
        print("No installed skills found.")
    for result in results:
        detail = f" ({result.detail})" if result.detail else ""
        print(f"{result.name}: {result.status}{detail}")

    if not global_ and dest is None:
        command = f"hf skills update {name} --global" if name else "hf skills update --global"
        out.hint(f"Run `{command}` to update globally installed skills instead.")
