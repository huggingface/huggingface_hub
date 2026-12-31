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
from ._cli_utils import TokenOpt, get_hf_api, typer_factory
from ._framework import Argument, Option
from ._output import out
from ._skills import DEFAULT_SKILL_ID


_SKILL_DESCRIPTION = (
    "Requires a terminal. Hugging Face Hub CLI (`hf`): download, upload and manage models, datasets, Spaces,"
    " buckets, repos, Jobs, papers, collections, discussions, webhooks and Inference Endpoints."
    " Use whenever the user mentions hf, Hugging Face or huggingface-cli, or needs Hub storage or compute"
    " for checkpoints, data, agent traces, training or inference."
    " Do not use without a terminal, or for Python code that only uses Hugging Face libraries without a Hub action."
)

_SKILL_YAML_PREFIX = f"""\
---
name: hf-cli
description: "{_SKILL_DESCRIPTION}"
compatibility: Requires a terminal where the `hf` CLI can be installed and run.
---
"""

_SKILL_INTRO = """\
`hf` replaces the deprecated `huggingface-cli`. Install: `curl -LsSf https://hf.co/cli/install.sh | bash -s`.

## Commands

Only command names are listed here. Run `hf <command> --help` before using a command for the first time: it prints its arguments, flags and examples. Do not guess flags.
"""

_SKILL_TIPS = """\
## Golden paths

Check the login first:
```bash
hf auth whoami
```
If logged out, ask the user to run `hf auth login` or set `HF_TOKEN`. If they need to create a scoped token for you, send a prefilled link instead of steps, e.g. `https://huggingface.co/settings/tokens/new?displayName=my-sync&repos=bucket:user/my-bucket&repoPermissions=repo.write` (all params: https://huggingface.co/docs/hub/security-tokens#prefill-the-new-token-form-with-a-link).

If `whoami` prints an `agent`, you act for `user` through an agent account:
- Create repos under `<user>/`, never `<agent>/`: agents have no namespace.
- You can only write to repos this agent created. For other public repos, open a PR (`--create-pr`).
- To log in as an agent, the user approves `hf auth login` from their own account and picks the agent under "Log in as".

Deploy a static Space and check it:
```bash
hf repos create myuser/my-space --type space --sdk static
hf upload myuser/my-space ./site --type space
hf spaces wait myuser/my-space || hf spaces logs myuser/my-space --build
```

Run a GPU Job and check it (`--secrets HF_TOKEN` passes your local token):
```bash
hf jobs hardware   # pick an `available` flavor
hf jobs uv run --flavor a10g-small --timeout 2h --scheduling-timeout 10m --secrets HF_TOKEN -d --label project=my-exp train.py
hf jobs wait JOB_ID || hf jobs logs JOB_ID
```

Push a container image to the Hub registry (`cr.hf.co`) and use it in a Job (needs the `hf-containers` extension):
```bash
hf extensions install hf-containers
hf containers create myuser/my-app --private
hf containers build -t cr.hf.co/myuser/my-app:v1 .   # or copy an existing image: hf containers copy python:3.12 cr.hf.co/myuser/my-app:v1
hf jobs run cr.hf.co/myuser/my-app:v1 python train.py
```

Share an agent session trace (the Hub's trace viewer renders raw `.jsonl` / `.json`, no conversion needed):
```bash
hf upload myuser/agent-sessions ./session.jsonl --type dataset --private
hf datasets ls myuser/agent-sessions
```

Or keep a sessions folder synced to a bucket as you work:
```bash
hf buckets create myuser/agent-sessions --private
hf sync ./sessions hf://buckets/myuser/agent-sessions
```

Always default to `--private` unless asked otherwise: session traces can contain secrets, tokens, local paths, or private code, so review or redact before making them public.

## Choosing the right resource

- Dataset repo vs bucket: use a repo for data to publish, share or version (git-based, keeps history); use a bucket (`hf buckets`, `hf sync`) for mutable S3-like storage without history, e.g. checkpoints, logs and intermediate artifacts. For session traces, a bucket suits quick sharing or syncing as you work, a dataset suits publishing many traces (e.g. for fine-tuning, RL post-training or analysis).
- Job vs sandbox: use `hf jobs` to run one command to completion (training, batch inference, evals, scheduled tasks); use `hf sandbox` for a machine to iterate on with repeated `exec` and `cp` calls, and kill it when done.
- `hf jobs uv run script.py` installs the script's dependencies (inline metadata or `--with`); `hf jobs run IMAGE COMMAND...` runs any Docker image.
- Group related Jobs (a sweep, retries, runs of one experiment or app) under a shared label with a unique `--name` each, e.g. `--label project=my-exp-123` or `--label app=my-app`: they are grouped in the UI and `hf jobs ls --label project=my-exp-123` lists them. Tag an existing Job with `hf jobs labels JOB_ID --name NAME --label project=my-exp-123` (`--label` replaces all its labels).

## Finding and moving files

- Search with `hf models ls` / `hf datasets ls` (`--search`, `--filter`, `--author`, `--sort`, `--limit`), `hf spaces search QUERY` and `hf papers search QUERY`; `hf datasets sql "SELECT ..."` queries a dataset's parquet files with DuckDB without downloading it.
- Remote files are addressed as `hf://[datasets/|spaces/|buckets/]namespace/name[@revision]/path` (no prefix means a model repo; buckets have no revision).
- `hf models ls REPO_ID` (same for datasets, Spaces and `hf buckets ls`) lists remote files and `hf models card REPO_ID` prints the README, without downloading anything.
- `hf download` stores files in the local cache and prints their path: pass filenames or `--include` / `--exclude` globs to fetch only what is needed, `--dry-run` to check sizes first, and `--local-dir` to get plain files in a folder.
- `hf upload` creates the repo if needed and resumes an interrupted upload when re-run. `hf cp` copies single files between local paths, repos and buckets (`-` for stdin/stdout); `hf sync` syncs folders with buckets.
- To read a repo or bucket as a local folder without downloading it, mount it with `hf-mount` (https://github.com/huggingface/hf-mount).

## Output and scripting

- Output is compact when an AI agent is detected; force a format with `--format [agent|auto|human|json|quiet]`, and pass `--no-truncate` for full values in human tables.
- Use `--json` and pipe into `jq` to extract only the fields you need (e.g. `hf models info openai-community/gpt2 --json | jq -r '.siblings[].rfilename'`); use `-q` to print one ID per line (e.g. `hf jobs ls -q | xargs hf jobs wait`).
- Lines starting with `Hint:` go to stderr, so stdout stays parseable; read them, they often name the next command to run.

## Staying up to date

`hf update` updates the CLI and this skill, and `hf extensions update` updates all installed extensions; `hf --skills` prints the skill.
"""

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


def _with_aliases(name: str, aliases: list[str]) -> str:
    return f"{name} ({', '.join(aliases)})" if aliases else name


def build_skill_md() -> str:
    # Lazy import to avoid circular dependency (hf.py imports skills_cli from this module)
    from huggingface_hub import __version__
    from huggingface_hub.cli.hf import app

    ctx = Context(app, info_name="hf")
    top_level_aliases = _alias_map(app)
    entries: list[str] = []
    for name in sorted(app.list_commands(ctx)):  # type: ignore[attr-defined]
        cmd = app.get_command(ctx, name)  # type: ignore[attr-defined]
        if cmd is None or cmd.hidden:
            continue
        if materialize := getattr(cmd, "materialize", None):
            cmd = materialize()
        assert cmd is not None
        help_text = (cmd.help or "").split("\n")[0].strip().rstrip(".")
        label = "hf " + _with_aliases(name, top_level_aliases.get(name, []))
        if isinstance(cmd, Group):
            subcommands = ", ".join(
                f"`{_with_aliases(' '.join(path[1:]), aliases)}`"
                for path, _, aliases in _collect_leaf_commands(cmd, ctx, [name])
            )
            entries.append(f"- `{label}` — {help_text}: {subcommands}")
        else:
            params = _format_params(cmd)
            entries.append(f"- `{label}{' ' + params if params else ''}` — {help_text}")

    return "\n".join(
        [
            _SKILL_YAML_PREFIX,
            f"Generated with `huggingface_hub v{__version__}`. {_SKILL_INTRO}",
            *entries,
            "",
            _SKILL_TIPS,
        ]
    ).rstrip("\n")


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
