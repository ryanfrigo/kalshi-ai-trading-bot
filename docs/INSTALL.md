# Install and update safely

To try a strategy without an account, start with the [offline tour](TOUR.md). It needs no installer. For a Python project use the [checkout instructions](../README.md#try-this-preview).

The [one-line install](../README.md#install-the-default-branch) downloads `main`. Review the [script it runs](https://github.com/ryanfrigo/kalshi-ai-trading-bot/blob/main/install.sh). The changes below apply to [the preview installer](../install.sh). Its default source is also `main`.

## Choose a folder

- For a Git checkout, linked worktree or submodule, use Git. Review local edits before updating.
- For a new install, choose an empty, private directory. The default is `~/kalshi-ai-trading-bot`. The installer writes source, a private `.venv` and a `bot` launcher. Python package managers can use their usual caches and download packages.
- For an existing installation, stop any processes using that folder before updating. Keep a private backup of the whole folder, including hidden files. An update replaces source in place and can change dependencies. It does not remove obsolete files. Use a fresh directory when comparing versions.

Press Enter to skip connecting an account. The preview installer also asks before installing uv itself. A previously installed uv may fetch Python. The simulation works without keys.

## What a stopped install means

| Message mentions | How to recover |
| --- | --- |
| Git, a link, unrelated files or a special file | Leave that directory alone. Choose a fresh folder with `KALSHI_BOT_DIR`. |
| Download, reserved name or source | Check the archive and its origin. The script examines a separate copy first. Old project files cannot complete a missing download. |
| Existing `.venv` | The script requires a working, local Python 3.12 or 3.13 environment. Keep the old directory intact. Try a fresh install elsewhere. |
| Copying files or installing packages | Source or packages may already have changed. Keep the backup. Retry in a fresh folder and run the checks below before using it. |

Use only a trusted folder, source and package index. These checks cannot authenticate an archive, sandbox package code, protect against a concurrent writer or roll back an interrupted copy. Never send the installation folder, keys, logs or account files with a bug report.

## Rehearse an update on macOS or Linux

Start inside a clean preview checkout. Inspect the commit and `install.sh`. These commands use a private temporary directory and a local archive of committed files. Dependency installation may still require a network connection. Decline account setup on both passes.

```sh
git status --short
git log -1 --oneline
scratch="$(mktemp -d /tmp/kalshi-preview.XXXXXXXX)" &&
git archive --format=tar.gz --prefix=preview/ -o "$scratch/source.tar.gz" HEAD &&
KALSHI_BOT_DIR="$scratch/tool" KALSHI_BOT_TARBALL="file://$scratch/source.tar.gz" sh install.sh &&
"$scratch/tool/bot" self-test &&
"$scratch/tool/bot" tour
```

Open the tour at the printed path. Rerun the last three commands in the same terminal to test the upgrade. Keep the same `scratch` value. The tour is fictional and self-contained. If you need help, review the [installation issue template](../.github/ISSUE_TEMPLATE/installation.yml) before sharing anything.
