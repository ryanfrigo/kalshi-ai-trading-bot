#!/bin/sh
# Install the Kalshi AI trading bot into its own folder, with its own Python.
#
#   curl -fsSL https://raw.githubusercontent.com/ryanfrigo/kalshi-ai-trading-bot/main/install.sh | sh
#
# It downloads this repository, makes a private Python environment inside the folder,
# writes a `bot` launcher and offers to set up your Kalshi keys. Package managers
# use their usual caches. With permission, uv can be installed in ~/.local/bin
# and can fetch Python. Only use a trusted source and private installation folder.
# Back up your files before updating. This replaces source files in place.
#
#   KALSHI_BOT_DIR      where to install (default: ~/kalshi-ai-trading-bot)
#   KALSHI_BOT_TARBALL  trusted HTTPS or file URL (default: main on GitHub)
set -eu
umask 077
unset CDPATH

DIR="${KALSHI_BOT_DIR:-$HOME/kalshi-ai-trading-bot}"
TARBALL="${KALSHI_BOT_TARBALL:-https://github.com/ryanfrigo/kalshi-ai-trading-bot/archive/refs/heads/main.tar.gz}"

say() { printf '%s\n' "$*"; }
die() { printf '\nInstall stopped: %s\n' "$*" >&2; exit 1; }

# Piped from curl, stdin is the script itself, so questions go to the terminal.
if [ -t 0 ]; then TTY=/dev/stdin; elif (: </dev/tty) 2>/dev/null; then TTY=/dev/tty; else TTY=""; fi
confirm() {  # confirm "question" -> 0 for yes. With no terminal the answer is no.
    [ -n "$TTY" ] || return 1
    printf '%s [y/N] ' "$1"
    read -r answer <"$TTY" || return 1
    case "$answer" in y|Y|yes|Yes|YES) return 0 ;; *) return 1 ;; esac
}

command -v curl >/dev/null 2>&1 || die "curl is needed and was not found."
command -v tar >/dev/null 2>&1 || die "tar is needed and was not found."

case "$DIR" in /*) ;; *) DIR="$PWD/$DIR" ;; esac
case "$DIR" in *[[:cntrl:]]*) die "choose a folder without control characters." ;; esac
while [ "$DIR" != "/" ] && [ "${DIR%/}" != "$DIR" ]; do DIR="${DIR%/}"; done
for dest in "$DIR" "$DIR/.venv" "$DIR/bot"; do
    [ ! -L "$dest" ] || die "the install folder, environment and launcher cannot be symbolic links."
done
# Linked worktrees and submodules use a file here. A broken link still marks
# something we must leave alone. Never unpack over a checkout or try to repair it.
if [ -e "$DIR/.git" ] || [ -L "$DIR/.git" ]; then
    die "$DIR is a git checkout. Use Git to update it, or set KALSHI_BOT_DIR to another folder."
fi
mkdir -p "$DIR"
DIR="$(cd -P "$DIR" && pwd -P)"
HOME_DIR="$(cd -P "$HOME" && pwd -P)" || die "could not find the home folder."
[ "$DIR" != "/" ] && [ "$DIR" != "$HOME_DIR" ] || die "choose a separate folder for the bot."
if [ -e "$DIR/bot" ]; then
    [ -f "$DIR/bot" ] && grep -q '^# Written by install\.sh\.' "$DIR/bot" ||
        die "an unrelated file named bot is already here. Choose a separate folder."
fi

# The folder as the user would type it: ~/kalshi-ai-trading-bot
case "$DIR" in "$HOME"/*) SHOW="~${DIR#"$HOME"}" ;; *) SHOW="$DIR" ;; esac

say "Kalshi AI trading bot installer"
say "  Folder: $SHOW"

# Download and validate in an empty directory. An earlier install must not
# supply a missing pyproject.toml or lose its source files on a bad download.
WORK="$(mktemp -d "$DIR/.install.XXXXXXXX")" || die "could not create a temporary folder."
trap 'rm -rf "$WORK"' 0
trap 'exit 1' HUP INT TERM
ARCHIVE="$WORK/source.tar.gz"
SOURCE="$WORK/source"
mkdir "$SOURCE"
say "  Downloading..."
curl -q -fsSL --proto '=https,file' --proto-redir '=https' -o "$ARCHIVE" -- "$TARBALL" \
    || die "the download failed. Check your connection and run the installer again."
tar -xzf "$ARCHIVE" -C "$SOURCE" --strip-components=1 || die "the download could not be unpacked."

is_bot() {
    [ -f "$1/kalshi_toolbox/__init__.py" ] && [ -f "$1/pyproject.toml" ] &&
        grep -Fqx 'name = "kalshi-ai-trading-bot"' "$1/pyproject.toml"
}
# Only regular files with one name and real directories are safe to copy
# over. Do not follow links from an existing tree into another project.
check_tree() {
    hazards="$(find "$1" \( -name .git -o \( ! -type d ! -type f \) -o \( -type f -links +1 \) \) -print)" \
        || die "could not inspect the source and destination."
    [ -z "$hazards" ] || die "a link, special file or nested git checkout would be overwritten. Choose a separate folder."
}
check_tree "$SOURCE"
is_bot "$SOURCE" || die "the download is not the bot's source."
UPDATE=no
for item in "$SOURCE"/* "$SOURCE"/.[!.]* "$SOURCE"/..?*; do
    [ -e "$item" ] || continue
    name="${item##*/}"
    case "$(printf '%s' "$name" | LC_ALL=C tr '[:upper:]' '[:lower:]')" in
        .env|.env.*|.venv|.install.*|bot|data|logs|*.pem|*.key|*.db*|*.sqlite*)
            die "the archive contains a reserved name. Use a clean source archive." ;;
    esac
    if [ -e "$DIR/$name" ] || [ -L "$DIR/$name" ]; then
        check_tree "$DIR/$name"
        UPDATE=yes
    fi
done
if [ "$UPDATE" = yes ] && ! is_bot "$DIR"; then
    die "this folder contains unrelated files. Set KALSHI_BOT_DIR to a separate folder."
fi

# 2. A Python 3.12 or 3.13. Older ones are refused by the package; 3.14 cannot build
#    two pinned dependencies yet.
UV=""
if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then UV="$HOME/.local/bin/uv"; fi

ENV_PY="$DIR/.venv/bin/python"
valid_environment() {
    [ -x "$ENV_PY" ] && "$ENV_PY" -I -c '
import os, sys
ok = (
    sys.version_info[:2] in ((3, 12), (3, 13))
    and sys.prefix != sys.base_prefix
    and os.path.samefile(sys.prefix, sys.argv[1])
)
sys.exit(0 if ok else 1)
' "$DIR/.venv" 2>/dev/null
}
PY=""
if [ -e "$DIR/.venv" ]; then
    # Never clear or re-create a pre-existing environment. Refuse to install
    # into a system Python if an old interpreter link now points outside it.
    if [ "$UPDATE" != yes ] || [ ! -f "$DIR/.venv/pyvenv.cfg" ] ||
        [ -L "$DIR/.venv/pyvenv.cfg" ] || [ -L "$DIR/.venv/bin" ] || ! valid_environment; then
        die "the existing .venv could not be verified. Keep it and set KALSHI_BOT_DIR to a separate folder."
    fi
    PY="$ENV_PY"
    if [ -z "$UV" ] && ! "$PY" -I -m pip --version >/dev/null 2>&1; then
        die "the existing .venv needs uv or pip. Keep it and install in a separate folder."
    fi
elif [ -z "$UV" ]; then
    for candidate in python3.12 python3.13 python3 python; do
        # Some Linux packages leave out the venv module or ensurepip.
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -I -c \
            'import sys, venv, ensurepip; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else 1)' 2>/dev/null; then
            PY="$(command -v "$candidate")"
            break
        fi
    done
fi

if [ -z "$UV" ] && [ -z "$PY" ]; then
    say ""
    say "  No usable Python 3.12 or 3.13 was found on this computer."
    say "  uv, a free tool from Astral, can fetch one. It goes in ~/.local/bin."
    if confirm "  Install uv now?"; then
        UV_SCRIPT="$WORK/uv-install.sh"
        curl -q -LsSf --proto =https -o "$UV_SCRIPT" https://astral.sh/uv/install.sh \
            || die "the uv installer did not download. Check your connection and run this again."
        UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh "$UV_SCRIPT" >/dev/null 2>&1 \
            || die "uv did not install. See https://docs.astral.sh/uv/ or install Python 3.12 from python.org, then run this again."
        UV="$HOME/.local/bin/uv"
        [ -x "$UV" ] || die "uv installed but was not found at $UV."
    else
        die "Python 3.12 is needed. Install it from https://www.python.org/downloads/ and run this again."
    fi
fi

# 3. A private environment inside the folder, and the bot in it.
say "  Installing (about a minute)..."
if [ ! -e "$DIR/.venv" ]; then
    mkdir "$DIR/.venv" || die "could not create a private environment folder."
    if [ -n "$UV" ]; then
        "$UV" venv --quiet --allow-existing --python 3.12 "$DIR/.venv" \
            || die "the Python environment could not be made."
    else
        "$PY" -I -m venv "$DIR/.venv" || die "the Python environment could not be made."
    fi
    valid_environment || die "could not verify the new Python environment."
fi
cp -R "$SOURCE/." "$DIR" || die "could not copy the source. Check space and permissions."
if [ -n "$UV" ]; then
    "$UV" pip install --quiet --python "$DIR/.venv/bin/python" -e "$DIR" \
        || die "the bot's packages did not install."
else
    "$ENV_PY" -I -m pip install --quiet --disable-pip-version-check -e "$DIR" \
        || die "the bot's packages did not install."
fi
[ -x "$DIR/.venv/bin/kalshi-bot" ] || die "the install finished but the kalshi-bot command is missing."

# 4. Run the module with the environment's interpreter. A pip-generated shell
# wrapper can expand dollar signs in paths that also contain spaces.
cat >"$WORK/bot" <<'LAUNCHER'
#!/bin/sh
# Written by install.sh. Runs the bot from its own folder, where its keys and data are.
unset CDPATH
HERE="$(cd "$(dirname "$0")" && pwd)" || exit 1
cd "$HERE" && exec "$HERE/.venv/bin/python" -I -m kalshi_toolbox.cli "$@"
LAUNCHER
chmod +x "$WORK/bot"
mv -f "$WORK/bot" "$DIR/bot"

say ""
say "Installed. Every command starts with:  $SHOW/bot"
say ""
say "  $SHOW/bot demo      see two bots trade on made-up markets (no account needed)"
say "  $SHOW/bot setup     connect your Kalshi account"
say ""

# 5. Offer the key setup. It only reads the account; it places no orders.
if [ -f "$DIR/.env" ] && [ -f "$DIR/kalshi_private_key.pem" ]; then
    say "Your keys from the last install are still in place."
elif confirm "Connect your Kalshi account now?"; then
    "$DIR/bot" setup <"$TTY" || say "Setup did not finish. Run it again with:  $SHOW/bot setup"
fi
