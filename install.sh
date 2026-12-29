#!/bin/sh
# Install the Kalshi AI trading bot into its own folder, with its own Python.
#
#   curl -fsSL https://raw.githubusercontent.com/ryanfrigo/kalshi-ai-trading-bot/main/install.sh | sh
#
# It downloads this repository, makes a private Python environment inside the folder,
# writes a `bot` launcher and offers to set up your Kalshi keys. Nothing is installed
# outside the folder, with one exception: when no usable Python 3.12 or 3.13 exists and
# you agree, uv (https://docs.astral.sh/uv/) goes in ~/.local/bin and the Python it
# fetches goes in uv's own folders. Run it again to update; your keys and data stay.
#
#   KALSHI_BOT_DIR      where to install (default: ~/kalshi-ai-trading-bot)
#   KALSHI_BOT_TARBALL  source archive (default: the main branch on GitHub)
set -eu

DIR="${KALSHI_BOT_DIR:-$HOME/kalshi-ai-trading-bot}"
TARBALL="${KALSHI_BOT_TARBALL:-https://github.com/ryanfrigo/kalshi-ai-trading-bot/archive/refs/heads/main.tar.gz}"

say() { printf '%s\n' "$*"; }
die() { printf '\nInstall stopped: %s\n' "$*" >&2; exit 1; }

# Piped from curl, stdin is the script itself, so questions go to the terminal.
if [ -t 0 ]; then TTY=/dev/stdin; elif (: </dev/tty) 2>/dev/null; then TTY=/dev/tty; else TTY=""; fi
confirm() {  # confirm "question" -> 0 for yes. With no terminal the answer is no.
    [ -n "$TTY" ] || return 1
    printf '%s [Y/n] ' "$1"
    read -r answer <"$TTY" || return 1
    case "$answer" in ""|y|Y|yes|Yes|YES) return 0 ;; *) return 1 ;; esac
}

command -v curl >/dev/null 2>&1 || die "curl is needed and was not found."
command -v tar >/dev/null 2>&1 || die "tar is needed and was not found."

[ -e "$DIR/.git" ] && die "$DIR is a git checkout. Update it with git pull, or set KALSHI_BOT_DIR to another folder."
# Unpacking replaces files, so stop at a folder that holds something else.
if [ ! -d "$DIR/kalshi_toolbox" ] && [ -n "$(ls -A "$DIR" 2>/dev/null | grep -vx '.download.tar.gz')" ]; then
    die "$DIR is not empty and is not a bot install. Set KALSHI_BOT_DIR to another folder. If an earlier install stopped halfway, delete this one first."
fi
mkdir -p "$DIR"
DIR="$(cd "$DIR" && pwd)"   # absolute, whatever KALSHI_BOT_DIR was

# The folder as the user would type it: ~/kalshi-ai-trading-bot
case "$DIR" in "$HOME"/*) SHOW="~${DIR#"$HOME"}" ;; *) SHOW="$DIR" ;; esac

say "Kalshi AI trading bot installer"
say "  Folder: $SHOW"

# 1. Download. Extracting over an older copy replaces the code and leaves .env, the
#    key file, the database and data/ alone: none of them is in the archive.
say "  Downloading..."
ARCHIVE="$DIR/.download.tar.gz"
curl -fsSL -o "$ARCHIVE" "$TARBALL" \
    || die "the download failed. Check your connection and run the installer again."
tar -xzf "$ARCHIVE" -C "$DIR" --strip-components=1 || die "the download could not be unpacked."
rm -f "$ARCHIVE"
[ -f "$DIR/pyproject.toml" ] || die "the download is not the bot's source."

# 2. A Python 3.12 or 3.13. Older ones are refused by the package; 3.14 cannot build
#    two pinned dependencies yet.
UV=""
if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then UV="$HOME/.local/bin/uv"; fi

PY=""
if [ -z "$UV" ]; then
    for candidate in python3.12 python3.13 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c \
            'import sys; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else 1)' 2>/dev/null; then
            PY="$(command -v "$candidate")"
            break
        fi
    done
fi

# Some Linux systems ship Python without the venv module; treat that as no Python.
if [ -n "$PY" ]; then
    if ! { "$PY" -m venv "$DIR/.venv" >/dev/null 2>&1 \
        && "$DIR/.venv/bin/python" -m pip --version >/dev/null 2>&1; }; then
        rm -rf "$DIR/.venv"
        PY=""
    fi
fi

if [ -z "$UV" ] && [ -z "$PY" ]; then
    say ""
    say "  No usable Python 3.12 or 3.13 was found on this computer."
    say "  uv, a free tool from Astral, can fetch one. It goes in ~/.local/bin."
    if confirm "  Install uv now?"; then
        UV_SCRIPT="$DIR/.uv-install.sh"
        curl -LsSf -o "$UV_SCRIPT" https://astral.sh/uv/install.sh \
            || die "the uv installer did not download. Check your connection and run this again."
        UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh "$UV_SCRIPT" >/dev/null 2>&1 \
            || die "uv did not install. See https://docs.astral.sh/uv/ or install Python 3.12 from python.org, then run this again."
        rm -f "$UV_SCRIPT"
        UV="$HOME/.local/bin/uv"
        [ -x "$UV" ] || die "uv installed but was not found at $UV."
    else
        die "Python 3.12 is needed. Install it from https://www.python.org/downloads/ and run this again."
    fi
fi

# 3. A private environment inside the folder, and the bot in it.
say "  Installing (about a minute)..."
if [ -n "$UV" ]; then
    "$UV" venv --quiet --allow-existing --python 3.12 "$DIR/.venv" \
        || die "the Python environment could not be made."
    "$UV" pip install --quiet --python "$DIR/.venv/bin/python" -e "$DIR" \
        || die "the bot's packages did not install."
else
    "$DIR/.venv/bin/python" -m pip install --quiet --disable-pip-version-check -e "$DIR" \
        || die "the bot's packages did not install."
fi
[ -x "$DIR/.venv/bin/kalshi-bot" ] || die "the install finished but the kalshi-bot command is missing."

# 4. A launcher, so nothing needs to be activated: ~/kalshi-ai-trading-bot/bot demo
cat >"$DIR/bot" <<'LAUNCHER'
#!/bin/sh
# Written by install.sh. Runs the bot from its own folder, where its keys and data are.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" && exec "$HERE/.venv/bin/kalshi-bot" "$@"
LAUNCHER
chmod +x "$DIR/bot"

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
