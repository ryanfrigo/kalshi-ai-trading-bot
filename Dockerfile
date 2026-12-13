# A container that runs the bot on a schedule. Dry-run unless KALSHI_DAILY_MODE=live.
# Your keys are passed in as environment variables at run time; none are in the image.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE cli.py ./
COPY kalshi_toolbox ./kalshi_toolbox
COPY deploy/docker/start.sh /usr/local/bin/start-bot
RUN pip install -e . && chmod +x /usr/local/bin/start-bot \
    && useradd --create-home bot && mkdir -p /app/data /app/logs && chown -R bot /app

# No VOLUME line: Railway refuses a Dockerfile that has one. Mount a volume at /app/data.
USER bot
CMD ["start-bot"]
