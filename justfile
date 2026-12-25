default:
    @python3 scripts/strata.py

# Host-safe repository structure, selected setup regressions, plugin and
# DeepSeek host contracts, script tests, lint/format, and whitespace.
quality:
    python3 scripts/strata.py quality

# The serve suite over the OpenAI/Anthropic-compatible server, the tool-call
# parser, prompt encoding and the frontend under terminal/serve/.
serve-tests:
    PYTHONPATH=terminal uv run --no-project --with jinja2 --with regex --with pytest pytest -q terminal/serve
