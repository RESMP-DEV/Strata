default:
    @python3 scripts/strata.py

# Host-safe repository structure, selected setup regressions, plugin and
# DeepSeek host contracts, script tests, lint/format, and whitespace.
quality:
    python3 scripts/strata.py quality

# The serve suite: 848 tests over the OpenAI/Anthropic-compatible server, the tool-call
# parser, prompt encoding and the frontend. Needs the repo's .venv (jinja2 and regex are
# in requirements.txt); `just quality` runs it too and fails if the venv is missing.
serve-tests:
    .venv/bin/python -m unittest discover -s serve -p 'test_*.py' -t .
