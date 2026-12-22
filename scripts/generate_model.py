"""Generate today's daily model with GitHub Models (stdlib only).

Picks a random topic from the "Pending ideas" in TOPICS.md (or asks the model for a new
one when the list is empty), generates the script and its documentation, validates that the
script runs, then updates TOPICS.md. Authenticates with the GITHUB_TOKEN of the workflow.

Run: GITHUB_TOKEN=... python3 scripts/generate_model.py
"""

import datetime
import json
import os
import random
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "TOPICS.md"
ENDPOINT = "https://models.github.ai/inference/chat/completions"
MODEL = os.environ.get("MODEL", "openai/gpt-4.1")
MAX_ATTEMPTS = 3

SYSTEM = (
    "You write small, self-contained Python 3 analysis models using ONLY the standard "
    "library. Everything (code, comments, docs) must be in English."
)


def chat(prompt):
    body = json.dumps(
        {"model": MODEL, "messages": [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": prompt}]}
    ).encode()
    request = urllib.request.Request(
        ENDPOINT,
        data=body,
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.load(response)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        sys.exit(f"GitHub Models error {error.code}: {error.read().decode()[:500]}")


def parse_topics():
    text = TOPICS.read_text()
    done = re.findall(r"^\| \d{4}-\d{2}-\d{2} \| ([\w-]+) ", text, re.M)
    pending_block = text.split("## Pending ideas", 1)[1]
    pending = re.findall(r"^- ([\w-]+)\s*$", pending_block, re.M)
    return text, done, pending


def extract(text, tag):
    match = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.S)
    if not match:
        raise ValueError(f"missing <{tag}> block")
    return match.group(1).strip()


def strip_fence(code):
    return re.sub(r"^```(?:python)?\n|\n```$", "", code.strip())


def pick_topic(done, pending):
    if pending:
        return random.choice(pending), False
    answer = chat(
        "Suggest ONE new classic data-analysis or statistics model topic as a lowercase "
        f"hyphenated slug. It must not be any of: {', '.join(done)}. Reply with the slug only."
    )
    return re.sub(r"[^a-z0-9-]", "", answer.strip().lower().replace(" ", "-")), True


def generate_script(topic, today, example, feedback=""):
    reply = chat(
        f"Write today's daily model: topic '{topic}', date {today}.\n"
        "Rules: one single file, standard library only, deterministic (random.seed), "
        "synthetic dataset, prints a short readable result in under 60 lines of output, "
        "runs in under 10 seconds. The module docstring must start with "
        f'"Daily model {today}: <Title> (pure Python, no dependencies)." and explain the idea, '
        f"the dataset and `Run: python3 models/{today}-{topic}.py`. Follow the style of this "
        f"example:\n\n{example}\n\n{feedback}\n"
        "Reply with exactly two blocks and nothing else:\n"
        "<summary>one line, max 52 characters, describing what the model does</summary>\n"
        "<script>the full python file</script>"
    )
    return extract(reply, "summary").splitlines()[0][:52], strip_fence(extract(reply, "script"))


def run_script(path):
    result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=60)
    return result.returncode, (result.stdout + result.stderr).strip()


def generate_doc(topic, today, code, output, example_doc):
    reply = chat(
        f"Write the documentation for this model ({topic}, {today}).\n\nScript:\n{code}\n\n"
        f"Real output of the script:\n{output}\n\n"
        "Use exactly this structure and style, in English, with the real output pasted in "
        "the Output section and takeaways that match that output (do not invent numbers):\n\n"
        f"{example_doc}\n\n"
        f"Reply with only the markdown document inside <doc></doc>. Link the script as "
        f"../models/{today}-{topic}.py."
    )
    return extract(reply, "doc") + "\n"


def update_topics(text, today, topic, summary, from_pending):
    row = (
        f"| {today} | {topic:<19} | {'`models/' + today + '-' + topic + '.py`':<42} | "
        f"{summary:<52} | [doc](docs/{today}-{topic}.md) |"
    )
    lines = text.split("\n")
    last_row = max(i for i, line in enumerate(lines) if re.match(r"^\| \d{4}-", line))
    lines.insert(last_row + 1, row)
    if from_pending:
        lines = [line for line in lines if line.strip() != f"- {topic}"]
    TOPICS.write_text("\n".join(lines))


def main():
    today = datetime.date.today().isoformat()
    text, done, pending = parse_topics()
    topic, from_pending = pick_topic(done, pending)
    if not topic or topic in done:
        sys.exit(f"Invalid or repeated topic: {topic!r}")
    print(f"Topic: {topic}")

    examples = sorted((ROOT / "models").glob("*.py"))
    docs = sorted((ROOT / "docs").glob("*.md"))
    example, example_doc = examples[0].read_text(), docs[0].read_text()

    script_path = ROOT / "models" / f"{today}-{topic}.py"
    feedback = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            summary, code = generate_script(topic, today, example, feedback)
            script_path.write_text(code + "\n")
            returncode, output = run_script(script_path)
        except (ValueError, subprocess.TimeoutExpired) as error:
            returncode, output, feedback = 1, "", f"The previous attempt failed: {error}"
        else:
            if returncode == 0 and output:
                break
            feedback = f"The previous attempt failed with exit code {returncode}:\n{output[-1500:]}"
        print(f"Attempt {attempt} failed")
    else:
        script_path.unlink(missing_ok=True)
        sys.exit("Could not generate a working script")

    doc = generate_doc(topic, today, code, output, example_doc)
    (ROOT / "docs" / f"{today}-{topic}.md").write_text(doc)
    update_topics(text, today, topic, summary, from_pending)
    print(f"Created {script_path.name} and docs/{today}-{topic}.md")


if __name__ == "__main__":
    main()
