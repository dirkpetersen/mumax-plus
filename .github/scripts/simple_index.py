"""Write a PEP 503 simple index that links to the wheels of all GitHub releases.

Usage: python simple_index.py OWNER/REPO OUTPUT_DIR
Set GITHUB_TOKEN to avoid the API rate limit.
"""

import html
import json
import os
from pathlib import Path
import re
import sys
import urllib.request


def releases(repo):
    url = f"https://api.github.com/repos/{repo}/releases?per_page=100"
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
    while url:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
            yield from json.load(r)
            url = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link", ""))
            url = url and url.group(1)


def page(title, links):
    body = "\n".join(
        f'<a href="{html.escape(h)}">{html.escape(t)}</a><br>' for t, h in links
    )
    title = html.escape(title)
    head = f"<!DOCTYPE html>\n<html><head><title>{title}</title></head><body>\n"
    return head + body + "\n</body></html>\n"


def main(repo, out):
    wheels = {}  # normalized project name -> [(file name, url)]
    for release in releases(repo):
        if release["draft"]:
            continue
        for asset in release["assets"]:
            name = asset["name"]
            if not name.endswith(".whl"):
                continue
            url = asset["browser_download_url"]
            if (asset.get("digest") or "").startswith("sha256:"):
                url += "#sha256=" + asset["digest"][len("sha256:") :]
            project = re.sub(r"[-_.]+", "-", name.split("-")[0]).lower()  # PEP 503
            wheels.setdefault(project, []).append((name, url))

    root = Path(out)
    for project, links in wheels.items():
        (root / project).mkdir(parents=True, exist_ok=True)
        (root / project / "index.html").write_text(page(project, sorted(links)))
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.html").write_text(
        page("Simple index", [(p, p + "/") for p in sorted(wheels)])
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
