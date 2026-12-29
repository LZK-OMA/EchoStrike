"""Build the self-contained English development report with Markdown-It and Chrome."""
import argparse
import base64
import html
import re
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
SECTIONS = [
    "Overview", "System design", "From audio to a claim", "Interface demonstration",
    "Experimental design", "Model comparison", "Error analysis", "Context and limits",
    "Reproduction", "Component sources",
]


def embed(match):
    rel = match["rel"]
    src = HERE / rel
    if src.resolve().parent != (HERE / "figures").resolve():
        raise ValueError("Unrecognized figure")
    mime = {".png": "image/png", ".svg": "image/svg+xml"}[src.suffix]
    return 'src="data:' + mime + ';base64,' + base64.b64encode(src.read_bytes()).decode() + '"'


def render():
    content = (HERE / "EchoStrike.md").read_text(encoding="utf8").split("<!-- page -->")
    appendix = (HERE / "component-sources.md").read_text(encoding="utf8")
    content.append(appendix.replace("# Appendix · ", "## ", 1))
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    pages = []
    for i, (section, body) in enumerate(zip(SECTIONS, content, strict=True), 1):
        # Retain external citations. Local source links are plain text in the standalone copy.
        body = re.sub(r"(?<!!)\[([^\]]+)\]\((?!https://)[^)]+\)", r"\1", body)
        article = re.sub(r'src="(?P<rel>figures/[^"]+)"', embed, md.render(body.strip()))
        pages.append(f"""<section class="p{i}">
<header><b>ECHO<span>STRIKE</span></b><strong>{html.escape(section)}</strong></header>
<article>{article}</article>
<footer><span>ASR-4 &nbsp; / &nbsp; DEVELOPMENT REPORT &nbsp; · &nbsp; DUST II</span>
<b>{i:02} &nbsp;/&nbsp; {len(content):02}</b></footer></section>""")
    style = (HERE / "report.css").read_text(encoding="utf8")
    return ('<!doctype html><html lang="en"><head><meta charset="UTF-8">'
            '<title>EchoStrike | Mandarin team callouts in CS2</title>'
            f'<style>{style}</style></head><body>{"".join(pages)}</body></html>')


PRINT = r"""
const { chromium } = require("playwright-core");
const { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({channel:"chrome"});
  try {
    const page = await browser.newPage();
    await page.emulateMedia({media:"print"});
    await page.goto(pathToFileURL(process.argv[1]).href);
    const layout = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all([...document.images].map(img=>img.decode()));
      return [...document.querySelectorAll("section")].map(s => {
        const a=s.querySelector("article"),f=s.querySelector("footer");
        return [s.className, Math.round(f.getBoundingClientRect().top - a.getBoundingClientRect().bottom),
          a.scrollWidth - a.clientWidth];
      });
    });
    console.log("Page, footer clearance and horizontal overflow (px)",layout);
    if (layout.some(([,gap,over])=>gap<6 || over>1)) throw new Error("Fix report overflow before export");
    await page.pdf({path:process.argv[2], preferCSSPageSize:true, printBackground:true, tagged:true});
  } finally { await browser.close(); }
})().catch(err => { console.error(err); process.exitCode=1; });
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE.parent / "outputs/ASR4-Dust2/report")
    cli.add_argument("--html-only", action="store_true")
    args = cli.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    page = folder / "EchoStrike.html"
    page.write_text(render(), encoding="utf8")
    if not args.html_only:
        subprocess.run(["node", "-e", PRINT, str(page), str(page.with_suffix(".pdf"))], check=True)
    print(folder)
