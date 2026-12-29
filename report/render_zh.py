"""将中文审阅稿和本地插图渲染为离线 HTML，可选用 Chrome 输出 A4 PDF。"""
import argparse
import base64
import html
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
REPOSITORY = "https://github.com/LZK-OMA/EchoStrike/blob/feature/asr/"
SECTIONS = (
    "研究问题", "相关研究", "处理流程", "界面与示例", "数据与指标", "基线对照",
    "开发对照", "跨场抽查", "声学复核", "整段报点", "早期回查", "分项对照",
    "样本边界", "首轮留出", "领域适配", "三场回查", "队伍与长句", "05 验证与回查",
    "优点与局限", "复现与来源",
)


def embed(match):
    path = (HERE / match[1]).resolve()
    if path.parent != (HERE / "figures").resolve():
        raise ValueError("插图必须在 figures 下")
    mime = {".png": "image/png", ".svg": "image/svg+xml"}[path.suffix]
    return f'src="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"'


def link(match):
    uri = match[1]
    if uri.startswith("https://"):
        return match[0]
    path = (HERE / uri).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return 'href="' + REPOSITORY + quote(path.relative_to(HERE.parent).as_posix()) + '"'


def render():
    text = (HERE / "EchoStrike.zh-CN.md").read_text(encoding="utf-8")
    content = text.split("<!-- page -->")
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    pages = []
    for number, (section, source) in enumerate(zip(SECTIONS, content, strict=True), 1):
        body = parser.render(source.strip())
        body = re.sub(r'src="([^"]+)"', embed, body)
        body = re.sub(r'href="([^"]+)"', link, body)
        pages.append(f'''<section class="p{number}">
<header><div><i></i><b>EchoStrike</b>　/　中文审阅稿</div><strong>{html.escape(section)}</strong></header>
<article>{body}</article>
<footer><span>CS2　·　沙二中文战术报点识别与二维复盘</span>
<b>{number:02d}　/　{len(content):02d}</b></footer></section>''')
    style = (HERE / "report-zh.css").read_text(encoding="utf8")
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>EchoStrike · 沙二中文战术报点识别与二维复盘</title>'
            f'<style>{style}</style></head><body>{"".join(pages)}</body></html>')


PRINT = r"""
const {chromium} = require("playwright-core");
const {pathToFileURL} = require("node:url");
(async () => {
  const browser = await chromium.launch({channel: "chrome"});
  try {
    const page = await browser.newPage();
    await page.emulateMedia({media: "print"});
    await page.goto(pathToFileURL(process.argv[1]).href);
    const stats = await page.evaluate(async () => {
      await document.fonts.ready;
      await Promise.all(Array.from(document.images, img => img.decode()));
      return [...document.querySelectorAll("section")].map((s, i) => {
        const a = s.querySelector("article");
        const gap = s.querySelector("footer").getBoundingClientRect().top - a.getBoundingClientRect().bottom;
        return {page: i+1, gap: Math.floor(gap), overflow: a.scrollWidth - a.clientWidth};
      });
    });
    console.log(stats);
    if (stats.some(s => s.gap < 9 || s.overflow > 1)) throw Error("页面内容超出可打印区域");
    await page.pdf({path: process.argv[2], printBackground: true, preferCSSPageSize: true,
                    tagged: true, outline: true});
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e);process.exitCode=1});
"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE.parent / "outputs/output/pdf")
    cli.add_argument("--pdf", action="store_true", help="同时生成 PDF，需安装 Node、Chrome 与 playwright-core")
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    page = out / "EchoStrike.zh-CN.html"
    page.write_text(render(), encoding="utf8")
    print(page, flush=True)
    if args.pdf:
        pdf = page.with_suffix(".pdf")
        subprocess.run(["node", "-e", PRINT, str(page), str(pdf)], check=True)
        print(pdf)


if __name__ == "__main__":
    main()
