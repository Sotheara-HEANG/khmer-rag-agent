"""Optional offline HTML output for terminals that separate Khmer glyphs."""

from contextlib import contextmanager, redirect_stdout
from html import escape
from io import StringIO

from . import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "reports"


def add_html_option(parser):
    parser.add_argument("--html", action="store_true", help="save results as a local HTML page")


@contextmanager
def results(enabled: bool, name: str, title: str):
    if not enabled:
        yield
        return
    with redirect_stdout(StringIO()) as output:
        yield
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"{name}.html"
    heading = escape(title)
    lines = []
    for line in output.getvalue().splitlines():
        text = escape(line.strip())
        if text.startswith("==="):
            lines.append(f"<h2>{text.strip('= ')}</h2>")
        elif text.startswith("Q: "):
            lines.append(f"<h3>{text[3:]}</h3>")
        elif text.startswith(("[", "hit@", "MRR")):
            lines.append(f"<strong>{text}</strong>")
        elif text:
            lines.append(f"<p>{text}</p>")
    path.write_text(f"""<!doctype html>
<html lang="km"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{heading}</title>
<style>
body {{ margin: 3rem auto; max-width: 48rem; padding: 0 1.25rem; color: #1e293b;
  font: 18px/2 'Segoe UI', 'Khmer OS Siemreap', 'Khmer UI', sans-serif; overflow-wrap: anywhere }}
h1,h2 {{ line-height:1.4; margin:1.5em 0 .75em }}
h2 {{ color:#11675e; border-bottom:2px solid #cee6df; padding-bottom:.4em }}
h3 {{ margin:1.5em 0 .35em; font-size:1.2em }}
p {{ margin:0 0 .8em; white-space:pre-wrap }}
strong {{ display:block; color:#11675e; font-size:.95em }}
</style>
<h1 lang="en">{heading}</h1>
{chr(10).join(lines)}
</html>
""", encoding="utf-8")
    print(f"Open in a browser: {path.as_uri()}")
