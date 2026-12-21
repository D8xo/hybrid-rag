"""Offline review forms. Only independent reviewer choices are exported."""

from html import escape
from pathlib import Path
from string import Template


def reference_passages(q, row, chunks):
    ids = row["evidence_ids"].split(",")
    evidence = [chunks.get(key) for key in ids]
    if len(ids) != len(set(ids)) or any(c is None or c.document.document_id != q.page for c in evidence):
        raise ValueError(f"Missing, duplicate or wrong-page evidence for {q.id}")
    if list(dict.fromkeys(c.link for c in evidence)) != row["source_urls"].split():
        raise ValueError(f"Source mismatch for {q.id}")
    return evidence


def passage(c, prefix=""):
    return (
        f'<h4><a href="{escape(c.link)}" target="_blank" rel="noreferrer">'
        f'{escape(prefix)}{escape(c.section)} · passage {c.position}</a></h4><pre>{escape(c.text)}</pre>'
    )


def write_review(output: Path, cards, *, split, name, corpus, title, heading, instructions):
    header = PAGE.substitute(
        title=escape(title), label=escape(title.upper()), heading=escape(heading),
        instructions=instructions, size=len(cards), split=split, corpus=corpus, name=name,
    )
    with output.open("x", encoding="utf-8") as file:
        file.write(header + "".join(cards) + "</main></body></html>")


PAGE = Template("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid RAG · $title</title>
<style>
body{margin:0;background:#eef4f4;color:#142d36;font:16px/1.55 system-ui}
main{max-width:850px;margin:auto;padding:18px} h1,h2{line-height:1.2}
article{padding:24px;background:white;margin:20px 0;border:1px solid #cededc;border-radius:14px;
scroll-margin-top:100px;overflow-wrap:anywhere}
small,summary,a{color:#09665d;font-weight:600} details{margin:16px 0}
button,summary{cursor:pointer} blockquote{margin:10px 0;padding:14px;background:#f0f5fa}
pre,blockquote{white-space:pre-wrap;overflow-wrap:anywhere} pre{font-size:14px}
nav{position:sticky;top:0;padding:12px 0;background:#eef4f4;border-bottom:1px solid #afc9c7}
input,select,button{padding:8px;font:inherit;max-width:90%;border:1px solid #90afad;border-radius:6px}
label{display:inline-block;margin:6px 10px 6px 0} button{background:#09665d;color:white}
</style>
<body><main><small>HYBRID RAG / $label</small><h1>$heading</h1>
<p>$instructions</p>
<p>Selections stay on this page. Save your review before closing or refreshing.
The export includes your decisions only. Pending rows stay pending.</p>
<nav><button type="button" onclick="saveReview()">Save review as JSON</button>
<span id="count">0 of $size graded</span></nav>
<script>
function decisions() {
  return Array.from(document.querySelectorAll('article'), a => ({
    id:a.id, grade:a.querySelector('select').value || null, note:a.querySelector('input').value
  }));
}
document.addEventListener('change', () => {
  const rows=decisions();
  document.getElementById('count').textContent=rows.filter(r=>r.grade).length+' of '+rows.length+' graded';
});
function saveReview() {
  const data=JSON.stringify({split:'$split',corpus:'$corpus',rows:decisions()},null,2);
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([data],{type:'application/json'}));
  a.download='$name-decisions.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
</script>""")
