#!/usr/bin/env python3
"""Typeset a review response written in Markdown (headings, paragraphs, **bold**, nested '-' lists, one-level '|' tables)
as a PDF with pdflatex. The Markdown file stays the source; the PDF is regenerated from it.

    python3 reviews/make_response_pdf.py reviews/paper2_v1.1_response_to_v1.0_review.md
"""
import os, re, subprocess, sys

ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


UNI = {"F\u03020": r"$\hat F_0$", "F\u0302": r"$\hat F$", "\u03c3": r"$\sigma$", "\u03bb": r"$\lambda$",
       "\u03bc": r"$\mu$", "\u2212": r"$-$", "\u2264": r"$\le$", "\u2265": r"$\ge$", "\u00d7": r"$\times$", "\u2192": r"$\to$"}


def inline(t):
    t = "".join(ESC.get(c, c) for c in t)
    for a, b in UNI.items():
        t = t.replace(a, b)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"`(.+?)`", r"\\texttt{\1}", t)
    t = re.sub(r"(?<![*\\w])\*([^*]+?)\*(?![*\\w])", r"\\emph{\1}", t)
    return t


def convert(md):
    out, depth, table = [], 0, []
    def close_lists(to=0):
        nonlocal depth
        while depth > to:
            out.append(r"\end{itemize}"); depth -= 1
    def flush_table():
        if not table:
            return
        rows = [[inline(c.strip()) for c in r.strip().strip("|").split("|")] for r in table if not re.match(r"^\|[-| :]+\|$", r.strip())]
        n = len(rows[0])
        out.append(r"\begin{tabularx}{\linewidth}{@{}" + "l" + "X" * (n - 1) + "@{}}\\toprule")
        out.append(" & ".join(rows[0]) + r" \\\midrule")
        out.extend(" & ".join(r) + r" \\" for r in rows[1:])
        out.append(r"\bottomrule\end{tabularx}"); table.clear()
    for line in md.splitlines():
        if line.strip().startswith("|"):
            close_lists(); table.append(line); continue
        flush_table()
        m = re.match(r"^( *)- (.*)$", line)
        if m:
            lvl = len(m.group(1)) // 2 + 1
            while depth < lvl:
                out.append(r"\begin{itemize}"); depth += 1
            close_lists(lvl); out.append(r"\item " + inline(m.group(2))); continue
        if depth and line.startswith("  ") and line.strip():
            out.append(inline(line.strip())); continue
        close_lists()
        if line.startswith("# "):
            out.append(r"\begin{center}{\Large\bfseries " + inline(line[2:]) + r"}\end{center}")
        elif line.startswith("## "):
            out.append(r"\section*{" + inline(line[3:]) + "}")
        elif not line.strip():
            out.append("")
        else:
            out.append(inline(line))
    close_lists(); flush_table()
    return "\n".join(out)


def main(md_path):
    body = convert(open(md_path, encoding="utf-8").read())
    tex = (r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\usepackage[margin=2.3cm]{geometry}\usepackage{booktabs,tabularx,enumitem}
\setlist{itemsep=2pt,topsep=3pt}\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\begin{document}
""" + body + "\n\\end{document}\n")
    base = os.path.splitext(md_path)[0]
    open(base + ".tex", "w", encoding="utf-8").write(tex)
    d, f = os.path.split(base + ".tex")
    for _ in range(2):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", f], cwd=d or ".", capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-2000:])
    for ext in (".aux", ".log"):
        if os.path.exists(base + ext):
            os.remove(base + ext)
    print("wrote", base + ".pdf")


if __name__ == "__main__":
    main(sys.argv[1])
