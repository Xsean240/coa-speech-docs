import os, re, pathlib, shutil, subprocess, sys

REPORT = pathlib.Path(__file__).resolve().parent.parent / 'report'
TMP = pathlib.Path(os.environ.get('REPORT_TMP') or (pathlib.Path(__file__).resolve().parent.parent / '.report-build'))
TMP.mkdir(parents=True, exist_ok=True)
PANDOC = os.environ.get('PANDOC') or shutil.which('pandoc') or 'pandoc'

def read(name):
    return (REPORT / name).read_text(encoding='utf-8').replace('\r\n', '\n')

def strip_h1(text):
    lines = text.split('\n')
    assert lines[0].startswith('# ')
    return '\n'.join(lines[1:]).lstrip('\n')

FRONT_MD = """# 《计算机组成与体系结构》课程项目报告

**题目名称**：语音小模型——SenseVoice-Small 跨平台推理加速与体系结构分析

**队员信息**（贡献份额无需填写，将由教师侧 AI 分析三仓库 commit / PR 历史核定）

| 角色 | 姓名 | 学号 |
| :--- | :--- | :--- |
| 组长（成员 A） | 王俊智 | 2024141530108 |
| 组员 1（成员 B） | 王吉宇 | 2024141530090 |

**仓库信息**（三仓库一律 public，评分结束后方可转私有）

| 项目 | 内容 |
| :--- | :--- |
| 上游原始仓库（fork 来源） | https://github.com/QwenAudio/SenseVoice |
| 核心仓库（代码 + commit 历史） | https://github.com/Xsean240/SenseVoice |
| 资料仓库（文档 / 资料 / 日志） | https://github.com/Xsean240/coa-speech-docs |
| 向上游 PR | 无 |
"""

sec1 = read('sec1_background.md').rstrip()
sec2 = read('sec2_method.md').rstrip()
sec3 = read('sec3_setup.md').rstrip()
sec4a = read('sec4a_cpu_roofline.md').rstrip()
sec4b = read('sec4b_gpu_batch_stream.md').rstrip()
sec5 = read('sec5_conclusion.md').rstrip()
sec6 = read('sec6_ai.md').rstrip()

# ---- section 4 merge: keep sec4a intro under a unified H1, move sec4b intro before 4.4 ----
a_lines = sec4a.split('\n')
assert a_lines[0].startswith('# 4.')
a_intro, a_rest = a_lines[2], '\n'.join(a_lines[3:])
b_lines = sec4b.split('\n')
assert b_lines[0].startswith('# 4.')
b_intro, b_rest = '\n'.join(b_lines[2:4]).strip(), '\n'.join(b_lines[4:])

sec4 = "# 4. 结果与分析\n\n" + a_intro.strip() + "\n\n" + a_rest.strip() + "\n\n" + b_intro.strip() + "\n\n" + b_rest.strip()

# ---- section 6: unified heading ----
s6_lines = sec6.split('\n')
sec6_new = "# 6. AI 使用说明\n\n" + '\n'.join(s6_lines[2:]).strip()

md = '\n\n'.join([FRONT_MD.strip(), sec1, sec2, sec3, sec4, sec5, sec6_new]) + '\n'
(REPORT / 'project-report.md').write_text(md, encoding='utf-8')
print('project-report.md written, chars =', len(md))

# ---------------- LaTeX body for pandoc ----------------
body = md
# strip front matter (rendered separately in the LaTeX template)
fm_end = body.index('# 1. 背景与选题')
body = body[fm_end:]
# strip leading numeric prefixes from headings (LaTeX auto-numbers)
def strip_heading_nums(m):
    hashes, title = m.group(1), m.group(2)
    title = re.sub(r'^\d+(?:\.\d+)*\.?\s+', '', title)
    return f'{hashes} {title}'
body = re.sub(r'^(#{1,3})\s+(.+)$', strip_heading_nums, body, flags=re.M)
# ensure a blank line between a paragraph and a following list (pandoc lazy continuation)
_NL = chr(10)
_lines = body.split(_NL); _out = []
_list_re = re.compile(r'^\s*([-*+]|\d+\.)\s+')
for _l in _lines:
    _prev = _out[-1] if _out else ''
    if _list_re.match(_l) and _prev.strip() and not _list_re.match(_prev) \
       and not _prev.startswith(('|', '>', '```', '#', '    ')):
        _out.append('')
    _out.append(_l)
body = _NL.join(_out)
# figure captions: drop manual "图 4.x " prefix (LaTeX numbers figures per section)
body = re.sub(r'!\[图 \d+\.\d+\s+([^\]]*)\]\(([^)]+)\)', r'![\1](\2)', body)
# unicode superscripts -> math
sup_map = {'⁰':'0','¹':'1','²':'2','³':'3','⁴':'4','⁵':'5','⁶':'6','⁷':'7','⁸':'8','⁹':'9'}
def sup_repl(m):
    return '$^{' + ''.join(sup_map[c] for c in m.group(0)) + '}$'
body = re.sub(r'[⁰¹²³⁴⁵⁶⁷⁸⁹]+', sup_repl, body)
# mermaid -> TikZ (raw latex block)
mermaid_pat = re.compile(r'```mermaid\n.*?\n```', re.S)
tikz = r'''```{=latex}
\begin{figure}[htbp]
\centering
\begin{tikzpicture}[>=stealth,
  box/.style={draw, rounded corners=2pt, align=center, font=\small, inner sep=4pt, minimum height=9mm},
  node distance=7mm and 7mm]
\node[box] (wav) {16 kHz WAV 音频};
\node[box, right=of wav] (fe) {前端特征提取\\Fbank + LFR-CMVN};
\node[box, right=of fe] (be) {运行后端选择};
\node[box, below=10mm of be, xshift=-43mm, minimum width=42mm] (pt) {基线：PyTorch FP32\\（CPU 动态图前向）};
\node[box, below=10mm of be, minimum width=42mm] (cpu) {成员 A：CPU 优化链路\\ORT（图优化 + Arena\\+ 绑核 + INT8）};
\node[box, below=10mm of be, xshift=43mm, minimum width=42mm] (gpu) {成员 B：GPU 链路\\FP16 / ORT-CUDA /\\长度分桶 / 流式流水线};
\node[box, below=12mm of cpu] (dec) {CTC 贪心解码与 BPE 文本还原};
\node[box, below=of dec] (log) {统一 JSON 日志与微平均 CER 核算};
\draw[->] (wav) -- (fe);
\draw[->] (fe) -- (be);
\draw[->] (be.south) -- ++(0,-3mm) -| (pt.north);
\draw[->] (be.south) -- ++(0,-3mm) -| (cpu.north);
\draw[->] (be.south) -- ++(0,-3mm) -| (gpu.north);
\draw[->] (pt.south) -- (dec.west);
\draw[->] (cpu.south) -- (dec.north);
\draw[->] (gpu.south) -- (dec.east);
\draw[->] (dec) -- (log);
\end{tikzpicture}
\caption{推理管线与系统数据流}
\end{figure}
```'''
assert mermaid_pat.search(body)
body = mermaid_pat.sub(lambda m: tikz, body, count=1)

# ---- tune pipe-table column widths from content lengths ----
def _disp_w(s):
    s = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', s)
    s = s.replace('`', '').replace('**', '').replace('\\_', '_')
    w = 0
    for ch in s:
        w += 2 if ord(ch) > 0x2E80 else 1
    return w
_mlines = body.split('\n'); _i = 0
_sep_re = re.compile(r'^\|(\s*:?-+:?\s*\|)+\s*$')
while _i < len(_mlines):
    if _mlines[_i].startswith('|') and _i + 1 < len(_mlines) and _sep_re.match(_mlines[_i + 1]):
        _j = _i + 2
        while _j < len(_mlines) and _mlines[_j].startswith('|'):
            _j += 1
        _rows = [_mlines[k] for k in range(_i, _j)]
        _sep_cells = [c.strip() for c in _mlines[_i + 1].strip().strip('|').split('|')]
        _nc = len(_sep_cells)
        _w = [0] * _nc
        for _r in _rows:
            if _sep_re.match(_r):
                continue
            _cells = [c.strip() for c in _r.strip().strip('|').split('|')]
            for _ci in range(min(_nc, len(_cells))):
                _w[_ci] = max(_w[_ci], _disp_w(_cells[_ci]))
        _des = [max(3, _wi) for _wi in _w]
        _mins = []
        for _ci in range(_nc):
            _m = 3
            for _r in _rows:
                if _sep_re.match(_r):
                    continue
                _cells = [c.strip() for c in _r.strip().strip('|').split('|')]
                if _ci < len(_cells):
                    _cell = _cells[_ci].replace('`', '').replace('**', '').replace('\_', '_')
                    _cell = ''.join(' ' if ord(ch) > 0x2E80 else ch for ch in _cell)
                    for _tok in re.split(r'[\s/,()（）\[\]{};:]+|-', _cell):
                        _m = max(_m, len(_tok))
            _mins.append(_m)
        _A = 88 if _nc >= 9 else 80
        _wcur = list(_des)
        if sum(_wcur) > _A:
            _lo = list(_mins)
            if sum(_lo) >= _A:
                _wcur = list(_lo)
            else:
                _excess = sum(_wcur) - _A
                _slack = [a - b for a, b in zip(_wcur, _lo)]
                _tot = sum(_slack) or 1
                _wcur = [a - _excess * (a - b) / _tot for a, b in zip(_wcur, _lo)]
        _tot_w = sum(_wcur) or 1
        _dash = [max(2, int(round(_r * 80 / _tot_w))) for _r in _wcur]
        _new = []
        for _c, _n in zip(_sep_cells, _dash):
            if _c.startswith(':') and _c.endswith(':'):
                _new.append(':' + '-' * _n + ':')
            elif _c.endswith(':'):
                _new.append('-' * _n + ':')
            else:
                _new.append(':' + '-' * _n)
        _mlines[_i + 1] = '| ' + ' | '.join(_new) + ' |'
        _i = _j
    else:
        _i += 1
body = '\n'.join(_mlines)

(TMP / 'report_body.md').write_text(body, encoding='utf-8')
r = subprocess.run([PANDOC, str(TMP/'report_body.md'), '-f', 'markdown', '-t', 'latex', '--wrap=none', '-o', str(TMP/'report_body.tex')], capture_output=True, text=True, encoding='utf-8')
print('pandoc rc', r.returncode, r.stderr[:500])
tex_body = (TMP / 'report_body.tex').read_text(encoding='utf-8')
# allow line breaks inside long \texttt code spans and replace unsupported glyphs
def _tt_transform(s):
    s = s.replace('\\_', '\\_\\allowbreak{}').replace('/', '/\\allowbreak{}')
    s = s.replace('\\{', '\\{\\allowbreak{}').replace(',', ',\\allowbreak{}')
    s = s.replace('-', '-\\allowbreak{}')
    s = s.replace(':', ':\\allowbreak{}')
    return s
_out = []
_i = 0
_TT = '\\texttt{'
while True:
    _j = tex_body.find(_TT, _i)
    if _j < 0:
        _out.append(tex_body[_i:]); break
    _out.append(tex_body[_i:_j + len(_TT)])
    _k = _j + len(_TT); _depth = 1; _start = _k
    while _k < len(tex_body) and _depth > 0:
        _c = tex_body[_k]
        if _c == '\\' and _k + 1 < len(tex_body) and tex_body[_k + 1] in '{}':
            _k += 2; continue
        if _c == '{': _depth += 1
        elif _c == '}': _depth -= 1
        _k += 1
    _out.append(_tt_transform(tex_body[_start:_k - 1]) + '}')
    _i = _k
tex_body = ''.join(_out)
tex_body = tex_body.replace('≥', '$\\geq$').replace('≤', '$\\leq$').replace('∈', '$\\in$')
def _shrink_longtable(m):
    blk = m.group(0)
    if blk.count('p{(\\linewidth') >= 9:
        blk = blk.replace('\\toprule\\noalign{}\n', '\\toprule\\noalign{}\n\\scriptsize\n', 1)
    return blk
tex_body = re.sub(r'\\begin\{longtable\}.*?\\end\{longtable\}', _shrink_longtable, tex_body, flags=re.S)
print('body tex chars', len(tex_body))

PREAMBLE = r'''% 《计算机组成与体系结构》课程项目报告（完整合稿，由 report/sec*.md 与 figures/ 生成）
% 编译：xelatex project-report.tex（运行两次以稳定 longtable 与章节引用）
\documentclass[12pt,a4paper]{ctexart}
\usepackage[margin=2.5cm]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{graphicx}
\usepackage{array}
\usepackage{xcolor}
\usepackage{calc}
\usepackage{amsmath}
\usepackage{etoolbox}
\usepackage{tikz}
\usetikzlibrary{positioning,shapes.geometric}

\ctexset{
  section = {
    format = {\heiti\bfseries\zihao{3}},
    name = {,、},
    number = \chinese{section},
    aftername = {},
    beforeskip = 18pt plus 4pt,
    afterskip = 10pt plus 2pt,
  }
}

\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\newcounter{none}
\providecommand{\pandocbounded}[1]{#1}
\numberwithin{figure}{section}
\setkeys{Gin}{width=\linewidth,height=0.48\textheight,keepaspectratio}
\AtBeginEnvironment{longtable}{\footnotesize\setlength{\tabcolsep}{3pt}}
\sloppy
\usepackage[hidelinks]{hyperref}

\begin{document}

\begin{center}
  {\heiti\bfseries\fontsize{20pt}{30pt}\selectfont 《计算机组成与体系结构》课程项目报告}\\[10pt]
  {\zihao{4} 题目名称：语音小模型——SenseVoice-Small 跨平台推理加速与体系结构分析}
\end{center}
\vspace{6pt}

\noindent{\heiti\bfseries 队员信息（贡献份额无需填写，将由教师侧 AI 分析三仓库 commit / PR 历史核定）}
\begin{center}
\begin{tabular}{|l|l|l|}
\hline
\textbf{角色} & \textbf{姓名} & \textbf{学号} \\ \hline
组长（成员 A） & 王俊智 & 2024141530108 \\ \hline
组员 1（成员 B） & 王吉宇 & 2024141530090 \\ \hline
\end{tabular}
\end{center}
\vspace{6pt}

\noindent{\heiti\bfseries 仓库信息（三仓库一律 public，评分结束后方可转私有）}
\begin{center}
\begin{tabular}{|>{\raggedright\arraybackslash}p{4.8cm}|p{10.2cm}|}
\hline
\textbf{上游原始仓库（fork 来源）} & {\small\texttt{https://github.com/QwenAudio/SenseVoice}} \\ \hline
\textbf{核心仓库（代码 + commit 历史）} & {\small\texttt{https://github.com/Xsean240/SenseVoice}} \\ \hline
\textbf{资料仓库（文档 / 资料 / 日志）} & {\small\texttt{https://github.com/Xsean240/coa-speech-docs}} \\ \hline
\textbf{向上游 PR} & 无 \\ \hline
\end{tabular}
\end{center}
\vspace{6pt}

'''

EPILOGUE = "\n\end{document}\n"

full = PREAMBLE.replace(r'\url{', r'\texttt{') + tex_body + EPILOGUE
(REPORT / 'project-report.tex').write_text(full, encoding='utf-8')
print('project-report.tex written, chars =', len(full))
