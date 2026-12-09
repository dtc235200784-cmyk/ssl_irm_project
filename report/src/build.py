"""Dựng báo cáo Word từ các chương Markdown.

  python build.py            # -> ../Nhom_05_Bao_cao.docx (+ build/report.pdf để kiểm tra)

Các bước:
 1. Ghép chapters/*.md; thu thập tiêu đề (H1-H3), chú thích bảng và hình theo thứ tự xuất hiện.
 2. Sinh MỤC LỤC (trường TOC của Word), DANH MỤC BẢNG, DANH MỤC HÌNH bằng raw OpenXML.
 3. Ngắt section: bìa (không số trang, có khung viền) | phần đầu (số La Mã) | nội dung (số 1, 2, ...).
 4. pandoc -> docx với reference.docx; xuất PDF bằng LibreOffice; dò số trang của từng mục;
    dựng lại lần hai với số trang thật.
"""
import glob
import html
import os
import re
import shutil
import subprocess
import sys
import unicodedata
import zipfile

import schema_fix

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
OUT_DOCX = os.path.abspath(os.path.join(HERE, "..", "Nhom_05_Bao_cao.docx"))
# Mặc định gọi lệnh `soffice`; có thể chỉ định trình bao khác qua biến môi trường SOFFICE_PY.
SOFFICE_PY = [os.environ["SOFFICE_PY"]] if os.environ.get("SOFFICE_PY") else []
TAB_POS = 9061
TOC_LEVELS = 2
HEADER_TEXT = "Học tương phản tự giám sát với lựa chọn mẫu âm thích nghi cho dữ liệu mất cân bằng"

COVER_SECT = ('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/><w:sectPr>'
              '<w:pgSz w:w="11906" w:h="16838"/>'
              '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1701" w:header="567" w:footer="567" w:gutter="0"/>'
              '<w:pgBorders w:offsetFrom="page">'
              '<w:top w:val="thinThickSmallGap" w:sz="24" w:space="24" w:color="1F3864"/>'
              '<w:left w:val="thinThickSmallGap" w:sz="24" w:space="24" w:color="1F3864"/>'
              '<w:bottom w:val="thickThinSmallGap" w:sz="24" w:space="24" w:color="1F3864"/>'
              '<w:right w:val="thickThinSmallGap" w:sz="24" w:space="24" w:color="1F3864"/></w:pgBorders>'
              '<w:cols w:space="720"/></w:sectPr></w:pPr></w:p>')
FRONT_SECT = ('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/><w:sectPr>'
              '<w:footerReference w:type="default" r:id="rIdFtr1"/>'
              '<w:pgSz w:w="11906" w:h="16838"/>'
              '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1701" w:header="567" w:footer="567" w:gutter="0"/>'
              '<w:pgNumType w:fmt="lowerRoman" w:start="1"/><w:cols w:space="720"/></w:sectPr></w:pPr></w:p>')


def esc(s):
    return html.escape(s, quote=False)


def plain(md):
    """Bỏ định dạng Markdown đơn giản trong tiêu đề/chú thích."""
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", md)
    s = re.sub(r"\*(.+?)\*", r"\1", s)
    s = re.sub(r"`(.+?)`", r"\1", s)
    return s.strip()


def collect(text):
    """Danh sách mục theo thứ tự: (loại, cấp, văn bản)."""
    items, in_code = [], False
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{1,3}) (.+)$", line)
        if m:
            items.append(("head", len(m.group(1)), plain(m.group(2))))
            continue
        m = re.match(r"^Table: (Bảng .+)$", line)
        if m:
            items.append(("table", 0, plain(m.group(1))))
            continue
        m = re.match(r"^!\[(Hình [^\]]+)\]\(", line)
        if m:
            items.append(("figure", 0, plain(m.group(1))))
            continue
        if line.strip() == '::: {custom-style="ImageCaption"}':
            items.append(("figure", 0, plain(lines[i + 1])))
    return items


def roman(n):
    vals = [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
            (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, r in vals:
        while n >= v:
            out += r
            n -= v
    return out


def smart_quotes(s):
    return re.sub(r'"([^"]*)"', "\u201c\\1\u201d", s)


def entry_para(style, text, page, extra_ppr=""):
    text = smart_quotes(text)
    return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{extra_ppr}</w:pPr>'
            f'<w:r><w:t xml:space="preserve">{esc(text)}</w:t></w:r><w:r><w:tab/></w:r>'
            f'<w:r><w:t>{page}</w:t></w:r></w:p>')


def toc_block(items, pages):
    heads = [(lvl, t, pages.get(("head", t), "0")) for (k, lvl, t) in items if k == "head" and lvl <= TOC_LEVELS]
    paras = []
    for j, (lvl, t, pg) in enumerate(heads):
        p = entry_para(f"TOC{lvl}", t, pg)
        if j == 0:   # mở trường TOC để Word cập nhật được (chuột phải -> Update Field)
            p = p.replace("</w:pPr>", '</w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r>'
                          f'<w:r><w:instrText xml:space="preserve"> TOC \\o "1-{TOC_LEVELS}" \\h \\z \\u </w:instrText></w:r>'
                          '<w:r><w:fldChar w:fldCharType="separate"/></w:r>', 1)
        if j == len(heads) - 1:
            p = p.replace("</w:p>", '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
        paras.append(p)
    return "```{=openxml}\n" + "".join(paras) + "\n```"


def list_block(items, kind, pages):
    paras = [entry_para("ListLine", t, pages.get((kind, t), "0")) for (k, _, t) in items if k == kind]
    return "```{=openxml}\n" + "".join(paras) + "\n```"


def assemble(pages):
    parts = [open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(HERE, "chapters", "0*.md")))]
    text = "\n\n".join(parts)
    items = collect(text)
    text = text.replace("<!--COVER_BREAK-->", "```{=openxml}\n" + COVER_SECT + "\n```")
    text = text.replace("<!--TOC-->", toc_block(items, pages))
    text = text.replace("<!--LOT-->", list_block(items, "table", pages))
    text = text.replace("<!--LOF-->", list_block(items, "figure", pages))
    text = text.replace("\n# LỜI MỞ ĐẦU", "\n```{=openxml}\n" + FRONT_SECT + "\n```\n\n# LỜI MỞ ĐẦU", 1)
    return text, items


def run_pandoc(md_text, out_docx):
    md_path = os.path.join(BUILD, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    subprocess.run(["pandoc", md_path, "-f", "markdown", "-t", "docx", "--reference-doc",
                    os.path.join(BUILD, "reference.docx"), "--resource-path", HERE, "-o", out_docx], check=True)
    postprocess(out_docx)


def code_runs(m):
    """Khối mã: chữ 8,5 pt; chữ thường màu xám đậm (giữ màu tô sáng cú pháp của từ khoá)."""
    p = m.group(0)
    p = re.sub(r'<w:rStyle w:val="(VerbatimChar|NormalTok)" ?/>',
               r'<w:rStyle w:val="\1"/><w:color w:val="1F1F1F"/><w:sz w:val="17"/><w:szCs w:val="17"/>', p)
    p = re.sub(r'<w:rStyle w:val="(\w+Tok)" ?/>(?!<w:color)',
               r'<w:rStyle w:val="\1"/><w:sz w:val="17"/><w:szCs w:val="17"/>', p)
    return p


def postprocess(path):
    """Sửa nhỏ trong document.xml: ảnh căn giữa; bỏ mục thư mục rỗng trong zip."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        rels = zin.read("word/_rels/document.xml.rels").decode("utf-8")
        ftr_id = re.search(r'Id="(\w+)"[^>]*Target="footer1.xml"|Target="footer1.xml"[^>]*Id="(\w+)"', rels)
        ftr_id = ftr_id.group(1) or ftr_id.group(2)
        for item in zin.infolist():
            if item.filename.endswith("/"):
                continue
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                s = data.decode("utf-8").replace('r:id="rIdFtr1"', f'r:id="{ftr_id}"')
                # Bảng: chiều rộng 100% vùng chữ
                s = re.sub(r'<w:tblW w:type="pct" w:w="\d+" ?/>', '<w:tblW w:type="pct" w:w="5000"/>', s)
                # Chỉ số trên chỉ gồm dấu "+"/"−" (x^+, tau^+): đánh dấu là văn bản thường để
                # LibreOffice/WPS hiển thị đúng (Word hiển thị đúng cả hai cách).
                s = re.sub(r'<m:sup><m:r><m:rPr><m:sty m:val="p" ?/></m:rPr><m:t>([+\-−])</m:t></m:r></m:sup>',
                           r'<m:sup><m:r><m:rPr><m:nor/></m:rPr><m:t>\1</m:t></m:r></m:sup>', s)
                s = re.sub(r'<w:p><w:pPr><w:pStyle w:val="SourceCode" ?/>.*?</w:p>', code_runs, s, flags=re.S)
                data = s.encode("utf-8")
            if item.filename == "[Content_Types].xml":
                data = schema_fix.fix_content_types(data)
            elif item.filename == "word/numbering.xml":
                data = schema_fix.fix_numbering(data)
            elif re.fullmatch(r"word/(document|styles|settings|header\d*|footer\d*)\.xml", item.filename):
                data = schema_fix.fix_xml(data)
            zout.writestr(item, data)
    os.replace(tmp, path)


def to_pdf(docx):
    cmd = [sys.executable, SOFFICE_PY[0]] if SOFFICE_PY else ["soffice"]
    subprocess.run(cmd + ["--headless", "--convert-to", "pdf", "--outdir", BUILD, docx], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return os.path.join(BUILD, os.path.splitext(os.path.basename(docx))[0] + ".pdf")


def norm(s):
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[\"“”'‘’]", "", s)
    return re.sub(r"\s+", "", s)


def find_pages(pdf, items):
    out = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, check=True).stdout
    header = norm(HEADER_TEXT)
    parts = out.split("\f")
    if parts and not parts[-1].strip():   # pdftotext kết thúc bằng \f -> bỏ phần rỗng cuối
        parts.pop()
    pages = [norm(p) for p in parts]
    pages = [p[len(header):] if p.startswith(header) else p for p in pages]   # bỏ dòng tiêu đề trang
    # trang bắt đầu phần nội dung = trang mở đầu bằng tiêu đề LỜI MỞ ĐẦU (không phải dòng trong mục lục)
    start = next(i for i, p in enumerate(pages) if p.startswith("LỜIMỞĐẦU"))
    result, cursor, missing = {}, start, []
    for kind, lvl, t in items:
        key = norm(t)[:45]
        for j in range(cursor, len(pages)):
            if key in pages[j]:
                result[(kind, t)] = str(j - start + 1)
                cursor = j
                break
        else:
            missing.append(t)
    return result, len(pages), start, missing


def main():
    os.makedirs(BUILD, exist_ok=True)
    default_ref = os.path.join(BUILD, "default_ref.docx")
    if not os.path.exists(default_ref):   # reference.docx mặc định của pandoc, làm gốc cho make_reference.py
        with open(default_ref, "wb") as f:
            subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"], stdout=f, check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "make_reference.py"),
                    os.path.join(BUILD, "default_ref.docx"), os.path.join(BUILD, "reference.docx")], check=True)
    draft = os.path.join(BUILD, "report.docx")
    pages = {}
    for it in range(3):  # lặp tới khi số trang ổn định
        md, items = assemble(pages)
        run_pandoc(md, draft)
        pdf = to_pdf(draft)
        new_pages, n_pages, start, missing = find_pages(pdf, items)
        print(f"Lượt {it + 1}: {n_pages} trang PDF, nội dung bắt đầu ở trang vật lý {start + 1}, "
              f"{len(new_pages)}/{len(items)} mục có số trang, thiếu: {missing[:5]}")
        if new_pages == pages:
            break
        pages = new_pages
    shutil.copy(draft, OUT_DOCX)
    print("Đã tạo", OUT_DOCX)


if __name__ == "__main__":
    main()
