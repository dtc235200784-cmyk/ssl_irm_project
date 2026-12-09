"""Sắp lại thứ tự phần tử con theo schema OOXML (ISO/IEC 29500) để Word mở file không báo lỗi.

pandoc và các khối OpenXml viết tay đôi khi đặt phần tử sai thứ tự (ví dụ <w:jc> sau <w:spacing>,
<w:pStyle> sau <w:numPr>). LibreOffice bỏ qua, nhưng Word có thể báo "unreadable content".
"""
import re

import lxml.etree as ET

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"

PPR_BASE = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr",
            "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
            "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd",
            "snapToGrid", "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc",
            "textDirection", "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle"]
RPR_BASE = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike", "outline",
            "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden", "color", "spacing",
            "w", "kern", "position", "sz", "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText",
            "vertAlign", "rtl", "cs", "em", "lang", "eastAsianLayout", "specVanish", "oMath"]
SETTINGS = ["writeProtection", "view", "zoom", "removePersonalInformation", "removeDateAndTime",
            "doNotDisplayPageBoundaries", "displayBackgroundShape", "printPostScriptOverText",
            "printFractionalCharacterWidth", "printFormsData", "embedTrueTypeFonts", "embedSystemFonts",
            "saveSubsetFonts", "saveFormsData", "mirrorMargins", "alignBordersAndEdges",
            "bordersDoNotSurroundHeader", "bordersDoNotSurroundFooter", "gutterAtTop", "hideSpellingErrors",
            "hideGrammaticalErrors", "activeWritingStyle", "proofState", "formsDesign", "attachedTemplate",
            "linkStyles", "stylePaneFormatFilter", "stylePaneSortMethod", "documentType", "mailMerge",
            "revisionView", "trackRevisions", "doNotTrackMoves", "doNotTrackFormatting", "documentProtection",
            "autoFormatOverride", "styleLockTheme", "styleLockQFSet", "defaultTabStop", "autoHyphenation",
            "consecutiveHyphenLimit", "hyphenationZone", "doNotHyphenateCaps", "showEnvelope", "summaryLength",
            "clickAndTypeStyle", "defaultTableStyle", "evenAndOddHeaders", "bookFoldRevPrinting",
            "bookFoldPrinting", "bookFoldPrintingSheets", "drawingGridHorizontalSpacing",
            "drawingGridVerticalSpacing", "displayHorizontalDrawingGridEvery",
            "displayVerticalDrawingGridEvery", "doNotUseMarginsForDrawingGridOrigin",
            "drawingGridHorizontalOrigin", "drawingGridVerticalOrigin", "doNotShadeFormData",
            "noPunctuationKerning", "characterSpacingControl", "printTwoOnOne", "strictFirstAndLastChars",
            "noLineBreaksAfter", "noLineBreaksBefore", "savePreviewPicture", "doNotValidateAgainstSchema",
            "saveInvalidXml", "ignoreMixedContent", "alwaysShowPlaceholderText", "doNotDemarcateInvalidXml",
            "saveXmlDataOnly", "useXSLTWhenSaving", "saveThroughXslt", "showXMLTags",
            "alwaysMergeEmptyNamespace", "updateFields", "hdrShapeDefaults", "footnotePr", "endnotePr",
            "compat", "docVars", "rsids", "mathPr", "attachedSchema", "themeFontLang", "clrSchemeMapping",
            "doNotIncludeSubdocsInStats", "doNotAutoCompressPictures", "forceUpgrade", "captions",
            "readModeInkLockDown", "smartTagType", "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags",
            "decimalSymbol", "listSeparator"]

ORDERS = {
    (W, "pPr"): PPR_BASE + ["rPr", "sectPr", "pPrChange"],
    (W, "rPr"): ["ins", "del", "moveFrom", "moveTo"] + RPR_BASE + ["rPrChange"],
    (W, "style"): ["name", "aliases", "basedOn", "next", "link", "autoRedefine", "hidden", "uiPriority",
                   "semiHidden", "unhideWhenUsed", "qFormat", "locked", "personal", "personalCompose",
                   "personalReply", "rsid", "pPr", "rPr", "tblPr", "trPr", "tcPr", "tblStylePr"],
    (W, "tblPr"): ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize",
                   "tblStyleColBandSize", "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd",
                   "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription", "tblPrChange"],
    (W, "settings"): SETTINGS,
    (M, "dPr"): ["begChr", "sepChr", "endChr", "grow", "shp", "ctrlPr"],
    (M, "rPr"): ["lit", "nor", "scr", "sty", "brk", "aln"],
}


def _reorder(el, order):
    rank = {n: i for i, n in enumerate(order)}
    kids = list(el)
    if not kids:
        return
    keyed = [(rank.get(ET.QName(k).localname, len(order)) if isinstance(k.tag, str) else len(order), i, k)
             for i, k in enumerate(kids)]
    new = [k for _, _, k in sorted(keyed, key=lambda t: (t[0], t[1]))]
    if new != kids:
        for k in kids:
            el.remove(k)
        el.extend(new)


def fix_xml(data: bytes) -> bytes:
    root = ET.fromstring(data)
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        q = ET.QName(el)
        key = (q.namespace, q.localname)
        if key == (M, "rPr") and el.find(f"{{{M}}}nor") is not None:
            # schema: (nor | (scr?, sty?)) — có nor thì bỏ scr/sty
            for tag in ("scr", "sty"):
                for x in el.findall(f"{{{M}}}{tag}"):
                    el.remove(x)
        order = ORDERS.get(key)
        if order:
            _reorder(el, order)
    return ET.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def fix_numbering(data: bytes) -> bytes:
    """w:nsid là số hex 8 chữ số (ST_LongHexNumber); pandoc ghi 'A990' — đệm thêm số 0."""
    s = data.decode("utf-8")
    s = re.sub(r'<w:nsid w:val="([0-9A-Fa-f]{1,7})"',
               lambda m: f'<w:nsid w:val="{m.group(1).upper().zfill(8)}"', s)
    return fix_xml(s.encode("utf-8"))


def fix_content_types(data: bytes) -> bytes:
    s = data.decode("utf-8")
    for ext, ct in (("png", "image/png"), ("jpeg", "image/jpeg"), ("jpg", "image/jpeg")):
        if f'Extension="{ext}"' not in s:
            s = s.replace('<Default Extension="xml"',
                          f'<Default Extension="{ext}" ContentType="{ct}" /><Default Extension="xml"', 1)
    return s.encode("utf-8")
