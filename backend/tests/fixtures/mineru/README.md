# MinerU v2 paired-output fixtures

These fixtures are entirely synthetic paired Markdown and
`content_list_v2.json` documents. They reproduce the structural shapes needed
by the MinerU 3.4.0 normalizer without containing OCR output or prose from any
external document.

- `hybrid_text*` preserves sparse outer pages, a legitimate empty paragraph,
  title/prose/equation blocks, a reference-list item, and table geometry.
- `scanned_ocr*` preserves OCR-flavored prose, intentionally malformed code, a
  chart/caption, an algorithm block, and an image/caption across sparse pages.
- `scanned_html_before_caption*` places two caption spans around an HTML table
  so only the HTML body retains canonical table geometry.
- `page_policy*` preserves discarded page-number, aside, and footnote blocks,
  plus a compound caption surrounding a retained table.
- `documented_hyperlink*` exercises the documented MinerU v2 `hyperlink` span.

All names, prose, mathematical expressions, citations, measurements, image
paths, and table values are invented for this test suite. The page positions,
source ordering, block labels, and geometry are deliberate compatibility cases.

Provider drift is checked separately by the opt-in live contract in
`test_mineru_executable_contract.py`. Set
`MATH_READER_LIVE_MINERU_EXECUTABLE=/absolute/path/to/mineru` and run that test
with network tests enabled to verify an installed MinerU version; ordinary test
runs remain network-free.
