"""Import the four checksum-pinned Springer workbooks. Run with the input directory."""

import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

OUTPUT = Path(__file__).resolve().parents[1] / "data/published_source_data"
NP = "10.1038/s41567-020-0836-6"
NC = "10.1038/s41467-022-30938-9"
BOOKS = [
    (
        "xue2020_np_fig2",
        NP,
        2,
        "cfe51a7b2942e9de986850fcf9461453001f99012b64cfff77a41be64a5c66e3",
    ),
    (
        "xue2020_np_fig3",
        NP,
        3,
        "449310b9eb59b0402189cd8417ec4d9d36c56cdee0da2550a2c6b1219d4a04b3",
    ),
    (
        "xue2020_np_fig4",
        NP,
        4,
        "46d2a8c57c3b730dc5527575306e86ab7ce8c57a6f761bd151acc62d14b97ff4",
    ),
    (
        "xue2022_nc_tai_source",
        NC,
        3,
        "e9dbb692f936526d88cef35c0394d0efdc9096d65dc0372a8e5f64d73e044b8a",
    ),
]
PAPERS = {
    NP: (
        "xue2020_np_nhse_fig3",
        "Non-Hermitian bulk–boundary correspondence in quantum dynamics",
        "Lei Xiao, Tianshu Deng, Kunkun Wang, Gaoyan Zhu, Zhong Wang, Wei Yi, Peng Xue",
        "Nature Physics 16, 761–766 (2020)",
        "41567_2020_836",
    ),
    NC: (
        "xue2022_nc_tai",
        "Observation of non-Hermitian topological Anderson insulator in quantum dynamics",
        "Quan Lin, Tianyu Li, Lei Xiao, Kunkun Wang, Wei Yi, Peng Xue",
        "Nature Communications 13, 3229 (2022)",
        "41467_2022_30938",
    ),
}


def parse_book(path):
    panels = {}
    with ZipFile(path) as z:
        sheet = (
            ET.fromstring(z.read("xl/workbook.xml")).find(".//{*}sheet").attrib["name"]
        )
        strings = [
            "".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iterfind(".//{*}row")
        for row in rows:
            cells = {}
            for cell in row.iterfind("{*}c"):
                value = cell.findtext("{*}v")
                if value is not None:
                    column = re.match(r"[A-Z]+", cell.attrib["r"])[0]
                    cells[column] = (
                        strings[int(value)].strip()
                        if cell.get("t") == "s"
                        else float(value)
                    )
            if not cells:
                continue
            idx = int(row.attrib["r"])
            if str(cells.get("A")).startswith("fig"):
                key = re.sub(r"(fig\d+)\s+([a-z])", r"\1\2", cells["A"])
                panel = {"label": cells["A"], "label_row": idx, "rows": []}
                panels[key] = panel
            elif "columns" not in panel:
                panel.update(header_row=idx, columns=cells)
            else:
                values = [cells.get(c) for c in panel["columns"]]
                panel["rows"].append(
                    [idx, *[None if v in ("", "/") else v for v in values]]
                )
    return sheet, panels


def main(directory):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for doi, (name, title, authors, journal, prefix) in PAPERS.items():
        data = dict(
            id=name,
            doi=doi,
            title=title,
            authors=authors.split(", "),
            journal=journal,
            row_schema="Excel row number followed by values in column order; blank or '/' = null",
            workbooks=[],
        )
        for stem, paper, number, checksum in BOOKS:
            if paper != doi:
                continue
            path = directory / (stem + ".xlsx")
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"Unexpected SHA-256 for {path}")
            sheet, panels = parse_book(path)
            url = (
                "https://static-content.springer.com/esm/art%3A"
                + doi.replace("/", "%2F")
                + f"/MediaObjects/{prefix}_MOESM{number}_ESM.xlsx"
            )
            data["workbooks"].append(
                dict(
                    filename=path.name,
                    url=url,
                    sha256=checksum,
                    sheet=sheet,
                    panels=panels,
                )
            )
        (OUTPUT / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
