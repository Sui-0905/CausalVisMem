"""Build a self-contained, 1-click Overleaf LaTeX ZIP for SIGIR 2027 Resources Track (`dist/causalvismem_sigir2027_overleaf.zip`).

Rewrites relative `../results/paper_assets_v21/` paths in the zipped copy of `main.tex` to `paper_assets_v21/`
so Overleaf compiles cleanly from the archive root without parent-directory traversal (`../`), verifies that
every `\\input{...}`, `\\includegraphics{...}`, and `\\cite{...}` reference resolves cleanly (fail-closed),
and records SHA-256 hashes in `OVERLEAF_MANIFEST.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compile_and_verify_receipt(members: dict[str, bytes], tex_raw_sha: str, bib_sha: str) -> dict:
    """Compile the self-contained Overleaf bundle in a temp directory to verify <=6 body pages and 0 errors."""
    tinytex_bin = Path(r"C:\Users\21782\TinyTeX\bin\windows")
    pdflatex = str(tinytex_bin / "pdflatex.exe") if (tinytex_bin / "pdflatex.exe").exists() else shutil.which("pdflatex")
    bibtex = str(tinytex_bin / "bibtex.exe") if (tinytex_bin / "bibtex.exe").exists() else shutil.which("bibtex")
    if not pdflatex or not bibtex:
        raise RuntimeError("pdflatex/bibtex binary not found for --compile-receipt")

    with tempfile.TemporaryDirectory(prefix="overleaf_verify_") as td:
        tmp = Path(td)
        for rel, data in members.items():
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)

        def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False)

        r1 = _run([pdflatex, "-interaction=nonstopmode", "main.tex"])
        rb = _run([bibtex, "main"])
        r2 = _run([pdflatex, "-interaction=nonstopmode", "main.tex"])
        r3 = _run([pdflatex, "-interaction=nonstopmode", "main.tex"])
        if any(p.returncode != 0 for p in (r1, rb, r2, r3)):
            raise RuntimeError(f"LaTeX/BibTeX compile failed (rcs={[p.returncode for p in (r1, rb, r2, r3)]})")

        log_txt = (tmp / "main.log").read_text(encoding="utf-8", errors="ignore")
        overfull_hbox = len(re.findall(r"Overfull \\hbox", log_txt))
        fatal_errors = len(re.findall(r"^!", log_txt, re.M))
        pdf_path = tmp / "main.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError("Compiled main.pdf missing")

        import pypdfium2 as pdfium  # noqa: E402
        doc = pdfium.PdfDocument(str(pdf_path))
        total_pages = len(doc)
        ref_pages = []
        for idx in range(total_pages):
            txt = doc[idx].get_textpage().get_text_range()
            if "References" in txt and ("[1]" in txt or "Shuai Bai" in txt):
                ref_pages.append(idx + 1)
        doc.close()

        ref_start = min(ref_pages) if ref_pages else total_pages + 1
        body_pages = ref_start - 1
        return {
            "schema_version": "CausalVisMem-v2.1-TeXBuildReceipt",
            "documentclass": r"\documentclass[sigconf,natbib=true,review]{acmart}",
            "engine": Path(pdflatex).name,
            "total_pages": total_pages,
            "body_pages": body_pages,
            "references_start_page": ref_start,
            "max_sigir_body_pages": 6,
            "sigir_body_limit_ok": body_pages <= 6 and ref_start == 7,
            "fatal_errors": fatal_errors,
            "overfull_hboxes": overfull_hbox,
            "main_tex_sha256": tex_raw_sha,
            "references_bib_sha256": bib_sha,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SIGIR 2027 Resources Overleaf bundle.")
    parser.add_argument("--compile-receipt", action="store_true", help="Compile ZIP via pdflatex+bibtex and emit tex_build_receipt_v21.json.")
    args = parser.parse_args()

    out_zip = ROOT / "dist" / "causalvismem_sigir2027_overleaf.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    main_tex_src = ROOT / "paper" / "main.tex"
    bib_src = ROOT / "paper" / "references.bib"
    assets_dir = ROOT / "results" / "paper_assets_v21"

    tex_raw = main_tex_src.read_text(encoding="utf-8")
    bib_raw = bib_src.read_text(encoding="utf-8")

    # Rewrite `../results/paper_assets_v21/` -> `paper_assets_v21/` inside the zipped Overleaf copy
    tex_overleaf = tex_raw.replace("../results/paper_assets_v21/", "paper_assets_v21/")
    assert "../" not in tex_overleaf, "Residual parent-directory reference '../' found in Overleaf main.tex!"

    # Verify every \cite{...} key exists in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_raw))
    cited_keys = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", tex_overleaf):
        for k in m.group(1).split(","):
            if k.strip():
                cited_keys.add(k.strip())
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        raise ValueError(f"Missing BibTeX entries for citations: {missing_cites}")

    # Collect every referenced \input{...} and \includegraphics{...} file (fail-closed!)
    ref_paths = set()
    for m in re.finditer(r"\\input\{([^}]+)\}", tex_overleaf):
        ref_paths.add(m.group(1).strip())
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_overleaf):
        ref_paths.add(m.group(1).strip())

    members: dict[str, bytes] = {
        "main.tex": tex_overleaf.encode("utf-8"),
        "references.bib": bib_raw.encode("utf-8"),
    }
    for rel in sorted(ref_paths):
        if not rel.startswith("paper_assets_v21/"):
            raise ValueError(f"Unexpected asset path in main.tex: {rel}")
        fname = rel.split("/", 1)[1]
        src_p = assets_dir / fname
        if not src_p.exists():
            raise FileNotFoundError(f"Referenced LaTeX asset missing: {src_p}")
        members[rel] = src_p.read_bytes()

    # Also include supplementary vector figures fig5 & fig6 PDFs alongside the bundle
    for extra in ("fig5_rule_based_error_categories.pdf", "fig6_horizon_retention.pdf"):
        ep = assets_dir / extra
        if ep.exists():
            members[f"paper_assets_v21/{extra}"] = ep.read_bytes()

    tex_sha = _sha256_bytes(main_tex_src.read_bytes())
    bib_sha = _sha256_bytes(bib_src.read_bytes())
    receipt_path = assets_dir / "tex_build_receipt_v21.json"
    if args.compile_receipt:
        receipt = _compile_and_verify_receipt(members, tex_sha, bib_sha)
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Verified TeX compile receipt -> {receipt_path} (body={receipt['body_pages']}/6p, total={receipt['total_pages']}p, overfull={receipt['overfull_hboxes']})")

    build_receipt = None
    if receipt_path.exists():
        cand = json.loads(receipt_path.read_text(encoding="utf-8"))
        if cand.get("main_tex_sha256") == tex_sha and cand.get("references_bib_sha256") == bib_sha:
            build_receipt = cand

    manifest = {
        "bundle_type": "causalvismem_v21_sigir2027_overleaf",
        "entrypoint": "main.tex",
        "compiler": "pdfLaTeX + BibTeX (acmart sigconf,natbib=true,review)",
        "verified_citations": len(cited_keys),
        "verified_build_receipt": build_receipt,
        "member_count": len(members),
        "files": {k: _sha256_bytes(v) for k, v in sorted(members.items())},
    }
    members["OVERLEAF_MANIFEST.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    tmp_dir = out_zip.parent / f".stage_overleaf_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        stage_zip = tmp_dir / "overleaf.zip"
        with zipfile.ZipFile(stage_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc, payload in sorted(members.items()):
                zf.writestr(arc, payload)
        os.replace(stage_zip, out_zip)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    sz_kb = out_zip.stat().st_size / 1024.0
    print(f"Packed {len(members)} Overleaf files ({len(cited_keys)} verified citations, 0 '../' paths) -> {out_zip} ({sz_kb:.1f} KB)")


if __name__ == "__main__":
    main()
