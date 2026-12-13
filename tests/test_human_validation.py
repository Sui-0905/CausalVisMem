"""Regression tests for CausalVisMem v2.1 Opaque-ID, Freshly-Permuted, Tamper-Locked Human Validation Workbenches & Hardened Scorer."""
from __future__ import annotations

import base64
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.human_validation import (
    binary_cohens_kappa,
    export_cf_workbench,
    export_validation_pack,
    gwets_ac1,
    multiclass_cohens_kappa,
    score_annotations,
    score_combined,
)


def _extract_script(html_text: str) -> str:
    m = re.search(r"<script>(.*)</script>", html_text, re.S)
    assert m, "Missing <script> block in generated workbench HTML"
    return m.group(1)


def _run_node_two_stage_pipeline(s1_script: str, s2_script: str, kind: str, assignment_sha: str, tmp_path: Path) -> None:
    """Execute BOTH Stage-1 Blind AND Stage-2 Audit <script>s end-to-end inside Node DOM harnesses, including tamper rejection!"""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js1 = tmp_path / f"{kind}_s1.js"
    js2 = tmp_path / f"{kind}_s2.js"
    js1.write_text(s1_script, encoding="utf-8")
    js2.write_text(s2_script, encoding="utf-8")
    harness = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const kind = process.argv[2];
const code1 = fs.readFileSync(process.argv[3], 'utf8');
const code2 = fs.readFileSync(process.argv[4], 'utf8');
const expectedSha = process.argv[5];

function makeClassList(init = []) {
  const s = new Set(init);
  return {
    add: (...xs) => xs.forEach(x => s.add(x)),
    remove: (...xs) => xs.forEach(x => s.delete(x)),
    toggle: (x, force) => (force === undefined ? (s.has(x) ? s.delete(x) : s.add(x)) : (force ? s.add(x) : s.delete(x))),
    contains: x => s.has(x),
  };
}
function makeRadio(cls, value, disabled = false) {
  return { type: 'radio', className: cls, value, checked: false, disabled };
}

function makeStage1Env(code) {
  const cards = (kind === '100qa'
    ? [{ bid: 'QA-001' }, { bid: 'QA-002' }]
    : [{ bid: 'CF-001', itype: 'image_swap' }, { bid: 'CF-002', itype: 'feedback_flip' }]
  ).map(ds => {
    const inputs = kind === '100qa'
      ? ['A', 'B', 'C', 'D', 'UNSURE'].map(v => makeRadio('blind_choice', v))
      : ['A', 'B', 'C', 'D', 'UNSURE'].flatMap(v => [makeRadio('blind_orig', v), makeRadio('blind_cf', v)]);
    const btn = { disabled: false, textContent: 'Lock', closest: () => card };
    const note = { value: '', disabled: false };
    const card = {
      dataset: Object.assign({ locked: '0' }, ds),
      classList: makeClassList(['card']),
      _inputs: inputs,
      _btn: btn,
      _note: note,
      querySelector(sel) {
        if (sel === '.lock-btn') return btn;
        if (sel === '.note-inp') return note;
        let m = sel.match(/^input\.([a-z_]+):checked$/);
        if (m) return inputs.find(i => i.className === m[1] && i.checked) || null;
        m = sel.match(/^input\.([a-z_]+)\[value="([^"]+)"\]$/);
        if (m) return inputs.find(i => i.className === m[1] && i.value === m[2]) || null;
        return null;
      },
      querySelectorAll(sel) {
        if (sel === 'input[type="radio"]') return inputs;
        const classes = sel.split(',').map(s => s.trim().replace(/^input\./, ''));
        return inputs.filter(i => classes.includes(i.className));
      },
    };
    return card;
  });

  const storage = new Map();
  let throwStorage = false;
  const exported = [];
  const downloads = [];
  const alerts = [];
  const annInput = { value: '', focusCalled: false, focus() { this.focusCalled = true; } };
  const progressEl = { textContent: '' };
  const filterBtn = { textContent: '' };
  const warnEl = { textContent: '', classList: makeClassList(['storage-warn']) };

  const sb = {
    console,
    alert: msg => alerts.push(String(msg)),
    confirm: () => true,
    Blob: class Blob { constructor(parts) { this._text = parts.join(''); } },
    URL: { createObjectURL: blob => { exported.push(JSON.parse(blob._text)); return 'blob://mock'; } },
    FileReader: class FileReader { readAsText(f) { this.result = f._content; if (this.onload) this.onload(); } },
    localStorage: {
      getItem: k => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => { if (throwStorage) throw new Error('QuotaExceededError'); storage.set(k, String(v)); },
    },
    window: { addEventListener: () => {} },
    document: {
      addEventListener: () => {},
      getElementById: id => ({ ann_id: annInput, progress: progressEl, filter_btn: filterBtn, 'storage-warn': warnEl })[id] || null,
      querySelectorAll: sel => (sel === '.card' ? cards : []),
      createElement: () => ({ href: '', download: '', click() { downloads.push(this.download); } }),
    },
  };
  vm.createContext(sb);
  vm.runInContext(code, sb);
  return { sb, cards, annInput, warnEl, exported, downloads, alerts, setThrow: v => { throwStorage = v; } };
}

function makeStage2Env(code) {
  const cards = (kind === '100qa'
    ? [
        { bid: 'QA-001', g: Buffer.from('A').toString('base64'), locked: '0', blind: '' },
        { bid: 'QA-002', g: Buffer.from('C').toString('base64'), locked: '0', blind: '' },
      ]
    : [
        { bid: 'CF-001', itype: 'image_swap', go: Buffer.from('A').toString('base64'), gc: Buffer.from('B').toString('base64'), locked: '0', bo: '', bc: '' },
        { bid: 'CF-002', itype: 'feedback_flip', go: Buffer.from('C').toString('base64'), gc: Buffer.from('D').toString('base64'), locked: '0', bo: '', bc: '' },
      ]
  ).map(ds => {
    const crits = kind === '100qa' ? ['vis_req', 'gt_ok', 'nat_ok'] : ['vis_req', 'orig_ok', 'nat_ok', 'cf_ok'];
    const inputs = crits.flatMap(cls => [makeRadio(cls, 'yes', true), makeRadio(cls, 'no', true)]);
    const box = { classList: makeClassList(['stage-box', 'audit-box', 'waiting-import']) };
    const valSpan = { textContent: '' };
    const badge = { textContent: '', className: 'blind-status' };
    const note = { value: '', disabled: true };
    const card = {
      dataset: ds,
      classList: makeClassList(['card']),
      _inputs: inputs,
      _box: box,
      _badge: badge,
      _note: note,
      querySelector(sel) {
        if (sel === '.audit-box') return box;
        if (sel === '.imported-blind-val') return valSpan;
        if (sel === '.blind-status') return badge;
        if (sel === '.note-inp') return note;
        let m = sel.match(/^input\.([a-z_]+):checked$/);
        if (m) return inputs.find(i => i.className === m[1] && i.checked) || null;
        m = sel.match(/^input\.([a-z_]+)\[value="([^"]+)"\]$/);
        if (m) return inputs.find(i => i.className === m[1] && i.value === m[2]) || null;
        return null;
      },
      querySelectorAll(sel) {
        if (sel === 'input[type="radio"]') return inputs;
        if (sel === 'input[type="radio"], .note-inp') return [...inputs, note];
        return [];
      },
    };
    return card;
  });

  const storage = new Map();
  const exported = [];
  const downloads = [];
  const alerts = [];
  const annInput = { value: '' };
  const progressEl = { textContent: '' };
  const filterBtn = { textContent: '' };
  const warnEl = { textContent: '', classList: makeClassList(['storage-warn']) };

  const sb = {
    console,
    atob: s => Buffer.from(s, 'base64').toString('ascii'),
    alert: msg => alerts.push(String(msg)),
    confirm: () => true,
    Blob: class Blob { constructor(parts) { this._text = parts.join(''); } },
    URL: { createObjectURL: blob => { exported.push(JSON.parse(blob._text)); return 'blob://mock'; } },
    FileReader: class FileReader { readAsText(f) { this.result = f._content; if (this.onload) this.onload(); } },
    localStorage: {
      getItem: k => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
    window: { addEventListener: () => {} },
    document: {
      addEventListener: () => {},
      getElementById: id => ({ ann_id: annInput, progress: progressEl, filter_btn: filterBtn, 'storage-warn': warnEl })[id] || null,
      querySelectorAll: sel => (sel === '.card' ? cards : []),
      createElement: () => ({ href: '', download: '', click() { downloads.push(this.download); } }),
    },
  };
  vm.createContext(sb);
  vm.runInContext(code, sb);
  return { sb, cards, annInput, warnEl, exported, downloads, alerts };
}

// === STAGE 1 TESTS ===
const e1 = makeStage1Env(code1);
e1.sb.loadDraft();
assert.strictEqual(e1.annInput.value, '');
assert.notStrictEqual(e1.sb.safeFilenameWithHash('alice.one'), e1.sb.safeFilenameWithHash('alice@one'));

e1.setThrow(true);
e1.annInput.value = 'ann1';
e1.sb.onAnnotatorChange();
assert(e1.warnEl.classList.contains('visible'), 'Storage failure must show visible warning banner!');
e1.setThrow(false);
e1.sb.saveDraft();
assert(!e1.warnEl.classList.contains('visible'));

if (kind === '100qa') {
  e1.cards[0].querySelector('input.blind_choice[value="A"]').checked = true;
  e1.cards[1].querySelector('input.blind_choice[value="D"]').checked = true;
} else {
  e1.cards[0].querySelector('input.blind_orig[value="A"]').checked = true;
  e1.cards[0].querySelector('input.blind_cf[value="B"]').checked = true;
  e1.cards[1].querySelector('input.blind_orig[value="C"]').checked = true;
}
e1.sb.lockCard(e1.cards[0]._btn);
e1.sb.exportBlind();
const s1Export = e1.exported.at(-1);
assert.strictEqual(s1Export.stage, 1);
assert.strictEqual(s1Export.assignment_sha256, expectedSha);
assert.strictEqual(s1Export.ratings[0].locked, true);
assert.strictEqual(s1Export.ratings[1].locked, false);
assert.strictEqual(s1Export.ratings[0].question_id, undefined, 'Stage-1 export must NOT contain canonical question_id!');

// Switching to ann2 clears ALL inputs cleanly
e1.annInput.value = 'ann2';
e1.sb.onAnnotatorChange();
assert.strictEqual(e1.cards[0].dataset.locked, '0');
assert(e1.cards[0]._inputs.every(i => !i.checked && !i.disabled));

// === STAGE 2 TESTS ===
const e2 = makeStage2Env(code2);
e2.sb.resetAllCards();
assert(e2.cards[0]._inputs.every(i => i.disabled));

// Import Stage-1 blind JSON -> card #0 unlocks audit; card #1 stays disabled
e2.sb.importJson({ target: { files: [{ _content: JSON.stringify(s1Export) }], value: 'x' } });
assert.strictEqual(e2.annInput.value, 'ann1');
assert.strictEqual(e2.cards[0].dataset.locked, '1');
assert.strictEqual(e2.cards[1].dataset.locked, '0');

// Complete Stage-2 votes on card #0 and export
const crits = kind === '100qa' ? ['vis_req', 'gt_ok', 'nat_ok'] : ['vis_req', 'orig_ok', 'nat_ok', 'cf_ok'];
crits.forEach(cls => { e2.cards[0].querySelector(`input.${cls}[value="yes"]`).checked = true; });
e2.sb.onVote();
e2.sb.exportRatings();
const s2Export = e2.exported.at(-1);
assert.strictEqual(s2Export.stage, 2);
assert.strictEqual(s2Export.assignment_sha256, expectedSha);
assert.strictEqual(s2Export.ratings[0].revealed, true);
assert.strictEqual(s2Export.ratings[0].approved, true);
assert.strictEqual(s2Export.ratings[1].revealed, false);
assert.strictEqual(s2Export.ratings[1].approved, null);

// === ADVERSARIAL TAMPER REJECTION TESTS (P0 #2!) ===
// 1) Attempting to re-import Stage-1 with replaced blind answer 'D' MUST BE REJECTED without mutating card #0!
const tamperedS1 = JSON.parse(JSON.stringify(s1Export));
if (kind === '100qa') tamperedS1.ratings[0].blind_choice = 'D';
else tamperedS1.ratings[0].blind_orig = 'D';
e2.sb.importJson({ target: { files: [{ _content: JSON.stringify(tamperedS1) }], value: 'x' } });
assert(e2.alerts.at(-1).includes('导入被拒绝'), 'Stage 2 MUST reject overwriting locked blind answer after gold reveal!');
e2.sb.exportRatings();
const afterTamper = e2.exported.at(-1);
if (kind === '100qa') assert.strictEqual(afterTamper.ratings[0].blind_choice, 'A', 'Locked blind answer must remain A!');
else assert.strictEqual(afterTamper.ratings[0].blind_orig, 'A', 'Locked CF blind_orig must remain A!');

// 2) Attempting to import with wrong assignment_sha256 MUST BE REJECTED!
const badSha = JSON.parse(JSON.stringify(s1Export));
badSha.assignment_sha256 = '0000000000000000000000000000000000000000000000000000000000000000';
e2.sb.importJson({ target: { files: [{ _content: JSON.stringify(badSha) }], value: 'x' } });
assert(e2.alerts.at(-1).includes('assignment_sha256'), 'Stage 2 MUST reject mismatched assignment_sha256!');

// 3) BOTH 100qa AND CF: unexpected external question_id='UNRELATED' AND pair_id='UNRELATED' MUST BE REJECTED!
const badQid = JSON.parse(JSON.stringify(s1Export));
badQid.ratings[0].question_id = 'UNRELATED';
e2.sb.importJson({ target: { files: [{ _content: JSON.stringify(badQid) }], value: 'x' } });
assert(e2.alerts.at(-1).includes('导入被拒绝') || e2.alerts.at(-1).includes('question_id'), kind + ' Stage 2 MUST reject external question_id field!');

const badPid = JSON.parse(JSON.stringify(s1Export));
badPid.ratings[0].pair_id = 'UNRELATED';
e2.sb.importJson({ target: { files: [{ _content: JSON.stringify(badPid) }], value: 'x' } });
assert(e2.alerts.at(-1).includes('导入被拒绝') || e2.alerts.at(-1).includes('pair_id'), kind + ' Stage 2 MUST reject external pair_id field!');

// Stage 1 must ALSO reject external question_id / pair_id!
e1.sb.importBlind({ target: { files: [{ _content: JSON.stringify(badPid) }], value: 'x' } });
assert(e1.alerts.at(-1).includes('导入被拒绝'), kind + ' Stage 1 MUST reject external pair_id field!');

// 4) Case-variant annotator ID ('ANN1' vs 'ann1') MUST share the same localStorage immutability lock!
const caseTamper = JSON.parse(JSON.stringify(tamperedS1));
caseTamper.annotator = 'ANN1';
e2.sb.importJson({ target: { files: [{ _content: JSON.stringify(caseTamper) }], value: 'x' } });
assert(e2.alerts.at(-1).includes('导入被拒绝'), kind + ' Stage 2 MUST block case-variant annotator lock bypass!');

console.log(kind, 'TWO_STAGE_DOM_PASS');
"""
    hp = tmp_path / f"{kind}_two_stage_harness.js"
    hp.write_text(harness, encoding="utf-8")
    proc = subprocess.run([node, str(hp), kind, str(js1), str(js2), assignment_sha], capture_output=True, text=True)
    assert proc.returncode == 0, f"Two-stage Node DOM test failed for {kind}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TWO_STAGE_DOM_PASS" in proc.stdout


def test_export_opaque_fresh_permuted_workbenches_and_dom_tamper_lock(tmp_path: Path) -> None:
    rel = ROOT / "data" / "release_v21"
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    h100 = export_validation_pack(rel, dir_a, n_total=100, seed=42)
    hcf = export_cf_workbench(rel, dir_a, seed=42)
    # Second default export MUST draw a fresh unpredictable permutation seed!
    export_validation_pack(rel, dir_b, n_total=100, seed=42)

    h100_s2 = dir_a / "human_validation_100qa_v21_stage2_audit.html"
    hcf_s2 = dir_a / "human_validation_cf_v21_stage2_audit.html"
    k100 = json.loads((dir_a / "coordinator_key_100qa_v21.json").read_text(encoding="utf-8"))
    k100_b = json.loads((dir_b / "coordinator_key_100qa_v21.json").read_text(encoding="utf-8"))
    kcf = json.loads((dir_a / "coordinator_key_cf_v21.json").read_text(encoding="utf-8"))
    p100 = json.loads((dir_a / "human_validation_100qa_v21_pack.json").read_text(encoding="utf-8"))
    pcf = json.loads((dir_a / "human_validation_cf_v21_pack.json").read_text(encoding="utf-8"))

    # Fresh per-item OS CSPRNG option permutation across exports (defeats deterministic recipe key recovery!)
    assert k100["perm_mode"] == "per_item_csprng" and k100["perm_seed"] is None
    assert k100_b["perm_mode"] == "per_item_csprng" and k100_b["perm_seed"] is None
    assert k100["assignment_sha256"] != k100_b["assignment_sha256"]
    diff_golds = sum(
        1 for bid in k100["items"] if k100["items"][bid]["display_gold"] != k100["items"][bid]["canonical_gold"]
    )
    assert diff_golds >= 50, f"Expected fresh permutation to move ~75% of gold letters, moved only {diff_golds}/100"

    # Exact 100 Non-CF QA + 44 CF counts & ZERO canonical overlap!
    assert p100["n_items"] == 100 and len(p100["items"]) == 100
    assert pcf["n_items"] == 44 and len(pcf["items"]) == 44
    assert [x["blind_id"] for x in p100["items"]] == [f"QA-{i:03d}" for i in range(1, 101)]
    assert [x["blind_id"] for x in pcf["items"]] == [f"CF-{i:03d}" for i in range(1, 45)]
    assert Counter(x["intervention_type"] for x in pcf["items"]) == {"image_swap": 14, "feedback_flip": 30}
    q100_canon = {v["question_id"] for v in k100["items"].values()}
    qcf_canon = {v["question_id"] for v in kcf["items"].values()}
    assert len(q100_canon) == 100 and len(qcf_canon) == 44 and len(q100_canon & qcf_canon) == 0

    t100 = h100.read_text(encoding="utf-8")
    t100_s2 = h100_s2.read_text(encoding="utf-8")
    tcf = hcf.read_text(encoding="utf-8")
    tcf_s2 = hcf_s2.read_text(encoding="utf-8")
    p100_raw = (dir_a / "human_validation_100qa_v21_pack.json").read_text(encoding="utf-8")
    pcf_raw = (dir_a / "human_validation_cf_v21_pack.json").read_text(encoding="utf-8")

    # ZERO filename leaks across all 4 HTMLs AND BOTH blind JSON packs!
    leak_pat = re.compile(r"early_incomplete|target_complete|early_probe|target_probe|mid_progress|\.jpg|FRAME_1|step\d{2}_", re.I)
    for txt in (t100, t100_s2, tcf, tcf_s2, p100_raw, pcf_raw):
        assert not leak_pat.search(txt)

    # ZERO canonical IDs, ZERO task substrings (_cmcabs_ etc.), ZERO gold/subtask in Stage-1 HTMLs & Blind Packs!
    s1_forbidden = (
        "data-g=", "data-gold=", "data-go=", "data-gc=", "data-qid=", "data-pid=",
        "gold-banner", "gold_choice", "gold_orig", "gold_cf", "correct_choice", "gold_answer",
        "官方正确答案", "官方原金标", "任务 Task:", "任务:",
        "visual_unanswerable_abstention", "loftus_verbal_misinformation",
        "_cmcabs_", "_ver_0", "_dvu_0", "_esb_0", "_evicf_0", "_cf_swap_", "_cf_flip_",
        "crafts_daily_0", "culinary_0", "repair_assembly_0",
    )
    for tok in s1_forbidden:
        assert tok not in t100, f"Stage-1 100qa leaked {tok!r}"
        assert tok not in tcf, f"Stage-1 CF leaked {tok!r}"
    # Blind pack JSONs ALSO contain zero canonical IDs, zero scenario names, zero semantic filenames, and zero gold fields!
    for tok in ("question_id", "pair_id", "scenario_id", "correct_choice", "gold_answer", "_cmcabs_", "_cf_swap_", "_cf_flip_", "crafts_daily_0", "culinary_0", "repair_assembly_0"):
        assert tok not in p100_raw, f"100qa blind pack leaked {tok!r}"
        assert tok not in pcf_raw, f"CF blind pack leaked {tok!r}"

    # 1:1 feedback_flip parity (30 flip pairs x 2 evidence sessions = 60!)
    assert t100.count("反事实翻转后完整对话") == 0
    assert tcf.count("反事实翻转后完整对话") == 60
    assert tcf_s2.count("反事实翻转后完整对话") == 60

    # Every embedded image is valid JPEG base64 and every dialogue [Attached: ...] badge has a matching rendered photo!
    for label, html_txt in (("100qa_s1", t100), ("cf_s1", tcf)):
        cards = html_txt.split('<div class="card"')[1:]
        for idx, card in enumerate(cards, 1):
            badges = set(re.findall(r"\[附照片 / Attached: ([^\]]+)\]", card))
            captions = " ".join(re.findall(r"<figcaption>(.*?)</figcaption>", card, re.S))
            for b in badges:
                assert b in captions, f"[{label}] Card #{idx} dialogue references '{b}' not rendered in gallery!"
            for b64 in re.findall(r'src="data:image/jpeg;base64,([^"]+)"', card):
                raw = base64.b64decode(b64)
                assert raw[:2] == b"\xff\xd8", f"[{label}] Card #{idx} invalid JPEG"

    # Real Node DOM two-stage execution INCLUDING post-reveal tamper rejection!
    _run_node_two_stage_pipeline(_extract_script(t100), _extract_script(t100_s2), "100qa", p100["assignment_sha256"], tmp_path)
    _run_node_two_stage_pipeline(_extract_script(tcf), _extract_script(tcf_s2), "cf", pcf["assignment_sha256"], tmp_path)


def test_scorer_fail_closed_tamper_verification_and_order_invariant_pools(tmp_path: Path) -> None:
    rel = ROOT / "data" / "release_v21"
    export_validation_pack(rel, tmp_path, n_total=100, seed=42, perm_seed=12345)
    export_cf_workbench(rel, tmp_path, seed=42, perm_seed=67890)
    kq_p = tmp_path / "coordinator_key_100qa_v21.json"
    kc_p = tmp_path / "coordinator_key_cf_v21.json"
    kq = json.loads(kq_p.read_text(encoding="utf-8"))
    kc = json.loads(kc_p.read_text(encoding="utf-8"))

    # 1. Rejects Stage-1 blind export
    f_s1 = tmp_path / "s1.json"
    f_s1.write_text(json.dumps({"workbench": "causalvismem_v21_100qa_stage1_blind", "stage": 1, "annotator": "a", "ratings": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Stage-1 blind export"):
        score_annotations(f_s1)

    # 2. Rejects unknown/bogus canonical IDs, wrong pair->question mapping, missing `revealed`, and string `"false"`!
    bogus_qa = {
        "workbench": "causalvismem_v21_100qa",
        "annotator": "a1",
        "ratings": [{"question_id": "bogus", "revealed": True, "blind_choice": "A", "approved": True}],
    }
    f_bog = tmp_path / "bogus.json"
    f_bog.write_text(json.dumps(bogus_qa), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown question_id 'bogus'"):
        score_annotations(f_bog)

    real_cf_meta = next(iter(kc["items"].values()))
    bad_map_cf = {
        "workbench": "causalvismem_v21_cf",
        "annotator": "c1",
        "ratings": [
            {
                "pair_id": real_cf_meta["pair_id"],
                "question_id": "wrong_release_id",
                "intervention_type": real_cf_meta["intervention_type"],
                "revealed": True,
                "blind_orig": "A",
                "blind_cf": "B",
                "approved": True,
            }
        ],
    }
    f_badcf = tmp_path / "badcf.json"
    f_badcf.write_text(json.dumps(bad_map_cf), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid pair-to-question mapping"):
        score_annotations(f_badcf)

    # Missing `revealed` MUST fail closed (NOT default to True!)
    real_qa_meta = next(iter(kq["items"].values()))
    no_rev = {
        "workbench": "causalvismem_v21_100qa",
        "annotator": "a1",
        "ratings": [{"question_id": real_qa_meta["question_id"], "blind_choice": "A", "approved": True}],
    }
    f_norev = tmp_path / "norev.json"
    f_norev.write_text(json.dumps(no_rev), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required boolean field 'revealed'"):
        score_annotations(f_norev)

    # String `"false"` MUST fail closed (NOT coerce via bool("false") -> True!)
    str_bool = {
        "workbench": "causalvismem_v21_100qa",
        "annotator": "a1",
        "ratings": [{"question_id": real_qa_meta["question_id"], "revealed": True, "blind_choice": real_qa_meta["canonical_gold"], "approved": "false"}],
    }
    f_strb = tmp_path / "strb.json"
    f_strb.write_text(json.dumps(str_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="must be boolean or null"):
        score_annotations(f_strb)

    # 3. Blinded exports + Coordinator Key + Retained Stage-1 verification & tamper rejection!
    qa_bids = ["QA-001", "QA-002", "QA-003", "QA-004"]
    cf_bids = ["CF-001", "CF-002"]

    def _mk_qa_pair(ann: str, app_flags: list[bool], *, unlocked_last: bool = False) -> tuple[dict, dict]:
        s1_rows, s2_rows = [], []
        for idx, bid in enumerate(qa_bids):
            km = kq["items"][bid]
            is_lk = not (unlocked_last and idx == len(qa_bids) - 1)
            ch = km["display_gold"] if app_flags[idx] else "UNSURE"
            s1_rows.append({"blind_id": bid, "locked": is_lk, "blind_choice": ch if is_lk else None, "draft_blind_choice": None, "note": ""})
            v = app_flags[idx]
            s2_rows.append(
                {
                    "blind_id": bid,
                    "revealed": is_lk,
                    "blind_choice": ch if is_lk else None,
                    "blind_correct": (ch == km["display_gold"]) if is_lk else None,
                    "visual_indispensable": True if is_lk else None,
                    "gt_correct": v if is_lk else None,
                    "natural": True if is_lk else None,
                    "approved": v if is_lk else None,
                    "note": "",
                }
            )
        return (
            {"workbench": "causalvismem_v21_100qa_stage1_blind", "stage": 1, "assignment_sha256": kq["assignment_sha256"], "annotator": ann, "ratings": s1_rows},
            {"workbench": "causalvismem_v21_100qa", "stage": 2, "assignment_sha256": kq["assignment_sha256"], "annotator": ann, "ratings": s2_rows},
        )

    def _mk_cf_pair(ann: str, app_flags: list[bool]) -> tuple[dict, dict]:
        s1_rows, s2_rows = [], []
        for idx, bid in enumerate(cf_bids):
            km = kc["items"][bid]
            bo, bc = km["display_gold_orig"], km["display_gold_cf"]
            v = app_flags[idx]
            s1_rows.append({"blind_id": bid, "intervention_type": km["intervention_type"], "locked": True, "blind_orig": bo, "blind_cf": bc, "note": ""})
            s2_rows.append(
                {
                    "blind_id": bid,
                    "intervention_type": km["intervention_type"],
                    "revealed": True,
                    "blind_orig": bo,
                    "blind_cf": bc,
                    "blind_orig_correct": True,
                    "blind_cf_correct": True,
                    "blind_paired_cvc": True,
                    "visual_indispensable": True,
                    "orig_valid": v,
                    "natural": True,
                    "cf_valid": True,
                    "approved": v,
                    "note": "",
                }
            )
        return (
            {"workbench": "causalvismem_v21_cf_stage1_blind", "stage": 1, "assignment_sha256": kc["assignment_sha256"], "annotator": ann, "ratings": s1_rows},
            {"workbench": "causalvismem_v21_cf", "stage": 2, "assignment_sha256": kc["assignment_sha256"], "annotator": ann, "ratings": s2_rows},
        )

    s1_q1, s2_q1 = _mk_qa_pair("qa_ann1", [True, True, True, True], unlocked_last=True)
    s1_q2, s2_q2 = _mk_qa_pair("qa_ann2", [False, False, False, False], unlocked_last=False)
    s1_c1, s2_c1 = _mk_cf_pair("cf_ann1", [True, True])
    s1_c2, s2_c2 = _mk_cf_pair("cf_ann2", [False, False])

    p_s1_q1, p_s2_q1 = tmp_path / "s1_q1.json", tmp_path / "s2_q1.json"
    p_s1_q2, p_s2_q2 = tmp_path / "s1_q2.json", tmp_path / "s2_q2.json"
    p_s1_c1, p_s2_c1 = tmp_path / "s1_c1.json", tmp_path / "s2_c1.json"
    p_s1_c2, p_s2_c2 = tmp_path / "s1_c2.json", tmp_path / "s2_c2.json"
    for p, obj in (
        (p_s1_q1, s1_q1), (p_s2_q1, s2_q1), (p_s1_q2, s1_q2), (p_s2_q2, s2_q2),
        (p_s1_c1, s1_c1), (p_s2_c1, s2_c1), (p_s1_c2, s1_c2), (p_s2_c2, s2_c2),
    ):
        p.write_text(json.dumps(obj), encoding="utf-8")

    # Stage-1 tamper check rejects modified blind answer in Stage 2!
    tampered_s2 = json.loads(json.dumps(s2_q2))
    tampered_s2["ratings"][0]["blind_choice"] = kq["items"]["QA-001"]["display_gold"]
    tampered_s2["ratings"][0]["blind_correct"] = True
    p_tamp = tmp_path / "tamp_s2.json"
    p_tamp.write_text(json.dumps(tampered_s2), encoding="utf-8")
    with pytest.raises(ValueError, match="Stage-2 blind answer tampered"):
        score_annotations(p_s2_q1, p_tamp, key_path=kq_p, stage1_paths=[p_s1_q1, p_s1_q2])

    # Tampered blind_correct (contradicting Coordinator Key) rejected!
    lied_s2 = json.loads(json.dumps(s2_q2))
    lied_s2["ratings"][0]["blind_correct"] = True  # blind_choice is UNSURE -> truth is False!
    p_lied = tmp_path / "lied_s2.json"
    p_lied.write_text(json.dumps(lied_s2), encoding="utf-8")
    with pytest.raises(ValueError, match="Tampered blind_correct"):
        score_annotations(p_lied, key_path=kq_p, stage1_paths=[p_s1_q2])

    # Partial-vote approved=True forgery MUST fail closed!
    forged_app = json.loads(json.dumps(s2_q1))
    forged_app["ratings"][0]["visual_indispensable"] = False
    forged_app["ratings"][0]["gt_correct"] = None
    forged_app["ratings"][0]["natural"] = None
    forged_app["ratings"][0]["approved"] = True
    p_forged = tmp_path / "forged_app.json"
    p_forged.write_text(json.dumps(forged_app), encoding="utf-8")
    with pytest.raises(ValueError, match="Partial-vote approved forgery rejected"):
        score_annotations(p_forged, key_path=kq_p, stage1_paths=[p_s1_q1])

    # Omitting ANY locked Stage-1 item from Stage-2 export MUST fail closed!
    dropped_s2 = json.loads(json.dumps(s2_q2))
    dropped_s2["ratings"] = dropped_s2["ratings"][1:]  # Drop locked QA-001!
    p_drop = tmp_path / "dropped_s2.json"
    p_drop.write_text(json.dumps(dropped_s2), encoding="utf-8")
    with pytest.raises(ValueError, match="locked Stage-1 item\\(s\\) omitted"):
        score_annotations(p_drop, key_path=kq_p, stage1_paths=[p_s1_q2])

    # Calling scorer WITHOUT retained Stage-1 blind exports MUST fail closed by default!
    with pytest.raises(ValueError, match="requires retained Stage-1 blind export"):
        score_annotations(p_s2_q1, p_s2_q2, key_path=kq_p)
    with pytest.raises(ValueError, match="requires retained Stage-1 blind export"):
        score_combined(p_s2_q1, p_s2_q2, p_s2_c1, p_s2_c2, qa_key_path=kq_p, cf_key_path=kc_p)

    # 4. DISTINCT RATER POOLS ORDER-INVARIANCE (P1 #7!): swapping (CF-C, CF-D) -> (CF-D, CF-C) gives IDENTICAL pooled metrics!
    comb_ab_cd = score_combined(
        p_s2_q1, p_s2_q2, p_s2_c1, p_s2_c2,
        qa_key_path=kq_p, cf_key_path=kc_p,
        qa_stage1_paths=[p_s1_q1, p_s1_q2], cf_stage1_paths=[p_s1_c1, p_s1_c2],
    )
    comb_ab_dc = score_combined(
        p_s2_q1, p_s2_q2, p_s2_c2, p_s2_c1,
        qa_key_path=kq_p, cf_key_path=kc_p,
        qa_stage1_paths=[p_s1_q1, p_s1_q2], cf_stage1_paths=[p_s1_c2, p_s1_c1],
    )
    assert comb_ab_cd["rater_pool_design"] == "distinct_rater_pools"
    assert comb_ab_cd["combined_n_both_locked"] == 5  # 3 locked QA + 2 locked CF
    assert comb_ab_cd["combined_metrics"]["approved"]["cohens_kappa"] is None
    assert "distinct_rater_pools" in comb_ab_cd["combined_metrics"]["approved"]["cohens_kappa_note"]
    assert comb_ab_cd["combined_metrics"] == comb_ab_dc["combined_metrics"], "Distinct-pool combined metrics MUST be 100% order-invariant!"
    assert comb_ab_cd["non_cf_100qa"]["stage1_verified"] is True
    assert comb_ab_cd["all_cf"]["stage1_verified"] is True

    # 5. Same rater pair in swapped CF argument order auto-aligns and computes pooled Cohen's kappa cleanly!
    s1_qa_al, s2_qa_al = _mk_qa_pair("alice", [True, True, False, True])
    s1_qa_bo, s2_qa_bo = _mk_qa_pair("bob", [True, False, False, True])
    s1_cf_al, s2_cf_al = _mk_cf_pair("alice", [True, False])
    s1_cf_bo, s2_cf_bo = _mk_cf_pair("bob", [True, True])
    for fn, obj in (
        ("s1_q_al.json", s1_qa_al), ("q_al.json", s2_qa_al),
        ("s1_q_bo.json", s1_qa_bo), ("q_bo.json", s2_qa_bo),
        ("s1_c_al.json", s1_cf_al), ("c_al.json", s2_cf_al),
        ("s1_c_bo.json", s1_cf_bo), ("c_bo.json", s2_cf_bo),
    ):
        (tmp_path / fn).write_text(json.dumps(obj), encoding="utf-8")
    comb_same = score_combined(
        tmp_path / "q_al.json", tmp_path / "q_bo.json",
        tmp_path / "c_bo.json", tmp_path / "c_al.json",
        qa_key_path=kq_p, cf_key_path=kc_p,
        qa_stage1_paths=[tmp_path / "s1_q_al.json", tmp_path / "s1_q_bo.json"],
        cf_stage1_paths=[tmp_path / "s1_c_bo.json", tmp_path / "s1_c_al.json"],
    )
    assert comb_same["rater_pool_design"] == "same_rater_pair"
    assert comb_same["annotators"] == ["alice", "bob"]
    assert comb_same["combined_metrics"]["approved"]["cohens_kappa"] is not None

    # 6. Statistical primitives sanity
    assert binary_cohens_kappa([True, True, True], [True, True, True]) is None
    assert multiclass_cohens_kappa(["A", "A", "A"], ["A", "A", "A"]) is None
    assert gwets_ac1([True, True, True], [True, True, True]) == 1.0
    assert multiclass_cohens_kappa(["A", "B", "C", "D"], ["A", "B", "C", "D"]) == 1.0


def test_live_zh_companions_zero_leak_and_valid_js(tmp_path: Path) -> None:
    hv_dir = ROOT / "results" / "human_validation_v21"
    from scripts.build_zh_companions import audit_companion_html
    p100 = json.loads((hv_dir / "human_validation_100qa_v21_pack.json").read_text(encoding="utf-8"))
    pcf = json.loads((hv_dir / "human_validation_cf_v21_pack.json").read_text(encoding="utf-8"))
    tz100 = (hv_dir / "companion_zh_100qa_v21.html").read_text(encoding="utf-8")
    tzcf = (hv_dir / "companion_zh_cf_v21.html").read_text(encoding="utf-8")
    assert p100["n_items"] == 100 and pcf["n_items"] == 44
    audit_companion_html(tz100, p100, "companion_zh_100qa_v21.html")
    audit_companion_html(tzcf, pcf, "companion_zh_cf_v21.html")
    node = shutil.which("node")
    if node:
        for lbl, txt in (("zh_100qa", tz100), ("zh_cf", tzcf)):
            js_f = tmp_path / f"{lbl}.js"
            js_f.write_text(_extract_script(txt), encoding="utf-8")
            proc = subprocess.run([node, "--check", str(js_f)], capture_output=True, text=True)
            assert proc.returncode == 0, f"{lbl} JS syntax error: {proc.stderr}"
