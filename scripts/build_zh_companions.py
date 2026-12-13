"""Build 100% synced, opaque-ID, zero-leak Chinese companion manuals for CausalVisMem v2.1 human validation.

Generates:
  - results/human_validation_v21/companion_zh_100qa_v21.html  (100 Non-CF cards, QA-001..QA-100)
  - results/human_validation_v21/companion_zh_cf_v21.html     (44 CF pairs, CF-001..CF-044)

Guarantees:
  - 100% 1-to-1 card order, opaque `blind_id`, `assignment_sha256`, project pill, and permuted A/B/C/D choice
    alignment with `human_validation_100qa_v21_pack.json` and `human_validation_cf_v21_pack.json`.
  - Uses pre-resolved `flipped_sessions_data` directly from the zero-leak blind pack for exact 1:1 VLM & English
    Stage-1 HTML parity.
  - Strict KeyError on ANY missing EN->ZH translation (zero silent untranslated fallback!).
  - Built-in ZERO-LEAK audit: forbids ANY gold choice/answer, task/subtask label, canonical ID (`_cmcabs_`,
    `_ver_`, `_dvu_`, `_esb_`, `_evicf_`, `_cf_swap_`, `_cf_flip_`, scenario IDs), raw frame filename, or
    dried-flower mistranslation (`干花`).

Usage:
    python scripts/build_zh_companions.py
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.human_validation import LETTERS, _build_neutral_frame_labels  # noqa: E402

TRANS_PATH = ROOT / "scripts" / "zh_companion_translations_v21.json"
HV_DIR = ROOT / "results" / "human_validation_v21"

CSS = """
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, "Microsoft YaHei", "PingFang SC", sans-serif; max-width: 960px; margin: 14px auto; padding: 0 14px 40px; background: #f8fafc; color: #0f172a; line-height: 1.6; }
  .topbar { position: sticky; top: 0; background: #1e293b; color: #fff; padding: 10px 14px; border-radius: 8px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; z-index: 30; margin-bottom: 14px; box-shadow: 0 3px 10px rgba(0,0,0,0.2); font-size: 13.5px; }
  .topbar input { padding: 5px 8px; border-radius: 5px; border: none; font-size: 13px; }
  .topbar input[type="number"] { width: 72px; }
  .topbar input[type="text"] { width: 170px; }
  .topbar button { padding: 5px 11px; border: none; border-radius: 5px; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; font-size: 12.5px; }
  .topbar button:hover { background: #1d4ed8; }
  .topbar button.sec { background: #475569; }
  .topbar button.sec:hover { background: #334155; }
  .guide-box { background: #eff6ff; border: 1px solid #93c5fd; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; font-size: 13.5px; }
  .guide-box summary { font-weight: 700; font-size: 15px; color: #1e3a8a; cursor: pointer; }
  .guide-box h4 { margin: 12px 0 6px; color: #1e40af; font-size: 14px; border-bottom: 1px dashed #bfdbfe; padding-bottom: 3px; }
  .guide-box ul, .guide-box ol { margin: 6px 0; padding-left: 20px; }
  .guide-box li { margin: 4px 0; }
  .warn { background: #fffbeb; border: 1px solid #f59e0b; border-radius: 6px; padding: 8px 10px; margin: 8px 0; color: #92400e; }
  .ok-tip { background: #f0fdf4; border: 1px solid #86efac; border-radius: 6px; padding: 8px 10px; margin: 8px 0; color: #166534; }
  .card { background: #fff; border: 1px solid #cbd5e1; border-left: 5px solid #2563eb; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); scroll-margin-top: 76px; }
  .card.hidden-search { display: none; }
  .meta { font-size: 12.5px; color: #475569; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #f1f5f9; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px; align-items: center; }
  .meta .num { font-size: 15px; font-weight: 800; color: #1d4ed8; }
  .proj-pill { display: inline-block; background: #e0e7ff; color: #3730a3; padding: 1px 7px; border-radius: 4px; font-weight: 700; font-size: 11.5px; margin-left: 4px; }
  .sess-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 10px; margin: 6px 0; font-size: 13px; }
  .sess-hdr { font-weight: 700; color: #1e40af; margin-bottom: 4px; font-size: 13px; }
  .turn { margin: 3px 0; }
  .turn.changed { background: #ffedd5; padding: 3px 6px; border-radius: 4px; border-left: 3px solid #ea580c; }
  .spk { font-weight: 700; color: #334155; }
  .img-badge { display: inline-block; background: #dbeafe; color: #1e40af; padding: 1px 6px; border-radius: 4px; font-size: 11.5px; font-weight: 600; margin-left: 4px; }
  .cf-panel { background: #fff7ed; border: 1px solid #fdba74; border-radius: 6px; padding: 9px 11px; margin: 8px 0; font-size: 13px; }
  .q-box { background: #fefce8; border: 1px solid #fde047; border-radius: 6px; padding: 10px 12px; margin: 10px 0 8px; font-size: 14.5px; }
  .choices { margin: 6px 0 10px; }
  .choice { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 5px; padding: 6px 10px; margin: 5px 0; font-size: 13.5px; }
  .choice b { color: #0f172a; margin-right: 4px; }
  .card-foot { display: flex; justify-content: space-between; font-size: 12px; color: #64748b; border-top: 1px solid #f1f5f9; padding-top: 6px; margin-top: 6px; }
  .card-foot a { color: #2563eb; text-decoration: none; font-weight: 600; }
  .card-foot a:hover { text-decoration: underline; }
"""

COMMON_JS = """
<script>
function jumpToCard() {
  const n = parseInt(document.getElementById('jump_num').value, 10);
  const el = document.getElementById('card-' + n);
  if (el) {
    el.classList.remove('hidden-search');
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    el.style.outline = '3px solid #f59e0b';
    setTimeout(() => { el.style.outline = ''; }, 1400);
  } else {
    alert('未找到第 ' + n + ' 题');
  }
}
document.getElementById('jump_num').addEventListener('keydown', e => { if (e.key === 'Enter') jumpToCard(); });
function filterCards() {
  const kw = document.getElementById('search_kw').value.trim().toLowerCase();
  document.querySelectorAll('.card').forEach(c => {
    if (!kw) { c.classList.remove('hidden-search'); return; }
    const txt = c.textContent.toLowerCase();
    c.classList.toggle('hidden-search', !txt.includes(kw));
  });
}
let allOpen = true;
function toggleAllDialogues() {
  allOpen = !allOpen;
  document.querySelectorAll('.card details').forEach(d => { d.open = allOpen; });
  document.getElementById('dlg_btn').textContent = allOpen ? '折叠全部对话' : '展开全部对话';
}
</script>
"""

SPEAKER_ZH = {
    "User": "用户 (User):",
    "Assistant": "助手 (Assistant):",
}


def _tr(trans: Dict[str, str], text: str, ctx: str) -> str:
    key = text.strip()
    if key not in trans:
        raise KeyError(f"Missing ZH translation [{ctx}]: {key!r}")
    return trans[key]


def _render_sessions_zh(
    ev_sessions_data: List[Dict[str, Any]],
    label_map: Dict[str, str],
    trans: Dict[str, str],
    ctx_prefix: str,
) -> str:
    blocks = []
    for s in ev_sessions_data:
        sid = int(s["session_id"])
        turns_html = []
        for idx_t, t in enumerate(s["turns"]):
            spk = SPEAKER_ZH.get(t["speaker"], f'{html.escape(t["speaker"])}:')
            zh_txt = _tr(trans, t["text"], f"{ctx_prefix}:s{sid}:t{idx_t}")
            badge = ""
            if t.get("share_image") and t.get("image_rel"):
                lbl = label_map.get(t["image_rel"], f"Session {sid} Photo")
                badge = f' <span class="img-badge">[附照片: {html.escape(lbl)}]</span>'
            turns_html.append(
                f'<div class="turn"><span class="spk">{spk}</span> {html.escape(zh_txt)}{badge}</div>'
            )
        blocks.append(
            f'<div class="sess-box"><div class="sess-hdr">Session {sid} ({html.escape(s["date"])})</div>'
            f'{"".join(turns_html)}</div>'
        )
    return "".join(blocks)


def _render_flipped_sessions_zh(
    flipped_sessions_data: List[Dict[str, Any]],
    label_map: Dict[str, str],
    trans: Dict[str, str],
    ctx_prefix: str,
) -> str:
    blocks = []
    for s_dict in flipped_sessions_data:
        sid = int(s_dict["session_id"])
        turns_html = []
        for idx_t, t in enumerate(s_dict["turns"]):
            spk = SPEAKER_ZH.get(t["speaker"], f'{html.escape(t["speaker"])}:')
            zh_txt = _tr(trans, t["text"], f"{ctx_prefix}:flip:s{sid}:t{idx_t}")
            badge = ""
            if t.get("share_image") and t.get("image_rel"):
                lbl = label_map.get(t["image_rel"], f"Session {sid} Photo")
                badge = f' <span class="img-badge">[附照片: {html.escape(lbl)}]</span>'
            cls = "turn changed" if t.get("changed") else "turn"
            turns_html.append(
                f'<div class="{cls}"><span class="spk">{spk}</span> {html.escape(zh_txt)}{badge}</div>'
            )
        blocks.append(
            f'<div class="sess-box"><div class="sess-hdr">Session {sid} (反事实翻转后完整对话 / Flipped Session)</div>'
            f'{"".join(turns_html)}</div>'
        )
    return "".join(blocks)


def build_100qa_companion(blind_pack: Dict[str, Any], trans: Dict[str, str]) -> str:
    items = blind_pack["items"]
    sha_short = blind_pack["assignment_sha256"][:12]
    n = len(items)
    cards = []
    for idx, item in enumerate(items, 1):
        bid = item["blind_id"]
        proj = item.get("project_name", "")
        proj_pill = f'<span class="proj-pill">{html.escape(proj)}</span>' if proj else ""
        ev_sessions = item["evidence_sessions_data"]
        label_map, _, _ = _build_neutral_frame_labels(ev_sessions)
        sess_html = _render_sessions_zh(ev_sessions, label_map, trans, f"100qa:{bid}")
        q_zh = _tr(trans, item["question"], f"100qa:q:{bid}")
        choices_html = "".join(
            f'<div class="choice"><b>{k}.</b> {html.escape(_tr(trans, item["choices"][k], f"100qa:c:{bid}:{k}"))}</div>'
            for k in LETTERS
        )
        next_link = (
            f'<a href="#card-{idx + 1}">跳到下一题 #{idx + 1} &rarr;</a>'
            if idx < n
            else "<span>已是最后一题</span>"
        )
        cards.append(
            f"""
        <div class="card" id="card-{idx}" data-bid="{html.escape(bid)}">
          <div class="meta">
            <span><span class="num">#{idx} / {n}</span> &nbsp;|&nbsp; <b>{html.escape(bid)}</b>{proj_pill}</span>
            <span>领域: {html.escape(item['domain'])} &nbsp;|&nbsp; 跨度: {html.escape(item['horizon_bucket'])}</span>
          </div>
          <details open>
            <summary style="cursor:pointer;font-weight:600;color:#334155;font-size:13px;">历史会话对话中文译文（与左侧英文主网页逐条一一对应）</summary>
            {sess_html}
          </details>
          <div class="q-box"><b>问题 Q：</b>{html.escape(q_zh)}</div>
          <div class="choices">{choices_html}</div>
          <div class="card-foot">
            <a href="#top">&uarr; 返回顶部</a>
            {next_link}
          </div>
        </div>
            """
        )

    guide = f"""
    <details class="guide-box" open>
      <summary>📖 {n}-QA 两阶段盲答与核验填写指南（点此可折叠/展开；本手册采用盲化题号与独立乱序选项，不含任何参考答案与任务标签）</summary>
      <h4>一、分屏使用与准备工作</h4>
      <ol>
        <li><b>左右分屏最高效</b>：用电脑的 <b>Chrome</b> 或 <b>Edge</b> 浏览器同时打开两个文件——<b>左半屏</b>放第一阶段盲答网页 <code>human_validation_100qa_v21.html</code>，<b>右半屏</b>放本中文对照手册 <code>companion_zh_100qa_v21.html</code>。每道题的盲化编号 <code>QA-001 ~ QA-{n:03d}</code>、项目标签与独立乱序后的选项 <code>A/B/C/D</code> 与主网页 <b>100% 一一对应</b>（批次指纹 <code>{sha_short}</code>）。</li>
        <li><b>第一时间填好左上角「标注员 ID」</b>：在主网页深蓝色顶部栏填上分配给你的 ID（如 <code>ann1_你的拼音</code> / <code>ann2_你的拼音</code>），<b>全程不要改名</b>（不同 ID 的本地缓存完全隔离；如浏览器存储失败顶部会弹出红色提示，请随时导出备份）。</li>
        <li><b>点击任意照片全屏放大</b>：主网页里所有图片默认是缩略图，<b>鼠标左键点照片就能高清放大</b>，再点一下或按 <code>ESC</code> 退出。拿不准细节时一定要放大看！</li>
        <li><b>独立盲答、答错绝不重来</b>：严禁和其他标注员讨论答案；进入第二阶段后如果发现盲答选错了<b>完全正常</b>，请勿重做——我们需要真实的人类盲答准确率！</li>
      </ol>
      <h4>二、两阶段分离式操作流程（先盲答并提交留档，再核验，零答案泄露）</h4>
      <ol>
        <li><b>第一阶段（盲答文件 <code>human_validation_100qa_v21.html</code>）</b>：该页面采用盲化题号与独立乱序选项，<b>完全不含参考答案或任务标签</b>。结合本手册读完对话并放大看完所有照片，选出 <code>A / B / C / D</code>，点击 <b>「🔒 锁定本题盲答」</b>（或全部选完后点顶部「一键锁定全部已选」）。全部锁定后点击右上角 <b>「导出 Stage-1 盲答 JSON」</b>（保存为 <code>&lt;ID&gt;_&lt;hash&gt;_v21_100qa_stage1_blind.json</code>）并先留档保存。
          <div class="warn">⚠️ <b>条件说明（何时选“无法看出/被遮挡”）</b>：<b>只有当你放大查看全部照片后，仍无法在画面中确定所问细节时</b>，若 <code>A–D</code> 中已包含相应拒答表述（如“在上传的照片中不可见或被遮挡 / Not visible or occluded...”），请选择该对应字母；若照片画面可以明确看出答案，请正常选择照片支持的选项。最底部的灰色「均不适用」仅在 <code>A–D</code> 四个选项全部不成立时才选。</div>
          <div class="warn">⚠️ <b>图文冲突原则</b>：个别对话里口头提及的细节可能与原始照片不符，<b>请始终以实际照片画面为准</b>。</div>
        </li>
        <li><b>第二阶段（审核文件 <code>human_validation_100qa_v21_stage2_audit.html</code>）</b>：完成第一阶段并留档盲答 JSON 后，打开第二阶段审核网页，点击顶部 <b>「📥 导入 Stage-1 盲答 JSON」</b>。网页会自动永久锁定你的盲答（严禁揭晓答案后替换盲答）并展示官方参考答案，随后请对照照片<b>逐条勾选 3 行「是 Yes」或「否 No」</b>（每行必点）：
          <ul>
            <li><b>1. 视觉不可替代性（⚠️ 注意方向）</b>：问的是“<b>是不是必须看图才能答出来？</b>”
              <br/>→ 只看文字答不出、<b>必须看图才能确定</b> = 选 <b>是 Yes</b> ✅；光看文字就能猜出来 = 选 <b>否 No</b> ❌。</li>
            <li><b>2. 金标清晰无歧义</b>：放大照片后，官方答案唯一正确且有充分画面依据 = 选 <b>是 Yes</b> ✅（若题目属于照片确实看不出而拒答，确认确实看不出也选 <b>是 Yes</b> ✅）；觉得图糊/有歧义/标错了 = 选 <b>否 No</b> ❌（请在备注栏写一句中文原因）。</li>
            <li><b>3. 题目自然合理</b>：题干与四个选项逻辑自洽、表述流畅、无明显硬伤 = 选 <b>是 Yes</b> ✅；否则 <b>否 No</b> ❌。</li>
          </ul>
        </li>
      </ol>
      <h4>三、中途暂停与交卷</h4>
      <div class="ok-tip">✅ 两个阶段均支持本机自动保存及随时「导出 JSON / 导入续填」。全部完成第二阶段审核（顶部显示 <b>已完成审核: {n} / {n}</b>）后，点击 <b>「📤 导出最终审核 JSON」</b>，把第一阶段盲答文件 <code>*_stage1_blind.json</code> 和第二阶段最终文件 <code>*_v21_100qa_ratings.json</code> 一并发回即可！</div>
    </details>
    """

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>CausalVisMem v2.1 — {n}-QA 独立非反事实配套中文对照手册（盲化零泄露）</title>
<style>{CSS}</style>
</head>
<body id="top" data-assignment-sha256="{blind_pack['assignment_sha256']}">
  <div class="topbar">
    <div><b>📘 {n}-QA 独立非反事实配套中文对照手册</b>（配合 <code>human_validation_100qa_v21.html</code> 分屏使用｜盲化零泄露｜批次 <code>{sha_short}</code>）</div>
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
      跳到第 <input id="jump_num" type="number" min="1" max="{n}" value="1" /> 题
      <button onclick="jumpToCard()">跳转</button>
      <input id="search_kw" type="text" placeholder="搜索题号/项目/关键词..." oninput="filterCards()" />
      <button class="sec" id="dlg_btn" onclick="toggleAllDialogues()">折叠全部对话</button>
    </div>
  </div>
  {guide}
  {"".join(cards)}
  {COMMON_JS}
</body>
</html>
"""


def build_cf_companion(blind_pack: Dict[str, Any], trans: Dict[str, str]) -> str:
    items = blind_pack["items"]
    sha_short = blind_pack["assignment_sha256"][:12]
    n = len(items)
    n_sw = sum(1 for it in items if it["intervention_type"] == "image_swap")
    n_fl = sum(1 for it in items if it["intervention_type"] == "feedback_flip")
    cards = []
    for idx, item in enumerate(items, 1):
        bid = item["blind_id"]
        itype = item["intervention_type"]
        cf_view = item["cf_view"]
        proj = item.get("project_name", "")
        proj_pill = f'<span class="proj-pill">{html.escape(proj)}</span>' if proj else ""
        ev_sessions = item["evidence_sessions_data"]
        label_map, _, _ = _build_neutral_frame_labels(ev_sessions)
        sess_html = _render_sessions_zh(ev_sessions, label_map, trans, f"cf:{bid}")

        if itype == "feedback_flip":
            itype_zh = "feedback_flip（用户改口/偏好翻转）"
            flipped_html = _render_flipped_sessions_zh(cf_view["flipped_sessions_data"], label_map, trans, f"cf:{bid}")
            cf_panel = (
                f'<div class="cf-panel"><b>【反事实干预：用户历史反馈翻转 (feedback_flip)】</b><br/>'
                f'所有照片完全不变！请对照下方<b>翻转后完整对话中文译文</b>（橙色高亮为改口处）与左侧英文主网页作答：<br/>'
                f'（左栏 A 按上方<b>原证据对话</b>作答；右栏 B 按下方<b>翻转后对话</b>作答）{flipped_html}</div>'
            )
        else:
            itype_zh = "image_swap（单帧图片替换）"
            orig_lbl = label_map.get(cf_view.get("original_image_rel") or "", f"Session {cf_view.get('target_session_id', '?')} Photo")
            cf_panel = (
                f'<div class="cf-panel"><b>【反事实干预：单帧图片替换 (image_swap)】</b><br/>'
                f'请直接看左侧主网页：仅将上方<b>红色虚线框</b>标出的 <b>「{html.escape(orig_lbl)}」</b> 替换为下方<b>橙色框</b>里的新照片；'
                f'其他照片、历史对话文字与问题完全不变！<br/>'
                f'（左栏 A 按<b>红框原图</b>作答；右栏 B 想象把红框换成<b>橙框新图</b>后作答）</div>'
            )

        q_zh = _tr(trans, item["question"], f"cf:q:{bid}")
        choices_html = "".join(
            f'<div class="choice"><b>{k}.</b> {html.escape(_tr(trans, item["choices"][k], f"cf:c:{bid}:{k}"))}</div>'
            for k in LETTERS
        )
        next_link = (
            f'<a href="#card-{idx + 1}">跳到下一对 #{idx + 1} &rarr;</a>'
            if idx < n
            else "<span>已是最后一对</span>"
        )
        cards.append(
            f"""
        <div class="card" id="card-{idx}" data-bid="{html.escape(bid)}">
          <div class="meta">
            <span><span class="num">#{idx} / {n}</span> &nbsp;|&nbsp; <b>{html.escape(bid)}</b>{proj_pill}</span>
            <span>干预类型: <b>{itype_zh}</b> &nbsp;|&nbsp; 领域: {html.escape(item['domain'])}</span>
          </div>
          <details open>
            <summary style="cursor:pointer;font-weight:600;color:#334155;font-size:13px;">原证据会话对话中文译文（与左侧英文主网页逐条一一对应）</summary>
            {sess_html}
          </details>
          {cf_panel}
          <div class="q-box"><b>问题 Q：</b>{html.escape(q_zh)}</div>
          <div class="choices">{choices_html}</div>
          <div class="card-foot">
            <a href="#top">&uarr; 返回顶部</a>
            {next_link}
          </div>
        </div>
            """
        )

    guide = f"""
    <details class="guide-box" open>
      <summary>📖 {n}-CF 反事实组两阶段盲答与核验指南（点此可折叠/展开；本手册采用盲化编号与独立乱序选项，不含任何参考答案与任务标签）</summary>
      <h4>一、分屏使用与准备工作</h4>
      <ol>
        <li><b>左右分屏最高效</b>：用电脑的 <b>Chrome</b> 或 <b>Edge</b> 浏览器同时打开两个文件——<b>左半屏</b>放第一阶段盲答网页 <code>human_validation_cf_v21.html</code>，<b>右半屏</b>放本中文对照手册 <code>companion_zh_cf_v21.html</code>。每对题的盲化编号 <code>CF-001 ~ CF-{n:03d}</code>（{n_sw} 对单帧换图 + {n_fl} 对偏好翻转）、项目标签与独立乱序后的选项 <code>A/B/C/D</code> 与主网页 <b>100% 一一对应</b>（批次指纹 <code>{sha_short}</code>）。</li>
        <li><b>第一时间填好左上角「标注员 ID」</b>：在主网页深蓝色顶部栏填上分配给你的 ID（如 <code>cf1_你的拼音</code> / <code>cf2_你的拼音</code>），<b>全程不要改名</b>（不同 ID 的本地缓存完全隔离）。</li>
        <li><b>点击任意照片全屏放大</b>：主网页里所有图片默认是缩略图，<b>鼠标左键点照片就能高清放大</b>，再点一下或按 <code>ESC</code> 退出。</li>
        <li><b>独立盲答、答错绝不重来</b>：严禁和其他标注员讨论答案；进入第二阶段后如果发现盲答选错了<b>完全正常</b>，请勿重做！</li>
      </ol>
      <h4>二、先认清两种反事实干预（每对题对同一个问题答两次：左栏=原场景，右栏=干预后场景）</h4>
      <ul>
        <li><b>类型 ①：<code>image_swap</code>（单帧图片替换，共 {n_sw} 对）</b>——对话文字和问题完全不变！主网页上方照片里有一张被<b>红色虚线框</b>标成 <code>【将被替换的原图】</code>，下方橙色框里放着一张 <code>替换后新照片</code>。
          <br/>→ <b>左栏 A（原场景盲答）</b>：看<b>红框原图</b>（及其他原图和对话）选答案。
          <br/>→ <b>右栏 B（反事实盲答）</b>：想象把<b>红框那张换成橙框新图</b>，再选一次答案。</li>
        <li><b>类型 ②：<code>feedback_flip</code>（用户改口/偏好翻转，共 {n_fl} 对）</b>——<b>所有照片完全不变！</b>（注意带<b>蓝色粗框</b>的是“当前新拍的未见查询照片”）
          <br/>→ <b>左栏 A（原场景盲答）</b>：看上方<b>原证据会话对话</b> + 照片选答案。
          <br/>→ <b>右栏 B（反事实盲答）</b>：看下方橙色框里的<b>翻转后完整对话</b>（橙色高亮是用户改口的地方）+ 同样的照片选答案。</li>
      </ul>
      <h4>三、两阶段分离式操作流程（先盲答并提交留档，再核验，零答案泄露）</h4>
      <ol>
        <li><b>第一阶段（盲答文件 <code>human_validation_cf_v21.html</code>）</b>：该页面采用盲化编号与独立乱序选项，<b>完全不含参考答案或任务标签</b>。分别选好 <b>左栏 A（原场景）</b> 和 <b>右栏 B（反事实场景）</b> 的字母，点击 <b>「🔒 锁定本对成对盲答」</b>（或全部选完后点顶部「一键锁定全部已选」）。全部锁定后点击右上角 <b>「导出 Stage-1 盲答 JSON」</b>（保存为 <code>&lt;ID&gt;_&lt;hash&gt;_v21_cf_stage1_blind.json</code>）并先留档保存。
          <div class="warn">⚠️ <b>条件说明</b>：只有在放大查看全部照片后确实无法判断时，若 A–D 中已包含拒答表述才选该字母；最底部的灰色「均不适用」仅当 A–D 四个选项全部不成立时才选。</div>
        </li>
        <li><b>第二阶段（审核文件 <code>human_validation_cf_v21_stage2_audit.html</code>）</b>：完成第一阶段并留档盲答 JSON 后，打开第二阶段审核网页并点击顶部 <b>「📥 导入 Stage-1 盲答 JSON」</b>。对照官方翻转参考答案 <code>Orig GT → CF GT</code> 与放大照片，<b>逐条勾选 4 行「是 Yes」或「否 No」</b>（每行必点）：
          <ul>
            <li><b>1. 视觉不可替代性（⚠️ 注意方向）</b>：只看对话文字答不出、<b>必须看图才能判断</b> = 选 <b>是 Yes</b> ✅；光看文字就能猜出 = 选 <b>否 No</b> ❌。</li>
            <li><b>2. 原场景金标准确无歧义</b>：原图和原对话确实唯一支持 <code>Orig GT</code> = 选 <b>是 Yes</b> ✅；否则 <b>否 No</b> ❌。</li>
            <li><b>3. 题目自然合理</b>：题干与四个选项表述流畅、逻辑自洽、无明显硬伤 = 选 <b>是 Yes</b> ✅；否则 <b>否 No</b> ❌。</li>
            <li><b>4. 反事实翻转严格有效</b>：换图或改口之后，答案确实应当变成 <code>CF GT</code>，且与剩余未改动的图文没有自相矛盾 = 选 <b>是 Yes</b> ✅；如果觉得换完还是旧答案或有冲突 = 选 <b>否 No</b> ❌（请在备注栏写一句中文原因）。</li>
          </ul>
        </li>
      </ol>
      <h4>四、中途暂停与交卷</h4>
      <div class="ok-tip">✅ 两个阶段均支持自动保存与导出/导入续填。全部完成第二阶段审核（顶部显示 <b>已完成审核: {n} / {n}</b>）后，点击 <b>「📤 导出最终审核 JSON」</b>，把第一阶段盲答文件 <code>*_stage1_blind.json</code> 和第二阶段最终文件 <code>*_v21_cf_ratings.json</code> 一并发回即可！</div>
    </details>
    """

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>CausalVisMem v2.1 — {n}-CF 全量独立反事实配套中文对照手册（盲化零泄露）</title>
<style>{CSS}</style>
</head>
<body id="top" data-assignment-sha256="{blind_pack['assignment_sha256']}">
  <div class="topbar">
    <div><b>📙 {n}-CF 全量独立反事实配套中文对照手册</b>（配合 <code>human_validation_cf_v21.html</code> 分屏使用｜盲化零泄露｜批次 <code>{sha_short}</code>）</div>
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
      跳到第 <input id="jump_num" type="number" min="1" max="{n}" value="1" /> 对
      <button onclick="jumpToCard()">跳转</button>
      <input id="search_kw" type="text" placeholder="搜索题号/项目/关键词..." oninput="filterCards()" />
      <button class="sec" id="dlg_btn" onclick="toggleAllDialogues()">折叠全部对话</button>
    </div>
  </div>
  {guide}
  {"".join(cards)}
  {COMMON_JS}
</body>
</html>
"""


def audit_companion_html(html_text: str, blind_pack: Dict[str, Any], label: str) -> None:
    """Strict zero-leak, opaque-ID, & 1:1 structural integrity audit on generated companion HTML."""
    items = blind_pack["items"]
    # 1. Exact assignment fingerprint, card count, and opaque blind_id order
    assert f'data-assignment-sha256="{blind_pack["assignment_sha256"]}"' in html_text, f"[{label}] Missing assignment_sha256!"
    found_bids = re.findall(r'<div class="card" id="card-\d+"[^>]*data-bid="([^"]+)"', html_text)
    expected_bids = [it["blind_id"] for it in items]
    assert found_bids == expected_bids, f"[{label}] Card order/count mismatch: {len(found_bids)} vs {len(expected_bids)}"

    # 2. Zero forbidden internal filename, canonical ID, task-token, gold, subtask, or dried-flower mistranslation leaks!
    forbidden_patterns = [
        r"step\d{2}_",
        r"early_incomplete",
        r"target_complete",
        r"mid_progress",
        r"_probe\.jpg",
        r"\.jpg",
        r"correct_choice",
        r"gold_answer",
        r"loftus_verbal_misinformation",
        r"unanswerable_ocr",
        r"unanswerable_occluded",
        r"visual_unanswerable_abstention",
        r"data-g=",
        r"data-gold=",
        r"data-go=",
        r"data-gc=",
        r"data-qid=",
        r"data-pid=",
        r"_cmcabs_",
        r"_ver_\d",
        r"_dvu_\d",
        r"_esb_\d",
        r"_evicf_\d",
        r"_cf_swap_",
        r"_cf_flip_",
        r"crafts_daily_0\d",
        r"culinary_0\d",
        r"repair_assembly_0\d",
        r"FRAME_1",
        r"干花",
        r"任务:",
    ]
    for pat in forbidden_patterns:
        hits = re.findall(pat, html_text, flags=re.I)
        assert not hits, f"[{label}] FORBIDDEN LEAK matched {pat!r}: {hits[:5]}"

    # 3. Exactly 4 choices A/B/C/D per card and Chinese text present
    cards = html_text.split('<div class="card" ')[1:]
    assert len(cards) == len(items)
    for i, c in enumerate(cards, 1):
        letters = re.findall(r'<div class="choice"><b>([A-D])\.</b>', c)
        assert letters == ["A", "B", "C", "D"], f"[{label}] Card #{i} choice letters={letters}"
        qm = re.search(r'<div class="q-box"><b>问题 Q：</b>(.*?)</div>', c, re.S)
        assert qm and re.search(r"[\u4e00-\u9fff]", qm.group(1)), f"[{label}] Card #{i} question missing Chinese!"

    print(f"[PASS] {label}: {len(cards)} opaque cards verified (exact order, 4 choices A-D, 0 canonical-ID/filename/gold/subtask leaks)")


def main() -> None:
    trans = json.loads(TRANS_PATH.read_text(encoding="utf-8"))
    qa_pack = json.loads((HV_DIR / "human_validation_100qa_v21_pack.json").read_text(encoding="utf-8"))
    cf_pack = json.loads((HV_DIR / "human_validation_cf_v21_pack.json").read_text(encoding="utf-8"))

    # Cross-check canonical disjointness via coordinator keys if present
    kq_p = HV_DIR / "coordinator_key_100qa_v21.json"
    kc_p = HV_DIR / "coordinator_key_cf_v21.json"
    if kq_p.exists() and kc_p.exists():
        kq = json.loads(kq_p.read_text(encoding="utf-8"))
        kc = json.loads(kc_p.read_text(encoding="utf-8"))
        assert kq["assignment_sha256"] == qa_pack["assignment_sha256"], "100QA pack/key SHA mismatch!"
        assert kc["assignment_sha256"] == cf_pack["assignment_sha256"], "CF pack/key SHA mismatch!"
        qa_ids = {v["question_id"] for v in kq["items"].values()}
        cf_ids = {v["question_id"] for v in kc["items"].values()}
        assert len(qa_ids & cf_ids) == 0, f"Cross-file canonical overlap detected: {qa_ids & cf_ids}"

    html_qa = build_100qa_companion(qa_pack, trans)
    audit_companion_html(html_qa, qa_pack, "companion_zh_100qa_v21.html")
    (HV_DIR / "companion_zh_100qa_v21.html").write_text(html_qa, encoding="utf-8")

    html_cf = build_cf_companion(cf_pack, trans)
    audit_companion_html(html_cf, cf_pack, "companion_zh_cf_v21.html")
    (HV_DIR / "companion_zh_cf_v21.html").write_text(html_cf, encoding="utf-8")
    print(f"Wrote both opaque-ID zero-leak Chinese companions into {HV_DIR}")


if __name__ == "__main__":
    main()
