"""홍보 자동화: 운영 데이터 → 이번 주 블로그 초안·카카오 소식·문의 경로 분석·광고 점검.

원칙
- 게시는 사람이 한다. 여기서는 초안과 점검까지만 만든다.
- 학생 이름은 어떤 글에도 나가지 않는다. 개별 사례는 홍보동의=Y 학생만, 학년으로만 쓴다.
- 같은 날 다시 돌려도 같은 결과가 나온다(주 번호로 돌림). 그래서 원장님이 고친 글이 뒤집히지 않는다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from .metrics import mean, student_stats
from .store import Data, Student

SLOT_LABEL = {"기록": "이번 달 기록", "사례": "성장 사례", "칼럼": "칼럼", "시즌": "시즌"}


@dataclass
class Post:
    slot: int
    day: date
    kind: str
    keyword: str
    title: str
    body: str
    hashtags: list[str]
    kakao: str
    facts: dict = field(default_factory=dict)
    topic: dict = field(default_factory=dict)


def week_of(today: date) -> tuple[date, int]:
    """(그 주 월요일, 연속 주 번호). 주 번호는 해가 바뀌어도 이어진다."""
    monday = today - timedelta(days=today.weekday())
    return monday, (monday - date(2024, 1, 1)).days // 7


def in_season(today: date, start: str, end: str) -> bool:
    md = (today.month, today.day)
    s = tuple(int(x) for x in start.split("-"))
    e = tuple(int(x) for x in end.split("-"))
    return s <= md <= e if s <= e else (md >= s or md <= e)


# ── 재료 ─────────────────────────────────────────────────────────────

def academy_facts(data: Data, today: date, cfg: dict, days: int = 30) -> dict:
    """학원 전체 숫자. 개인을 알아볼 수 없는 합계만."""
    start = today - timedelta(days=days)
    rd = [r for r in data.reading if start < r["date"] <= today]
    readers = {r["name"] for r in rd}
    milestones = 0
    marks = cfg["reading"]["milestone_books"]
    for s in data.active_students():
        books = sorted((r for r in data.reading if r["name"] == s.name and r["date"] <= today), key=lambda r: r["date"])
        milestones += sum(1 for n, r in enumerate(books, start=1) if n in marks and r["date"] > start)
    return {
        "days": days,
        "books": len(rd),
        "words": sum(r["words"] for r in rd),
        "avg_pct": mean(r["pct"] for r in rd),
        "per_reader": len(rd) / len(readers) if readers else 0.0,
        "readers": len(readers),
        "milestones": milestones,
    }


def story_candidates(data: Data, today: date, cfg: dict) -> list[dict]:
    rule = cfg["promo"]["stories"]
    out = []
    for s in data.active_students():
        if not s.promo_ok:
            continue
        st = student_stats(data, s, today, cfg)
        first, last = st["sr_first"], st["sr_last"]
        gain = (last["ge"] - first["ge"]) if first and last and first is not last else None
        if not ((gain is not None and gain >= rule["min_sr_gain"]) or st["cum_books"] >= rule["min_books"]):
            continue
        out.append({
            "student": s, "label": f"{s.grade} 학생" if s.grade else "한 학생",
            "months": max(1, (today - s.enrolled).days // 30) if s.enrolled else None,
            "sr_from": first["ge"] if gain is not None else None,
            "sr_to": last["ge"] if gain is not None else None,
            "gain": gain, "books": st["cum_books"], "words": st["cum_words"], "avg": st["avg_recent"],
        })
    return sorted(out, key=lambda c: c["student"].name)


def lead_sources(data: Data, today: date, days: int = 90) -> list[dict]:
    """최근 문의를 경로별로: 문의 → 진단 → 등록."""
    start = today - timedelta(days=days)
    rows: dict[str, dict] = {}
    for l in data.leads:
        if not (start < l["date"] <= today):
            continue
        src = l["source"] or "미기재"
        row = rows.setdefault(src, {"source": src, "leads": 0, "tested": 0, "enrolled": 0})
        row["leads"] += 1
        if l["status"] in {"진단완료", "등록"} or (l["test_date"] and l["test_date"] <= today):
            row["tested"] += 1
        if l["status"] == "등록":
            row["enrolled"] += 1
    return sorted(rows.values(), key=lambda r: (-r["enrolled"], -r["leads"], r["source"]))


# ── 글 만들기 ────────────────────────────────────────────────────────

def _fmt_facts(f: dict) -> list[str]:
    lines = [f"읽은 책 {f['books']:,}권", f"읽은 단어 {f['words']:,}개"]
    if f["avg_pct"] is not None:
        lines.append(f"책 내용 확인 퀴즈 평균 정답률 {f['avg_pct']:.0f}%")
    if f["per_reader"]:
        lines.append(f"한 아이당 평균 {f['per_reader']:.1f}권")
    if f["milestones"]:
        lines.append(f"누적 독서 목표를 넘은 아이 {f['milestones']}명")
    return lines


def _compose(intro: str, sections: list, box_title: str, box: list[str], brand: dict) -> str:
    parts = [intro, ""]
    for head, text in sections:
        parts += [f"■ {head}", text, ""]
    if box:
        parts += [f"[{box_title}]"] + [f"· {line}" for line in box] + [""]
    parts += [brand["cta"], "", brand["signature"], "", brand["footer"]]
    return "\n".join(parts).strip()


def _kakao(title: str, summary: str, brand: dict) -> str:
    return f"[{brand['short']}] {title}\n{summary}\n▶ 자세히 보기: {{블로그 링크}}"


def _tags(base: list[str], keyword: str, extra: list[str]) -> list[str]:
    seen, out = set(), []
    for t in [keyword.replace(" ", ""), *extra, *base]:
        t = t.replace(" ", "")
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out[:12]


def record_post(f: dict, keyword: str, brand: dict, tags: list[str], today: date) -> tuple[str, str, str]:
    title = f"[{keyword}] 리딩빌리지 아이들이 {f['days']}일 동안 읽은 책 {f['books']:,}권"
    intro = (
        f"지난 {f['days']}일 동안 리딩빌리지 아이들이 읽은 기록을 숫자로 정리했습니다. "
        "학원 안에서 무엇을 얼마나 하는지 그대로 보여 드리는 것이 리딩빌리지의 약속입니다."
    )
    sections = [
        ["숫자로 보는 한 달", "아이들은 매일 원서를 소리 내어 읽고, 책마다 만든 워크북과 퀴즈로 이해했는지 확인합니다. 아래 숫자는 그 기록을 합친 것입니다."],
        ["숫자보다 중요한 것", "많이 읽는 것보다 빠지지 않고 읽는 것이 먼저입니다. 정답률이 낮은 아이는 한 단계 편한 책으로 다지고, 꾸준히 잘 이해하는 아이는 다음 레벨로 올라갑니다."],
    ]
    body = _compose(intro, sections, f"리딩빌리지 최근 {f['days']}일", _fmt_facts(f), brand)
    summary = f"최근 {f['days']}일 동안 아이들이 읽은 책 {f['books']:,}권, 단어 {f['words']:,}개."
    return title, body, summary


def story_post(c: dict, keyword: str, brand: dict) -> tuple[str, str, str]:
    who = c["label"]
    if c["gain"] is not None:
        title = f"[{keyword}] {who}의 리딩 레벨 변화 {c['sr_from']:.1f} → {c['sr_to']:.1f}"
    else:
        title = f"[{keyword}] {who}의 원서 {c['books']}권"
    intro = f"오늘은 리딩빌리지에서 꾸준히 읽어 온 {who} 이야기를 부모님 동의를 받아 이름 없이 소개합니다."
    box = []
    if c["months"]:
        box.append(f"다닌 기간 약 {c['months']}개월")
    if c["gain"] is not None:
        box.append(f"리딩 레벨(SR) {c['sr_from']:.1f} → {c['sr_to']:.1f}")
    box.append(f"누적 원서 {c['books']}권 · 단어 {c['words']:,}개")
    if c["avg"] is not None:
        box.append(f"최근 5권 퀴즈 평균 {c['avg']:.0f}%")
    sections = [
        ["처음 왔을 때", "(원장님이 채울 부분: 처음 왔을 때 아이의 모습 한두 문장)"],
        ["무엇을 꾸준히 했나", "레벨에 맞는 시리즈를 순서대로 읽고, 매일 녹음 숙제를 보냈습니다. 어려워하는 시기에는 책을 한 단계 낮춰 다졌습니다."],
        ["지금의 모습", "(원장님이 채울 부분: 요즘 달라진 점 한두 문장)"],
    ]
    body = _compose(intro, sections, f"{who}의 기록", box, brand)
    summary = f"부모님 동의를 받아 이름 없이 소개하는 {who}의 독서 기록입니다."
    return title, body, summary


def topic_post(t: dict, keyword: str, brand: dict, facts: dict | None) -> tuple[str, str, str]:
    title = f"[{keyword}] {t['title']}"
    box = _fmt_facts(facts)[:3] if facts and facts["books"] else []
    body = _compose(t["intro"], t["sections"], f"리딩빌리지 최근 {facts['days']}일" if box else "", box, brand)
    return title, body, t["intro"]


def _pick(items: list[dict], start: int, avoid: set[str]) -> dict:
    """start부터 돌며 최근에 올리지 않은 주제를 고른다. 다 올렸으면 start 것을 쓴다."""
    for i in range(len(items)):
        t = items[(start + i) % len(items)]
        if t["title"] not in avoid:
            return t
    return items[start % len(items)]


def recently_posted(data: Data, today: date, days: int) -> set[str]:
    """홍보기록 시트에 최근 올린 글 제목들(검색어 꼬리표를 뗀 것)."""
    return {
        r["title"].split("] ", 1)[-1].strip()
        for r in data.posts if 0 <= (today - r["date"]).days <= days
    }


def weekly_plan(data: Data, today: date, cfg: dict, overrides: dict | None = None) -> list[Post]:
    p = cfg["promo"]
    brand, seo = p["brand"], p["seo"]
    monday, week = week_of(today)
    days = [monday + timedelta(days=d) for d in p["plan"]["post_days"]]
    facts = academy_facts(data, today, cfg)
    stories = story_candidates(data, today, cfg)
    seasons = [s for s in p.get("seasons", []) if in_season(today, s["start"], s["end"])]
    topics = p["topics"]
    keywords = seo["keywords"]

    # 시즌 글은 격주로만 — 같은 주제를 매주 올리면 비슷한 글로 묶여 검색에서 밀린다.
    enough = facts["books"] >= p["plan"].get("min_books_for_record", 20)
    first = "사례" if stories and week % 2 == 0 else ("기록" if enough else "칼럼")
    kinds = [first, "칼럼", "시즌" if seasons and week % 2 == 1 else "칼럼"]
    avoid = recently_posted(data, today, p["plan"].get("repeat_after_days", 120))
    posts, t_index = [], week * 2
    for slot, (day, kind) in enumerate(zip(days, kinds), start=1):
        keyword = keywords[(week * len(days) + slot - 1) % len(keywords)]
        if kind == "사례":
            c = stories[(week // 2) % len(stories)]
            title, body, summary = story_post(c, keyword, brand)
            post = Post(slot, day, kind, keyword, title, body, [], "", {k: v for k, v in c.items() if k != "student"})
        elif kind == "기록":
            title, body, summary = record_post(facts, keyword, brand, [], today)
            post = Post(slot, day, kind, keyword, title, body, [], "", dict(facts))
        elif kind == "시즌":
            season = seasons[(week // 2) % len(seasons)]
            variants = [season, *season.get("variants", [])]
            t = {**season, **_pick(variants, week // 2 // len(seasons), avoid)}
            title, body, summary = topic_post(t, keyword, brand, None)
            post = Post(slot, day, kind, keyword, title, body, [], "", topic=t)
        else:
            t = _pick(topics, t_index, avoid)
            avoid = avoid | {t["title"]}
            t_index += 1
            title, body, summary = topic_post(t, keyword, brand, facts)
            post = Post(slot, day, kind, keyword, title, body, [], "", dict(facts), topic=t)
        post.hashtags = _tags(seo["hashtags"], keyword, post.topic.get("tags", []))
        post.kakao = _kakao(post.title.split("] ", 1)[-1], summary, brand)
        over = (overrides or {}).get(str(slot))
        if over:
            post.title = over.get("title", post.title)
            post.body = over.get("body", post.body)
            post.kakao = over.get("kakao", post.kakao)
        posts.append(post)
    return posts


# ── 광고 점검 ────────────────────────────────────────────────────────

AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(만\s*)?원")


def check(texts: list[tuple[str, str]], cfg: dict, names: list[str]) -> list[str]:
    """과대광고 단어, 게시 금액과 다른 금액, 학생 이름 노출을 찾는다."""
    c = cfg["promo"]["compliance"]
    allowed = set(c.get("allowed_amounts", []))
    warnings = []
    for label, text in texts:
        for word in c["banned"]:
            if word in text:
                warnings.append(f"{label}: 과대광고 소지 표현 '{word}'")
        for num, man in AMOUNT.findall(text):
            value = float(num.replace(",", "")) * (10000 if man else 1)
            if int(value) not in allowed:
                warnings.append(f"{label}: 게시 교습비 목록에 없는 금액 '{num}{'만' if man else ''}원' — 게시 금액과 같은지 확인")
        for name in names:
            if name and name in text:
                warnings.append(f"{label}: 학생 이름 '{name}'이 들어 있습니다")
    return warnings


def kit(data: Data, today: date, cfg: dict, tasks: list, overrides: dict | None = None) -> dict:
    posts = weekly_plan(data, today, cfg, overrides)
    moments = [t for t in tasks if t.rule == "M1"]
    texts = [(f"{p.slot}번 글", f"{p.title}\n{p.body}\n{p.kakao}") for p in posts]
    names = list(data.students)
    sources = lead_sources(data, today)
    missing = next((r["leads"] for r in sources if r["source"] == "미기재"), 0)
    recent = [r for r in data.posts if 0 <= (today - r["date"]).days <= 30]
    return {
        "posts": posts,
        "recent_posts": len(recent),
        "moments": moments,
        "sources": sources,
        "missing_source": missing,
        "warnings": check(texts, cfg, names),
        "facts": academy_facts(data, today, cfg),
    }


def material(k: dict) -> list[dict]:
    """/toms-promo 스킬이 읽는 재료. 학생 이름은 넣지 않는다."""
    out = []
    for p in k["posts"]:
        out.append({
            "slot": p.slot, "date": p.day.isoformat(), "kind": p.kind, "keyword": p.keyword,
            "title": p.title, "draft": p.body, "hashtags": p.hashtags, "kakao": p.kakao,
            "facts": {key: (round(v, 1) if isinstance(v, float) else v) for key, v in p.facts.items()},
        })
    return out
