"""Local, evidence-linked extraction for English campus notices."""
import html
import os
from pathlib import Path
import re

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL = "deepset/roberta-base-squad2"
REVISION = "adc3b06f79f797d1c575d5479d6f5efe54a9e3b4"
QUESTIONS = {
    "Event title": "What is the name of the event or programme?",
    "Event date": "When does the event take place?",
    "Event location": "Where is the event held?",
    "Registration deadline": "What is the deadline to register or apply?",
    "Eligibility": "Who is eligible to participate?",
}
DEADLINE = re.compile(r"\b(deadline|closing date|cut.?off|closes?|no later than|(?:register|apply|submit|sign up|registration|applications?)[^.!?\n]{0,45}\b(?:before|by|until))\b", re.I)
DATE = re.compile(r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tomorrow)\b|\d[./-]\d", re.I)
ELIGIBLE = re.compile(r"\b(eligible|eligibility|open to|only|students?|members?|applicants?|staff|undergraduates?|postgraduates?|everyone|welcome)\b", re.I)
# Accept OCR joining the hall number to the adjacent words. Anchor to an
# audience label so a venue or a greeting alone cannot establish eligibility.
HALL_AUDIENCE = re.compile(
    r"^[ \t]*(?:for|open to|limited to|eligibility[ \t]*[:：])[ \t]*(?:all[ \t]+)?"
    r"hall[ \t]*(\d+)[ \t]*residents?(?:[ \t]+only)?[ \t]*[.!]?[ \t]*$", re.I | re.M)
VERB = r"(?:register|apply|sign up|submit|upload|bring|complete|fill (?:out|in)|attend|send|scan|provide|attach|email|pay|present|download|book|click|follow|visit|reserve|collect|choose|rank|prepare|show|read|return|ask|list|activate|RSVP)"
ACTION = re.compile(r"\b" + VERB + r"\b", re.I)


MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
CALENDAR_DATE = re.compile(r"\b(?:\d{1,2}\s+" + MONTH + r"|" + MONTH + r"\s+\d{1,2}|\d{4}-\d{2}-\d{2})\b", re.I)


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+|[\n•]+", text) if s.strip()]


def load_reader():
    source = os.getenv("NOTICE_MODEL_PATH") or str(Path(__file__).resolve().parent / "model")
    tok = AutoTokenizer.from_pretrained(source, revision=REVISION)
    model = AutoModelForQuestionAnswering.from_pretrained(source, revision=REVISION)
    model.eval()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    return tok, model


def answers(reader, text):
    """Compare each answer-span logit sum with CLS within its own context window."""
    tok, model = reader
    candidates = {}
    for label, question in QUESTIONS.items():
        encoded = tok(question, text, return_offsets_mapping=True, truncation="only_second",
                      max_length=384, stride=96, return_overflowing_tokens=True, padding=True,
                      return_tensors="pt")
        offsets = encoded.pop("offset_mapping")
        encoded.pop("overflow_to_sample_mapping")
        best = (-float("inf"), "", "")
        for i in range(len(offsets)):
            with torch.inference_mode():
                pred = model(**{k: v[i:i+1] for k, v in encoded.items()})
            starts, ends = pred.start_logits[0], pred.end_logits[0]
            null = float(starts[0] + ends[0])
            ids = [j for j, s in enumerate(encoded.sequence_ids(i)) if s == 1]
            for a in sorted(ids, key=lambda j: float(starts[j]), reverse=True)[:8]:
                for b in range(a, min(ids[-1]+1, a+40)):
                    score = float(starts[a] + ends[b]) - null
                    if score <= best[0]:
                        continue
                    x, y = int(offsets[i,a,0]), int(offsets[i,b,1])
                    left = max(text.rfind(c,0,x) for c in (". ", "! ", "? ", "\n")) + 1
                    right = re.search(r"[.!?](?=\s|$)|\n", text[y:])
                    stop = y + right.end() if right else len(text)
                    best = score, text[x:y].strip(), text[left:stop].strip()
        candidates[label] = best
    return candidates


ACTION_LABEL = re.compile(
    r"^(?:registration(?: instructions)?|how to (?:apply|register)|application(?: steps)?|required actions?)\s*[:：]\s*", re.I)
DIRECTIVE = re.compile(
    r"(?:^(?:(?:please|kindly)\s+)?|\b(?:please|kindly|must|need to|are required to|should)\s+)" + VERB + r"\b", re.I)
CONDITION = re.compile(r"\b(if|shortlisted|selected|successful|unless|only)\b", re.I)


def actions(text):
    found = []
    for evidence in sentences(text):
        line = evidence.strip(" \\	-*•")
        line = re.sub(r"^\d+[.)]\s+", "", line)
        label = ACTION_LABEL.match(line)
        if label:
            line = line[label.end():].strip().lstrip("📍👉• ").strip()
        if re.fullmatch(r"(?:apply|register|submit) by (?:" + CALENDAR_DATE.pattern + r")(?:,? 20\d{2})?[.!]?", line, re.I):
            continue
        if not ACTION.search(line):
            continue
        # Evaluate the instruction separately when an invitation precedes it.
        mixed = re.search(r"[,;]\s*((?:please|kindly)\s+" + VERB + r"\b.*)", line, re.I)
        if mixed and not CONDITION.search(line):
            line = mixed[1]
        if re.search(r"\b(?:not required|optional|do not|must not|don't|no need)\b", line, re.I):
            found.append((line, evidence, "Review"))
            continue
        directive = DIRECTIVE.search(line)
        if not directive and not (CONDITION.search(line) and re.search(r",\s*" + VERB + r"\b", line, re.I)):
            continue
        # A link to speaker biographies or further reading is not a registration step.
        if re.match(r"^(?:(?:please|kindly)\s+)?(?:click|visit|follow)\b", line, re.I):
            if not label and not re.search(r"\b(register|registration|apply|application|sign up|RSVP|by|before)\b", line, re.I):
                continue
        parts = [line] if CONDITION.search(line) else re.split(
            r"\s+(?:and|then)\s+(?=" + VERB + r"\b)", line, flags=re.I)
        for part in parts:
            if ACTION.search(part):
                found.append((part.strip(), evidence, "Source match"))
    return list(dict.fromkeys(found))


EVENT_KIND = re.compile(r"(workshop|seminar|lecture|concert|festival|competition|symposium|experiment|exhibition|webinar|screening|night|clinic|session|recruitment|programme|exchange|grant|study|lab)[!！.。]?$", re.I)
ORGANIZER = re.compile(r"(hall|university|department|society|association|office|committee|residents|堂)$", re.I)


def heading_candidate(text):
    """Find a short event heading and, for generic subtitles, its preceding topic."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for i, raw in enumerate(lines[:12]):
        line = raw.strip("+✦✧* ")
        if i < 2 and i + 1 < len(lines) and re.fullmatch(EVENT_KIND, lines[i+1]) and len(line) < 65:
            return line + " " + lines[i+1], raw + "\n" + lines[i+1]
        if len(line) > 90 or len(line.split()) > 12 or not EVENT_KIND.search(line):
            continue
        if re.match(r"(?:for|register|apply|attend|venue|where|location)\b", line, re.I):
            continue
        if re.fullmatch(r"(?:DIY\s*)?" + EVENT_KIND.pattern, line, re.I) and i:
            topic = lines[i-1]
            if topic.isupper() and len(topic) < 90 and not ORGANIZER.search(topic) and not topic.startswith("FOR "):
                return topic + " " + line, topic + "\n" + raw
        return line, raw
    return "", ""


CRITERIA_HEADER = re.compile(
    r"^(?:eligibility(?: (?:and|&) selection criteria| criteria| requirements)?|selection criteria|who can apply)[:：]?$", re.I)
SECTION_END = re.compile(
    r"^(?:(?:online )?application(?: form| process| procedures?| deadline)?|how to apply|"
    r"deadline|enquir(?:y|ies)|contact(?: us)?|important dates|benefits|award value)\b(?:$|[:：])", re.I)
LIST_ITEM = re.compile(r"^\s*(?:(\d+)[.)]|[-•*])\s+(.+)")
# Prefer explicit labels to a model span that may omit a time or pick a nearby deadline.
FIELD_LINES = {
    "Registration deadline": r"(?:(?:application|registration|submission) deadline\s*[:：]|applications? close(?:s)? on|(?:apply|register|submit) by)",
    "Event date": r"(?:when\s*[:：]|event date\s*[:：]|programme period\s*[:：]|scheduled for|join us on)",
    "Eligibility": r"(?:eligibility\s*[:：]|open to|this opportunity is for)",
}


def labelled_value(text, field):
    pattern = FIELD_LINES[field]
    for match in re.finditer(r"^[ \t]*" + pattern + r"[ \t]*(?:\n[ \t]*)?([^\n]+)", text, re.I | re.M):
        value = match[1].strip().rstrip(".")
        if field == "Eligibility" or DATE.search(value) or re.search(r"\b20\d{2}\b", value):
            return value, match[0].strip(), "Source match"
    return None


def eligibility_rows(text):
    """Keep the top-level criteria separate and attach enumerated options to their parent."""
    groups = []
    in_section = False
    nested = False
    parent_number = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not in_section:
            in_section = bool(CRITERIA_HEADER.fullmatch(line))
            continue
        if not line:
            continue
        if SECTION_END.match(line):
            break
        item = LIST_ITEM.match(line)
        if item:
            number = int(item[1]) if item[1] else 0
            if groups and groups[-1][-1].rstrip().endswith(":"):
                nested = True
            # A restarted list following "as follows:" belongs to that criterion.
            # Return to the parent sequence once its options end with a full stop.
            if nested and number == parent_number + 1 and groups[-1][-1].endswith("."):
                nested = False
            if not nested:
                groups.append([])
                parent_number = number
        elif groups and groups[-1][-1].endswith((".", ";")):
            groups.append([])
        if not groups:
            groups.append([])
        groups[-1].append(line)
    rows = []
    for group in groups:
        evidence = "\n".join(group)
        first = LIST_ITEM.match(group[0])
        value = " ".join([first[2] if first else group[0], *group[1:]])
        status = "Guidance" if re.match(r"(?:please )?(?:refer to|see|consult)\b", value, re.I) else "Source match"
        rows.append((value, evidence, status))
    return rows


def extract(reader, text):
    if not text.strip() or len(text) > 20000:
        raise ValueError("Use an English notice between 1 and 20,000 characters.")
    text = html.unescape(text).replace("**", "").replace("\u00a0", " ")
    out = {}
    for label, (score, answer, evidence) in answers(reader, text).items():
        status = "Source match" if score >= 2 else "Review"
        if score < -2:
            answer, evidence, status = "", "", "Not found"
        if label == "Event location":
            named = re.search(r"(?im)^[ \t]*(?:(?:event location|location|venue|where)[ \t]*[:：][ \t]*|(?:WHERE|VENUE|LOCATION)[ \t]+)([^\n]+)", text)
            if not named:
                # A wide gap may put a label and its value on consecutive OCR lines.
                named = re.search(r"(?im)^[ \t]*(?:where|venue|location)[ \t]*[:：]?[ \t]*\n"
                                  r"([^\n]*(?:\broom\b|hall\b|\btheatre\b|\blab\b|\bzoom\b)[^\n]*)$", text)
            room = re.search(r"(?im)^[^\n]{0,100}\b(?:laboratory|lab|hall|building)\s*,\s*room\s+[a-z0-9-]+[^\n]*", text)
            if named:
                answer = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", named[1].strip())
                evidence, status = named[0].strip(), "Source match"
            elif room and re.search(r"(?i)\b(?:location|venue)\b", text):
                answer = evidence = room[0].strip()
                status = "Review"
            elif not answer or not re.search(r"(?i)\b(location|venue|room|hall|building|theatre|lab|library|online|zoom|held at|held in|takes place at|takes place in)\b", evidence):
                answer, evidence, status = "", "", "Not found"
        if label == "Event title" and (
            DATE.search(answer) or
            not answer or ORGANIZER.search(answer) or
            re.fullmatch(r"(?:(?:HK|US|CA|AU)?\$|HKD|USD|£|€)\s*[\d,.]+", answer, re.I)
        ):
            candidate, evidence = heading_candidate(text)
            answer = candidate
            status = "Review" if answer else "Not found"
        if label == "Event title" and answer:
            year = re.search(re.escape(answer) + r" (\d{4}/\d{2,4})\b", evidence, re.I)
            if year:
                answer = year[0]
        if label == "Event date" and re.fullmatch(r"\s*\d{4}[/–-]\d{2,4}\s*", answer):
            answer, evidence, status = "", "", "Not found"
        if label == "Event date" and not answer:
            for line in sentences(text):
                date = CALENDAR_DATE.search(line)
                if date and not DEADLINE.search(line) and re.search(r"\b(takes place|held|scheduled|event date|starts)\b", line, re.I):
                    answer, evidence, status = date.group(), line, "Review"
                    break
        if label == "Registration deadline" and not DEADLINE.search(text):
            answer, evidence, status = "", "", "Not found"
        elif label == "Registration deadline" and not DEADLINE.search(evidence):
            answer, evidence, status = "", next((s for s in sentences(text) if DEADLINE.search(s)), ""), "Review"
        if label in FIELD_LINES:
            explicit = labelled_value(text, label)
            if explicit:
                answer, evidence, status = explicit
        if label in ("Registration deadline","Event date") and answer and not DATE.search(answer):
            status = "Review"
        if label == "Event date" and DEADLINE.search(evidence):
            status = "Review"
        if label == "Eligibility":
            listed = eligibility_rows(text)
            if listed:
                out[label] = listed
                continue
            audience = HALL_AUDIENCE.search(text)
            if audience:
                answer = f"Hall {audience[1]} residents"
                evidence, status = audience[0].strip(), "Source match"
            elif re.search(r"\b(?:quota|first.come|1st.come)\b", evidence, re.I) and not re.search(
                r"\b(?:residents?|students?|members?|applicants?)\b", evidence, re.I
            ):
                requirement = re.search(r"\bno (?:prior )?experience (?:needed|required)\b", text, re.I)
                if requirement:
                    answer = evidence = requirement[0]
                    status = "Source match"
                else:
                    answer, evidence, status = "", "", "Not found"
            elif answer and not ELIGIBLE.search(evidence):
                status = "Review"
        out[label] = [(answer, evidence, status)]
    out["Required actions"] = actions(text) or [("", "", "Not found")]
    return out
