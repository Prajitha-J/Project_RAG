"""
understanding.py -- labels the entities in a user's message with the ROLE each plays, so that only entities
that select documents ever become filters.

An entity is something in the message that could narrow a search: a country, an institution, a date, a
number, a standard, a topic. The same word can play different roles -- a date can say when a document was
published, or when an event the document describes happened -- and only the first is a property of the
document. Treating both as a filter removes the right document from the search. This call decides the role;
code decides everything else (what the value resolves to, whether it was typed this turn or carried from
earlier, what becomes a filter).

The reply is constrained by a bounded JSON schema and the call goes through llm_gateway. There is no fallback: if the
call fails after its retries, turn_ledger.StageFailure("entity_labelling" / "entity_date_check") is raised and the
turn fails visibly.
"""
from __future__ import annotations

from ragcore.core import llm_gateway

ROLES = ("document_attribute", "content_detail", "subject", "document_reference")
FIELDS = ("country", "institution", "publication_year", "publication_month", "audit_type", "document_kind",
          "document_family", "language", "other")

SYSTEM = """You read the latest message a user sent to a search system over audit reports, audit standards and related
guidance. List the entities in that message that could be used to narrow a search, and say what ROLE each one plays.

Roles:
- document_attribute: the user is SELECTING DOCUMENTS by a property of the documents themselves -- who issued
  them (a country, an audit institution), when the document itself was issued or published, which kind of audit
  or kind of document it is, or which family of standards or guidance it belongs to. The wording ties the entity
  to the document, as in "published in", "issued by", "reports from", "documents of type".
- content_detail: a fact, date, number, name or event that belongs to what a document SAYS or describes -- when
  something happened, an audit period or fiscal year under examination, an amount or a count, the name of a
  programme, agency, place or event the document discusses. These belong to the question's content; they are
  never a way of selecting documents. A date is a document_attribute only when the wording ties it to when the
  document itself was published or issued -- including a year used as a label for the document ("the <year>
  report", "<year> report by ..."). A date that says when something happened, was measured, was reported by
  someone, or was true is a content_detail, even when the sentence also contains a word like "reported".
- subject: the topic or activity the question is about.
- document_reference: ONE specific document, standard or numbered pronouncement the user points at by its title,
  name or number. An institution named as the author or issuer of a report is a document_attribute (institution),
  not a document_reference; a reference identifies a single document, not a set of documents.

Rules:
- List only entities that appear in the latest message itself. Something that appears only in the earlier
  conversation is not an entity of this message.
- "text" is the entity exactly as written in the latest message.
- For a document_attribute, "field" says which property: country, institution, publication_year,
  publication_month, audit_type (financial, compliance or performance -- a subject is not an audit type),
  document_kind, document_family, language. For any other role, field is "other".
- "value" is the entity in plain form (a year as digits, a country by its usual name, an institution by its usual name).
- A group of countries (a continent, a region or a bloc of states) that says who issued the documents is a
  document_attribute with field country, its value the group as the user names it. The audit institutions of such
  a group are selected by their countries: that phrase is a country, not one institution.
- If it is unclear whether an entity selects documents or describes content, choose content_detail.
- Reply with compact JSON: no blank lines and no extra whitespace."""

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"entities": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "properties": {"text": {"type": "string", "maxLength": 120}, "role": {"type": "string", "enum": list(ROLES)},
                       "field": {"type": "string", "enum": list(FIELDS)}, "value": {"type": "string", "maxLength": 120}},
        "required": ["text", "role", "field", "value"]}, "maxItems": 12}},
    "required": ["entities"],
}


def _squash(t) -> str:
    return " ".join(str(t or "").split()).lower()


CONFIRM_SYSTEM = """You are given a user's message and one date phrase from it. Decide what the message uses the date
phrase for.
- "document": the date restricts WHICH DOCUMENTS are wanted -- documents published, issued or released in, during,
  since, before or after that time -- or it is a year used as a name for the report that is meant.
- "content": the date locates something that a document describes or measures -- when an event happened, a period
  a figure or finding covers, when something was reported by someone, or when something was true. It is part of
  what the question asks about, not a way of choosing documents.
Answer for this one date phrase only, from the wording around it."""
CONFIRM_SCHEMA = {"type": "object", "additionalProperties": False,
                  "properties": {"used_for": {"type": "string", "enum": ["document", "content"]}}, "required": ["used_for"]}


def _confirm_publication_date(typed_query: str, date_text: str) -> bool:
    """One narrow question about one date: is it used to identify the document, or is it part of the content?"""
    at = typed_query.lower().find(date_text.lower())
    around = typed_query[max(0, at - 70): at + len(date_text) + 40].strip() if at >= 0 else typed_query
    got = llm_gateway.call_json(
        "entity_date_check", CONFIRM_SYSTEM,
        f"Full message:\n{typed_query}\n\nDate phrase: {date_text}\nThe wording right around it: ...{around}...",
        CONFIRM_SCHEMA, max_tokens=30)
    return got["used_for"] == "document"


def label_entities(typed_query: str, history_block: str = "") -> list[dict]:
    """The entities of `typed_query`, each {text, role, field, value}. Entities whose text is not actually in the
    typed message are discarded (checked in code)."""
    user = (f"Earlier conversation (context only):\n{history_block}\n\n" if history_block else "") + f"Latest message:\n{typed_query}"
    entities = llm_gateway.call_json("entity_labelling", SYSTEM, user, SCHEMA, max_tokens=700)["entities"]
    typed = _squash(typed_query)
    entities = [e for e in entities if _squash(e["text"]) and _squash(e["text"]) in typed]
    for e in entities:  # a date only selects documents if the message really uses it to identify the document
        if e["role"] == "document_attribute" and e["field"] in ("publication_year", "publication_month") \
                and not _confirm_publication_date(typed_query, e["text"]):
            e["role"], e["field"] = "content_detail", "other"
            e["demoted"] = True
    return entities
