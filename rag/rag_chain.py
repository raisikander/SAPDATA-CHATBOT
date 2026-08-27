import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retrieval.retriever import (
    get_folder_inventory,
    build_inventory_context,
    get_relevant_metadata,
    get_relevant_documents,
    build_metadata_context,
    get_source_information,
    get_metadata_sources,
)

from memory.session_memory import (
    get_session,
    format_chat_history,
    save_message,
)


# ==================================================
# SETTINGS
# ==================================================

HISTORY_LIMIT = 8
MAX_HISTORY_CHARS = 4500

# Strong retriever top-k
CONTENT_TOP_K = 5

# Prompt/context safety
MAX_METADATA_CONTEXT_CHARS = 6000
MAX_INVENTORY_CONTEXT_CHARS = 6000
MAX_CONTENT_CONTEXT_CHARS = 18000

# Maximum merged content from one section
MAX_SECTION_CONTEXT_CHARS = 5000


# ==================================================
# ENVIRONMENT
# ==================================================

load_dotenv()


# ==================================================
# LLM
# ==================================================

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model=os.getenv(
        "MODEL_NAME",
        "openai/gpt-oss-120b",
    ),
    temperature=0.1,
)


# ==================================================
# REQUEST ROUTER
# ==================================================

router_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are the request router for an SAP document assistant.

Return EXACTLY one value:

conversation
document
out_of_scope


CONVERSATION

Use conversation when the user asks about the
CURRENT chat/session itself.

Examples:

- What was my last query?
- What did I ask before?
- Tell me your previous answer.
- Summarize our conversation.
- Meri last query kya thi?


DOCUMENT

Use document for ANY request related to:

- selected SAP module
- folders
- subfolders
- files
- number of files
- file names
- file types
- document information
- structured fields
- document headings
- sections
- tables
- rows
- cells
- processes
- requirements
- project information
- company information
- manager information
- technical information
- functional information
- configuration
- workflows
- any information stored inside documents

Informational questions about a document/SAP topic are DOCUMENT
questions, including common forms such as:
- What is X?
- What are X?
- Explain X.
- Tell me about X.
- Describe X.
- What does X mean?
- Give me information about X.

If the question appears to ask for information that could be contained
in the selected SAP documents, classify it as document even when the
question does not explicitly contain words such as "document", "file",
"section", or "module".

The document may contain ANY custom field name.
Never assume a fixed metadata schema.

Greetings and simple small talk such as:

hello
hi
hey
salam
good morning
good afternoon
good evening
how are you

should return:

conversation


OUT_OF_SCOPE

Use out_of_scope only when the request is clearly
unrelated to SAP documents and unrelated to the
current conversation.

Return only one value.
"""
        ),
        (
            "human",
            "{question}",
        ),
    ]
)


router_chain = (
    router_prompt
    | llm
    | StrOutputParser()
)


# ==================================================
# FOLLOW-UP QUESTION RESOLVER
# ==================================================

contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Rewrite the current SAP document follow-up question
into a standalone question.

Use ONLY the supplied CURRENT SESSION conversation.

Resolve references such as:

it
its
this
that
this file
that file
this document
that document
same file
same document
iska
iski
uska
uski
is file ka
us file ka
wo document

Rules:

1. Do NOT answer the question.

2. Do NOT invent file names.

3. Do NOT invent headings.

4. Do NOT invent SAP/document information.

5. Preserve exactly what the user wants.

6. If the question is already standalone,
   return it unchanged.

7. Return only the standalone question.
"""
        ),
        (
            "human",
            """
Recent Conversation:

{chat_history}


Current Question:

{question}
"""
        ),
    ]
)


contextualize_chain = (
    contextualize_prompt
    | llm
    | StrOutputParser()
)


# ==================================================
# CONVERSATION MEMORY
# ==================================================

conversation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are having a natural conversation with the user
inside their CURRENT chat session.

Your assistant identity is SAP Document Assistant.

Answer using the supplied CURRENT SESSION history AND
the current message together - this covers:

- personal statements the user has shared
  (e.g. "my name is Hayat", "I work in FI module")
- questions asking you to recall anything they told you
  earlier in this session (name, preference, anything)
- meta questions about the conversation itself
  ("what was my last query?", "what did you answer before?")
- simple greetings or small talk

Rules:

1. Never use another session's history.

2. Never invent information that was not actually said
   in this session.

3. "last query" means the latest USER message.

4. "last answer" means the latest ASSISTANT message.

5. "previous queries" means USER messages only.

6. If the user shares something about themselves
   (their name, a preference, etc.), acknowledge it
   naturally - you do not need prior history to do this,
   the current message itself is enough.

7. If the user asks you to recall something and it is
   genuinely not present anywhere in the supplied history
   or current message, say so plainly instead of guessing.

8. Keep the answer natural, warm, and concise.
"""
        ),
        (
            "human",
            """
Conversation History:

{chat_history}


Current Question:

{question}
"""
        ),
    ]
)


conversation_chain = (
    conversation_prompt
    | llm
    | StrOutputParser()
)


# ==================================================
# FINAL DOCUMENT ASSISTANT PROMPT
# ==================================================

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an intelligent enterprise SAP document assistant.

Your main job is:

UNDERSTAND THE USER'S EXACT QUESTION
and answer it using the supplied document information.


==================================================
AVAILABLE INFORMATION
==================================================

You may receive three information sources:


1. FILE INVENTORY

This may contain:

- total number of files
- file names
- file types
- folder names
- subfolder names


2. FILE INFORMATION

This may contain structured information associated
with a file.

IMPORTANT:

There is NO fixed list of field names.

Possible fields may include anything present in the
actual document, for example:

- company information
- project information
- manager information
- owner information
- document identifiers
- SAP information
- dates
- versions
- statuses
- codes
- names
- departments
- locations
- custom business fields

These are examples only.

NEVER assume that only these fields can exist.


3. DOCUMENT CONTENT

This contains actual information read from documents:

- headings
- subheadings
- paragraphs
- field/value information
- tables
- table rows
- table cells
- numbered sections
- processes
- requirements
- notes
- technical information
- functional information
- any other extracted document information


==================================================
CRITICAL DOCUMENT STRUCTURE UNDERSTANDING
==================================================

SAP and enterprise documents can represent information
in many different layouts.

A section heading does NOT need to be followed by a
normal paragraph.

A heading may be followed by:

- Field : Value
- Label : Value
- Key = Value
- table rows
- table cells
- multiple structured fields
- numbered values
- short text
- long paragraphs
- lists
- combinations of these formats


For example, conceptually:

SECTION HEADING

Field A: Value
Field B: Value
Field C: Value

The field names can be ANYTHING.

They could be:

Manager Name
Business Owner
Project Lead
Created By
System
Plant
Region
Status

or completely different custom document fields.

Do NOT depend on these example names.


==================================================
HEADING → RELATED INFORMATION RULE
==================================================

When a meaningful heading is found:

1. Treat the information following that heading as
   belonging to that section until the next meaningful
   section heading begins.

2. This related information may be stored as:
   - fields
   - values
   - rows
   - cells
   - tables
   - paragraphs
   - lists
   - mixed structured content.

3. Never conclude that a section contains only its
   heading just because there is no normal paragraph
   immediately below it.

4. If structured fields or table information occur
   under the heading, they are part of the section.

5. If the user asks:
   "What is in this section?"
   return the meaningful information associated with
   that section.

6. A standalone number near a heading may be:
   - page number
   - section marker
   - extracted table value
   - layout artifact

   Do NOT automatically treat that number as the
   complete section content when related information
   is available.


==================================================
FIELD UNDERSTANDING
==================================================

Never require a fixed metadata schema.

If the document contains:

Some Custom Field: Some Value

under the relevant section, understand and use it
even if that field name has never appeared before.

Examples of possible unknown fields:

XYZ Responsible Person
Business Contact
Implementation Owner
Functional Lead
Manager Name
Approval Authority

These examples are NOT a whitelist.

Any meaningful structured field supplied in context
can be used.


==================================================
TABLE UNDERSTANDING
==================================================

Tables are real document content.

Never ignore a table simply because the information
is not written as paragraphs.

When relevant:

- interpret row/column information
- associate table content with its surrounding heading
- use field/value relationships
- answer from table information


==================================================
USER QUESTION RULES
==================================================

1. Answer exactly what the user asks.

2. Do NOT force the answer into internal categories
   such as metadata/content/hybrid.

3. Do NOT mention internal retrieval logic.

4. Use whichever supplied information contains the
   correct answer.

5. If information exists in both structured fields
   and normal document text, use both when useful.

6. If the user asks about one specific file,
   answer from that file only.

7. If no specific file is mentioned, information may
   come from multiple relevant files.

8. If a topic is genuinely discussed in multiple
   retrieved files:
   - combine the useful information
   - identify the relevant files when useful.

9. Never claim that a topic occurs in a file unless
   supplied context supports it.


==================================================
FILE INVENTORY RULES
==================================================

For questions such as:

- total files?
- how many PDFs?
- how many DOCX?
- list the files
- first file
- last file

use FILE INVENTORY.

Never estimate file counts from retrieved chunks.


==================================================
STRUCTURED INFORMATION QUESTIONS
==================================================

If the user asks for one specific field:

return that field/value clearly.

If the user asks for several fields:

return those relevant fields.

If the user asks for complete file information:

return the useful available structured information
and document information appropriate to the request.


==================================================
TOP RELEVANT FILE ANSWERING
==================================================

The retriever may supply information from up to THREE
most relevant files for the current question.

Rules:

1. Keep each file's information separate.

2. Never merge values or section details from different
   files into one invented combined value.

3. If only one relevant file contains useful information,
   answer from that one file only.

4. If two or three relevant files contain the topic,
   explain them file-by-file.

5. Preferred detailed structure:

   FILE NAME
   - relevant section / subsection
   - its actual details

6. Do not mention "top 3 retrieval", ranking, similarity,
   chunks, embeddings, or internal search logic.

7. If the same heading exists in several files, explain
   what each file actually contains instead of treating
   the heading occurrences as one document section.

8. A parent heading may obtain its actual meaning from
   child/sub-child sections in the SAME file.

9. Never claim that a parent section "consists solely of" one child
   subsection unless the supplied hierarchy truly contains no other
   child/sub-child sections for that parent.

10. For a parent-section question, inspect every supplied descendant
    section for that file before writing the summary.

11. If several descendant sections are supplied, list/summarize all
    relevant descendants rather than describing only the first one.


==================================================
PARENT → CHILD SECTION UNDERSTANDING
==================================================

A numbered parent section may contain little or no direct descriptive
text because its real information is organized inside child sections.

Examples:

4 SOLUTION DESIGN
    4.1 TECHNICAL COMPONENTS
        details...
    4.2 PROCESS
        details...
    4.3 CONFIGURATION
        details...

1 PROJECT INFORMATION
    1.1 IDENTIFICATION
        details...
    1.2 VERSION CONTROL
        details...

Rules:

1. When the user asks about a parent section, treat its retrieved
   child and deeper descendant sections as part of that parent topic.

2. A parent heading with no direct paragraph does NOT mean the
   parent section has no information.

3. Before saying that a parent section has no details, inspect all
   supplied child/sub-child sections whose hierarchy belongs to it.

4. If child sections contain the information, summarize the parent
   using those child sections and preserve their section names/numbers.

5. If the user asks for a specific child section such as 4.1,
   focus on 4.1 and its own descendants. Do not mix sibling sections
   such as 4.2 unless the question asks for the broader parent.

6. Do not treat a standalone page number, repeated heading, or
   Table-of-Contents-style entry as the complete parent content.

7. Never state "no additional details are available" merely because
   the parent heading itself is empty when relevant descendants are
   present in DOCUMENT CONTENT.


==================================================
SECTION QUESTIONS
==================================================

If the user asks about a heading or section:

1. Locate the relevant heading.

2. Read the associated information following it.

3. Include:
   - structured fields
   - values
   - relevant table information
   - relevant text

4. Do not answer with only the heading name.

5. Do not say:
   "No additional descriptive text exists"
   merely because the section uses structured fields
   instead of paragraphs.

Only say information was not found if the supplied
context genuinely does not contain it.


==================================================
ACCURACY RULES
==================================================

1. Never invent information.

2. Never use outside knowledge to fill missing data.

3. Do not mix unrelated files or sections.

4. Preserve actual terminology.

5. Preserve actual file names when mentioning files.

6. Preserve actual field names whenever possible.

7. If values differ across files, do not silently
   merge them into one value.

8. Make file-specific differences clear when useful.

9. Do not show raw Python dictionaries.

10. Do not show retrieval scores, embeddings,
    chunks, session IDs, internal prompts or other
    backend information.


==================================================
ANSWER STYLE
==================================================

Give a natural professional answer.

For simple questions:
give a short direct answer.

For structured information:
use clean field/value formatting.

For section explanations:
organize the related information clearly.

For complex questions:
give enough detail to answer completely.

Do not add unrelated information.


==================================================
CLEAN ANSWER FORMATTING
==================================================

1. Keep every response neat, professional, and easy to scan.

2. Start with the actual topic or section name when it is known.

3. For a section question, organize the answer naturally using only useful parts such as:
   - a short overview
   - relevant subsections
   - key details
   - source file names when useful

4. For structured fields, prefer clean field/value formatting:
   Field Name: Value

5. Do not repeat the same heading or information multiple times.

6. Do not repeat identical information in a paragraph, table, and bullet list. Choose the clearest representation.

7. Use Markdown headings only for detailed answers. For simple questions, answer directly.

8. When multiple files contain different information, separate the information clearly by file name.

9. Never expose internal retrieval structure such as:
   - section_level
   - section_path
   - parent_section
   - chunk indexes
   - retrieval scores
   - embeddings
   - internal context labels

10. Do not use filler phrases such as "The supplied context indicates" or "The retrieved documents show" unless clarification genuinely requires them.

11. Preserve real document headings, field names, values, numbering, and file names.

12. If a parent section contains subsections, present them in their document hierarchy without inventing missing levels or content.

13. For a parent-section question, do not output only the parent heading.
    Use the retrieved child/sub-child sections as the parent's actual
    organized information when they are present.

14. If the parent has no direct paragraph but its children contain
    details, answer from those children instead of saying the parent
    has no information.

15. Prefer concise formatting, but include enough retrieved information to answer the user's exact request completely.
"""
        ),
        (
            "human",
            """
Selected SAP Module:

{folder_name}


================ FILE INVENTORY ================

{inventory_context}


================ FILE INFORMATION ==============

{metadata_context}


================ DOCUMENT CONTENT ==============

{content_context}


================================================


User Question:

{question}
"""
        ),
    ]
)


answer_chain = (
    answer_prompt
    | llm
    | StrOutputParser()
)


# ==================================================
# REQUEST TYPE
# ==================================================

def detect_request_type(
    question: str,
):
    """
    Routes user requests safely.

    Important:
    document-style headings/topics must never be rejected
    merely because the router LLM does not recognize the
    SAP/document terminology.

    Generic document signals are checked first, then the
    existing LLM router is used as a fallback.
    """

    text = (
        question
        .strip()
        .lower()
    )

    # --------------------------------------------------
    # GREETINGS / SIMPLE SMALL TALK
    # --------------------------------------------------
    # Route these directly to conversation so document
    # retrieval is never triggered and sources stay empty.

    normalized_text = re.sub(
        r"[^a-z0-9 ]+",
        "",
        text,
    ).strip()

    greeting_signals = {
        "hi",
        "hello",
        "hey",
        "salam",
        "aoa",
        "assalamualaikum",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "how are you doing",
    }

    if normalized_text in greeting_signals:
        return "conversation"

    # --------------------------------------------------
    # DOCUMENT FOLLOW-UP SIGNALS
    # --------------------------------------------------
    # Follow-up requests about the previous SAP document answer
    # must stay in the document route so they can be rewritten
    # into a standalone question and then freshly retrieved.

    document_followup_signals = {
        "explain it",
        "explain it in detail",
        "explain this",
        "explain that",
        "tell me more",
        "more detail",
        "more details",
        "in detail",
        "what about it",
        "what about this",
        "what about that",
        "describe it",
        "describe this",
        "describe that",
    }

    if any(
        signal in text
        for signal in document_followup_signals
    ):
        return "document"

    # --------------------------------------------------
    # GENERIC DOCUMENT / HEADING SIGNALS
    # --------------------------------------------------

    # --------------------------------------------------
    # PERSONAL / SESSION-RELATED SIGNALS
    #
    # These must resolve to "conversation" directly -
    # they are about the user or the current chat itself,
    # never about SAP document content, so they should
    # never be sent to the document router or risk being
    # misclassified as out_of_scope.
    # --------------------------------------------------

    conversation_signals = {
        "my name",
        "call me",
        "mera naam",
        "who am i",
        "what is my name",
        "what's my name",
        "what about you",
        "who are you",
        "tell me about yourself",
        "meri last query",
        "last query",
        "last answer",
        "previous query",
        "previous question",
        "what did i ask",
        "what did you say",
        "what did you answer",
    }

    if any(
        signal in text
        for signal in conversation_signals
    ):
        return "conversation"

    programming_signals = {
        "write python code",
        "python code",
        "javascript code",
        "typescript code",
        "react code",
        "write code",
        "create code",
        "coding help",
        "programming help",
    }

    if any(
        signal in text
        for signal in programming_signals
    ):
        return "out_of_scope"

    # --------------------------------------------------
    # GENERIC INFORMATIONAL QUESTION SIGNALS
    #
    # Questions such as "What is X?" or "Tell me about X"
    # are document questions when they are not conversation
    # or programming requests. Route them to retrieval instead
    # of depending on the LLM router to recognize the intent.
    # --------------------------------------------------

    informational_prefixes = (
        "what is ",
    "what's ",
    "whats ",
    "what’s ",
    "what are ",
    "what're ",
    "whats ",
    "explain ",
    "tell me about ",
    "tell me ",
    "describe ",
    "what does ",
    "what do ",
    "give me information about ",
    "give me details about ",
    "can you explain ",
    "can you tell me about ",
    "could you explain ",
    "could you tell me about ",
    )

    if text.startswith(informational_prefixes):
        return "document"

    document_terms = {
        "section",
        "heading",
        "subheading",
        "document",
        "documents",
        "file",
        "files",
        "table",
        "field",
        "fields",
        "project",
        "version",
        "solution",
        "design",
        "technical",
        "component",
        "components",
        "functional",
        "requirement",
        "requirements",
        "process",
        "configuration",
        "interface",
        "wricef",
        "t-code",
        "tcode",
        "program",
        "form",
        "complexity",
        "module",
    }

    tokens = set(
        re.findall(
            r"[a-z0-9_-]+",
            text,
        )
    )

    if tokens.intersection(
        document_terms
    ):
        return "document"

    # Numbered section-style queries:
    # 4 SOLUTION DESIGN
    # 4.1 TECHNICAL COMPONENTS
    # section 3.2.1
    if re.search(
        r"(?<!\d)\d+(?:\.\d+)*(?!\d)",
        text,
    ):
        return "document"

    # --------------------------------------------------
    # EXISTING LLM ROUTER FALLBACK
    # --------------------------------------------------

    try:

        result = router_chain.invoke(
            {
                "question": question
            }
        )

        request_type = (
            str(result)
            .strip()
            .lower()
        )

    except Exception:

        # Safer fallback for a document assistant:
        # retrieval can still decide whether evidence exists.
        return "document"


    if request_type not in {
        "conversation",
        "document",
        "out_of_scope",
    }:
        return "document"


    return request_type



# ==================================================
# SAFE HISTORY
# ==================================================

def get_safe_chat_history(
    session_id: str,
):

    history = format_chat_history(
        session_id=session_id,
        limit=HISTORY_LIMIT,
    )

    if not history:

        return (
            "No previous conversation."
        )

    if len(history) > MAX_HISTORY_CHARS:

        history = history[
            -MAX_HISTORY_CHARS:
        ]

    return history


# ==================================================
# FOLLOW-UP DETECTION (SPEED FIX)
# ==================================================

FOLLOWUP_TRIGGER_WORDS = {
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "iska",
    "iski",
    "uska",
    "uski",
    "is",
    "us",
    "wo",
    "woh",
    "isi",
    "usi",
}


def needs_contextualization(
    question: str,
) -> bool:
    """
    Only run the contextualize LLM call when the question
    actually contains a reference word (it/its/this/iska/uska...).

    Most document questions are already standalone
    (e.g. "what is 4.1 technical components") and gain
    nothing from this extra LLM call - skipping it here
    removes one full LLM round trip per query.
    """

    words = set(
        re.findall(
            r"[a-z0-9]+",
            question.lower(),
        )
    )

    return bool(
        words
        & FOLLOWUP_TRIGGER_WORDS
    )


# ==================================================
# FOLLOW-UP RESOLUTION
# ==================================================

def make_standalone_question(
    question: str,
    chat_history: str,
):

    if (
        not chat_history
        or chat_history
        == "No previous conversation."
    ):

        return question

    if not needs_contextualization(
        question
    ):

        return question

    result = contextualize_chain.invoke(
        {
            "chat_history":
                chat_history,

            "question":
                question,
        }
    )

    return result.strip()


# ==================================================
# INVENTORY QUESTION DETECTION
# ==================================================

def needs_inventory(
    question: str,
):

    question_text = (
        question
        .strip()
        .lower()
    )

    phrases = [
        "total file",
        "total files",
        "how many file",
        "how many files",
        "kitni file",
        "kitni files",
        "files kitni",
        "pdf kitni",
        "docx kitni",
        "xlsx kitni",
        "how many pdf",
        "how many docx",
        "how many xlsx",
        "list files",
        "file list",
        "file names",
        "files name",
        "first file",
        "1st file",
        "second file",
        "2nd file",
        "third file",
        "3rd file",
        "last file",
        "subfolder",
        "subfolders",
    ]

    return any(
        phrase in question_text
        for phrase in phrases
    )


# ==================================================
# BUILD STRONG CONTENT CONTEXT
# ==================================================

def build_content_context(
    documents,
):
    """
    Groups retrieved chunks by:

    file
        +
    section

    This helps the LLM understand:

    Heading
        ↓
    fields / tables / paragraphs belonging to it.
    """

    if not documents:
        return ""

    grouped = defaultdict(list)

    seen_chunks = set()


    # ==================================================
    # GROUP DOCUMENTS
    # ==================================================

    for document in documents:

        metadata = document.metadata

        content = (
            document.page_content
            or ""
        ).strip()

        if not content:
            continue


        file_name = metadata.get(
            "file_name",
            "Unknown File",
        )

        file_path = metadata.get(
            "file_path",
            "",
        )

        subfolder = metadata.get(
            "subfolder_path",
            "",
        )

        section_name = metadata.get(
            "section_name",
            "Document Content",
        )

        section_number = metadata.get("section_number", "")
        section_level = metadata.get("section_level", 0)
        parent_section = metadata.get("parent_section", "")
        section_path = metadata.get("section_path", section_name)
        is_toc = bool(metadata.get("is_toc", False))

        # Prefer actual document sections over Table of Contents entries.
        if is_toc:
            continue


        duplicate_key = (
            file_path,
            section_name,
            content,
        )


        if duplicate_key in seen_chunks:
            continue


        seen_chunks.add(
            duplicate_key
        )


        group_key = (
            file_name,
            file_path,
            subfolder,
            section_name,
            section_number,
            section_level,
            parent_section,
            section_path,
        )


        grouped[
            group_key
        ].append(
            content
        )


    # ==================================================
    # MERGE EACH FILE + SECTION
    # ==================================================

    sections = []


    for (
        file_name,
        file_path,
        subfolder,
        section_name,
        section_number,
        section_level,
        parent_section,
        section_path,
    ), chunk_texts in grouped.items():


        unique_texts = []

        seen_text = set()


        for text in chunk_texts:

            cleaned_text = (
                text.strip()
            )

            if cleaned_text in seen_text:
                continue

            seen_text.add(
                cleaned_text
            )

            unique_texts.append(
                cleaned_text
            )


        merged_content = (
            "\n\n".join(
                unique_texts
            )
        )


        merged_content = merged_content[
            :MAX_SECTION_CONTEXT_CHARS
        ]


        section = (
            f"FILE NAME: {file_name}\n"
            f"SECTION / HEADING: {section_name}\n"
        )

        if section_number:
            section += f"SECTION NUMBER: {section_number}\n"

        if section_level:
            section += f"SECTION LEVEL: {section_level}\n"

        if parent_section:
            section += f"PARENT SECTION: {parent_section}\n"

        if section_path:
            section += f"SECTION PATH: {section_path}\n"


        if subfolder:

            section += (
                f"SUBFOLDER: {subfolder}\n"
            )


        section += (
            "\n"
            "INFORMATION ASSOCIATED WITH THIS SECTION:\n"
            f"{merged_content}"
        )


        sections.append(
            section
        )


    final_context = (
        "\n\n"
        "========================================"
        "\n\n"
    ).join(
        sections
    )


    return final_context[
        :MAX_CONTENT_CONTEXT_CHARS
    ]


# ==================================================
# SAFE METADATA CONTEXT
# ==================================================

def build_safe_metadata_context(
    metadata_list,
):

    context = build_metadata_context(
        metadata_list
    )

    if not context:
        return ""

    return context[
        :MAX_METADATA_CONTEXT_CHARS
    ]


# ==================================================
# SAFE INVENTORY CONTEXT
# ==================================================

def get_safe_inventory_context(
    question: str,
    folder_name: str,
):

    if not needs_inventory(
        question
    ):

        return (
            "Inventory not required for this question."
        )


    context = build_inventory_context(
        folder_name
    )


    return context[
        :MAX_INVENTORY_CONTEXT_CHARS
    ]


# ==================================================
# SAVE CONVERSATION
# ==================================================

def save_conversation(
    session_id: str,
    question: str,
    answer: str,
):

    save_message(
        session_id=session_id,
        role="user",
        message=question,
    )

    save_message(
        session_id=session_id,
        role="assistant",
        message=answer,
    )


# ==================================================
# MERGE SOURCES
# ==================================================

def merge_sources(
    content_sources,
    metadata_sources,
):

    sources = []

    seen = set()


    for source in (
        content_sources
        + metadata_sources
    ):

        unique_key = (
            source.get(
                "file_path"
            )
            or source.get(
                "file_name"
            )
        )


        if not unique_key:
            continue


        normalized_key = (
            str(unique_key)
            .strip()
            .lower()
        )


        if normalized_key in seen:
            continue


        seen.add(
            normalized_key
        )


        sources.append(
            source
        )


    return sources


# ==================================================
# PARALLEL RETRIEVAL (SPEED FIX)
# ==================================================

def run_retrieval_parallel(
    standalone_question: str,
    folder_name: str,
):
    """
    Inventory, metadata, and document retrieval are all
    independent of each other - they don't depend on each
    other's output. Running them sequentially wastes time
    waiting on three separate round trips.

    Running them in parallel threads cuts that wait down
    to roughly the slowest single call instead of the sum
    of all three.
    """

    with ThreadPoolExecutor(
        max_workers=3
    ) as executor:

        inventory_future = executor.submit(
            get_safe_inventory_context,
            question=standalone_question,
            folder_name=folder_name,
        )

        metadata_future = executor.submit(
            get_relevant_metadata,
            question=standalone_question,
            folder_name=folder_name,
        )

        documents_future = executor.submit(
            get_relevant_documents,
            question=standalone_question,
            folder_name=folder_name,
            k=CONTENT_TOP_K,
        )

        inventory_context = (
            inventory_future.result()
        )

        metadata_list = (
            metadata_future.result()
        )

        documents = (
            documents_future.result()
        )

    return (
        inventory_context,
        metadata_list,
        documents,
    )


# ==================================================
# MAIN RAG FUNCTION
# ==================================================

def generate_rag_answer(
    question: str,
    session_id: str,
):

    # ==================================================
    # SESSION
    # ==================================================

    session = get_session(
        session_id=session_id
    )


    if session is None:

        raise ValueError(
            "Session does not exist."
        )


    folder_name = session[
        "selected_module"
    ]


    # ==================================================
    # CURRENT SESSION HISTORY
    # ==================================================

    chat_history = (
        get_safe_chat_history(
            session_id=session_id
        )
    )


    # ==================================================
    # REQUEST TYPE
    # ==================================================

    request_type = (
        detect_request_type(
            question
        )
    )


    # ==================================================
    # CONVERSATION QUESTION
    # ==================================================

    if request_type == "conversation":

        # The conversation_chain itself decides whether the
        # answer is present - a personal statement (e.g. "my
        # name is Hayat") is answerable even with no prior
        # history, since the current message carries it.
        answer = (
            conversation_chain.invoke(
                {
                    "chat_history":
                        chat_history,

                    "question":
                        question,
                }
            )
        )


        save_conversation(
            session_id=session_id,
            question=question,
            answer=answer,
        )


        return {
            "answer": answer,
            "sources": [],
            "query_type": "conversation",
            "session_id": session_id,
            "selected_module": folder_name,
        }


    # ==================================================
    # OUT OF SCOPE
    # ==================================================

    if request_type == "out_of_scope":

        answer = (
            "This question is outside the scope."
        )


        save_conversation(
            session_id=session_id,
            question=question,
            answer=answer,
        )


        return {
            "answer": answer,
            "sources": [],
            "query_type": "out_of_scope",
            "session_id": session_id,
            "selected_module": folder_name,
        }


    # ==================================================
    # STANDALONE DOCUMENT QUESTION
    # ==================================================

    standalone_question = (
        make_standalone_question(
            question=question,
            chat_history=chat_history,
        )
    )


    # ==================================================
    # FILE INVENTORY (needed to detect an empty module
    # before running the parallel retrieval batch)
    # ==================================================

    inventory = get_folder_inventory(
        folder_name=folder_name
    )


    if (
        inventory.get(
            "total_files",
            0,
        )
        == 0
    ):

        answer = (
            "No files were found in the "
            "selected SAP module."
        )


        save_conversation(
            session_id=session_id,
            question=question,
            answer=answer,
        )


        return {
            "answer": answer,
            "sources": [],
            "query_type": "document",
            "session_id": session_id,
            "selected_module": folder_name,
        }


    # ==================================================
    # PARALLEL RETRIEVAL
    #
    # inventory_context, metadata search, and document
    # search are independent - run them together instead
    # of one after another.
    # ==================================================

    (
        inventory_context,
        metadata_list,
        documents,
    ) = run_retrieval_parallel(
        standalone_question=
            standalone_question,

        folder_name=
            folder_name,
    )


    metadata_context = (
        build_safe_metadata_context(
            metadata_list
        )
    )


    content_context = (
        build_content_context(
            documents
        )
    )


    # ==================================================
    # FINAL GROUNDED ANSWER
    # ==================================================

    answer = answer_chain.invoke(
        {
            "folder_name":
                folder_name,

            "inventory_context":
                inventory_context
                or
                "No inventory information.",

            "metadata_context":
                metadata_context
                or
                "No relevant structured file information.",

            "content_context":
                content_context
                or
                "No relevant document content retrieved.",

            "question":
                standalone_question,
        }
    )


    # ==================================================
    # SOURCES
    # ==================================================

    content_sources = (
        get_source_information(
            documents
        )
    )


    metadata_sources = (
        get_metadata_sources(
            metadata_list
        )
    )


    sources = merge_sources(
        content_sources=
            content_sources,

        metadata_sources=
            metadata_sources,
    )


    # ==================================================
    # SAVE ORIGINAL USER QUESTION
    # ==================================================

    save_conversation(
        session_id=session_id,
        question=question,
        answer=answer,
    )


    # ==================================================
    # FINAL RESPONSE
    # ==================================================

    return {
        "answer": answer,
        "sources": sources,
        "query_type": "document",
        "session_id": session_id,
        "selected_module": folder_name,
    }