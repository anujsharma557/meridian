# ============================================================
# meridian/src/llm/summariser.py
#
# Improvement 3 — Batch LLM Calls
# Improvement 5 — Graph Context Injection
#
# BATCH SUMMARISATION:
#   Bundles 10–20 functions into a single LLM prompt and
#   asks for all summaries in one call, returned as JSON.
#   This reduces API overhead from N calls to N/15 calls.
#
# GRAPH CONTEXT INJECTION:
#   Before building the prompt, we look up each function's
#   neighbours in the knowledge graph — its callers (who
#   calls this function) and its callees (what this function
#   calls). This context is injected into the prompt so the
#   LLM understands the function's role in the bigger picture,
#   producing more accurate business-level summaries.
# ============================================================

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

# Resolve src/ root so config, parser, llm imports all work when this
# module is imported directly (e.g. in tests) or run as a script.
sys.path.insert(0, str(Path(__file__).parent.parent))

import anthropic

from config import (
    ANTHROPIC_API_KEY,
    LLM_MODEL,
    LLM_MAX_TOKENS,
    LLM_BATCH_SIZE,
    LLM_TEMPERATURE,
    CONTEXT_NEIGHBOUR_LIMIT,
)
from llm.cache import (
    hash_code,
    get_summaries_bulk,
    store_summaries_bulk,
)
from parser.pseudocode import (
    compute_complexity,
    is_trivial,
    auto_label,
    convert_to_pseudocode,
)

if TYPE_CHECKING:
    from parser.cst_extractor import FunctionInfo, ClassInfo
    import networkx as nx


# ── LLM client ───────────────────────────────────────────────

def _get_client() -> anthropic.Anthropic:
    """
    Create an Anthropic API client.
    API key is loaded from the .env file via config.py.

    Returns:
        Configured Anthropic client instance.

    Raises:
        ValueError: If ANTHROPIC_API_KEY is not set.
    """
    if not ANTHROPIC_API_KEY:
        raise ValueError(
            "ANTHROPIC_API_KEY is not set. "
            "Add it to your .env file: ANTHROPIC_API_KEY=sk-ant-..."
        )
    return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


# ── Graph context injection (Improvement 5) ──────────────────

def _get_graph_context(fn_name: str, graph: Optional["nx.DiGraph"]) -> str:
    """
    Look up a function's neighbours in the knowledge graph and
    format them as context for the LLM prompt.

    Why this matters:
      Without context, the LLM sees an isolated function.
      With context, it knows:
        - "This function is called by checkout_flow() and cart_validator()"
        - "This function calls get_user(), check_inventory(), apply_discount()"
      This produces summaries like "Validates order eligibility as part of
      the checkout flow" instead of just "Validates an order."

    Args:
        fn_name: Name of the function to look up.
        graph:   The NetworkX knowledge graph (may be None on first scan).

    Returns:
        Formatted context string to inject into the LLM prompt.
        Empty string if graph is None or function has no neighbours.
    """
    if graph is None or fn_name not in graph:
        return ""

    # Predecessors = functions that CALL this function (callers)
    callers = [
        n for n in graph.predecessors(fn_name)
    ][:CONTEXT_NEIGHBOUR_LIMIT]

    # Successors = functions that THIS function CALLS (callees)
    callees = [
        n for n in graph.successors(fn_name)
    ][:CONTEXT_NEIGHBOUR_LIMIT]

    parts = []
    if callers:
        parts.append(f"Called by: {', '.join(callers)}")
    if callees:
        parts.append(f"Calls: {', '.join(callees)}")

    return " | ".join(parts) if parts else ""


# ── Prompt builder ────────────────────────────────────────────

def _build_batch_prompt(batch: List[Dict]) -> str:
    """
    Build a single LLM prompt for summarising a batch of functions.

    The prompt:
      1. Sets the role and output format (JSON only)
      2. Provides the pseudocode for each function
      3. Injects graph context (callers/callees) where available
      4. Requests one-sentence business-level summaries

    Args:
        batch: List of dicts, each with keys:
               - fn_name:   function name
               - pseudocode: converted pseudocode text
               - context:   graph context string

    Returns:
        Complete prompt string ready to send to the LLM.
    """
    functions_block = ""
    for item in batch:
        context_line = f"\n  Context: {item['context']}" if item["context"] else ""
        functions_block += (
            f"\nFunction: {item['fn_name']}{context_line}\n"
            f"Logic:\n{item['pseudocode']}\n"
            f"---"
        )

    return f"""You are a senior software architect analysing a Python codebase.
For each function below, write ONE sentence describing what it does in business terms.
Focus on WHAT the function does for the business — not HOW it works technically.
Use plain English. Avoid technical jargon.

Return ONLY a valid JSON object in this exact format:
{{"function_name": "one sentence summary", ...}}

Do NOT include any explanation, markdown, or text outside the JSON.

Functions to summarise:
{functions_block}"""


# ── Single LLM call ───────────────────────────────────────────

def _call_llm_batch(batch: List[Dict]) -> Dict[str, str]:
    """
    Send one batch of functions to the LLM and parse the JSON response.

    This is where the actual API call happens.
    One call handles up to LLM_BATCH_SIZE functions.

    Args:
        batch: List of function dicts (fn_name, pseudocode, context).

    Returns:
        Dict mapping fn_name → summary string.
        Returns empty dict on API error (logged, not raised).
    """
    client = _get_client()
    prompt = _build_batch_prompt(batch)

    try:
        response = client.messages.create(
            model      = LLM_MODEL,
            max_tokens = LLM_MAX_TOKENS,
            messages   = [{"role": "user", "content": prompt}],
        )

        # Extract text from response
        raw_text = response.content[0].text.strip()

        # Strip markdown code fences if the LLM added them
        raw_text = re.sub(r"```json\s*", "", raw_text)
        raw_text = re.sub(r"```\s*", "", raw_text)

        # Parse JSON response
        result = json.loads(raw_text)
        return result

    except json.JSONDecodeError as e:
        print(f"[Meridian] Warning: LLM returned invalid JSON: {e}")
        return {}
    except Exception as e:
        print(f"[Meridian] Warning: LLM API call failed: {e}")
        return {}


# ── Main public API ───────────────────────────────────────────

from dataclasses import dataclass

@dataclass
class SummariseStats:
    """
    Breakdown of how functions were summarised during a pipeline run.
    Returned alongside the enriched function list so pipeline.py can
    populate ScanResult accurately instead of always showing zeros.

    Fields:
        auto_count:   Functions auto-labelled by rule (complexity ≤ 2). 0 tokens.
        cache_count:  Functions served from the SQLite cache. 0 tokens.
        llm_count:    Functions that required a real LLM API call.
    """
    auto_count:  int = 0
    cache_count: int = 0
    llm_count:   int = 0


def summarise_functions(
    functions: List["FunctionInfo"],
    graph: Optional["nx.DiGraph"] = None,
) -> tuple:
    """
    Enrich a list of FunctionInfo objects with business-level summaries.

    This is the main orchestrator for the LLM enrichment pipeline.
    It implements all token-saving strategies:

    Pipeline:
      1. Compute complexity for each function
      2. Auto-label trivial functions (score ≤ 2) — no LLM needed  [Imp 4]
      3. For remaining functions: check summary cache by code hash  [Imp 2]
      4. For cache misses: convert to pseudocode + inject context   [Imp 1, 5]
      5. Send in batches of LLM_BATCH_SIZE to the LLM              [Imp 3]
      6. Store new summaries in cache
      7. Attach all summaries back to FunctionInfo objects

    Args:
        functions: List of FunctionInfo objects from the parser.
        graph:     Knowledge graph for context injection (may be None).

    Returns:
        Tuple of (enriched_functions, SummariseStats) so callers can
        track exactly how many functions were auto-labelled, cache-hit,
        or sent to the LLM.
    """
    stats = SummariseStats()

    if not functions:
        return functions, stats

    # ── Step 1 & 2: Complexity scoring + auto-labelling ──────
    needs_llm    = []
    auto_entries = []

    for fn in functions:
        fn.complexity = compute_complexity(fn.raw_code)

        if is_trivial(fn.complexity):
            # Auto-label: rule-based summary, 0 LLM tokens used
            fn.summary = auto_label(fn.name, fn.raw_code)
            auto_entries.append((
                hash_code(fn.raw_code),
                fn.name,
                fn.module,
                fn.summary,
                "auto",
            ))
            stats.auto_count += 1
        else:
            needs_llm.append(fn)

    # Persist auto-labels to cache so they appear in stats reports
    store_summaries_bulk(auto_entries)

    if not needs_llm:
        # Every function was trivial — no LLM needed at all
        return functions, stats

    # ── Step 3: Bulk cache lookup ─────────────────────────────
    code_hashes  = [hash_code(fn.raw_code) for fn in needs_llm]
    cached       = get_summaries_bulk(code_hashes)

    # Split into cache hits (free) and misses (need LLM)
    cache_misses = []

    for fn, h in zip(needs_llm, code_hashes):
        if h in cached:
            fn.summary = cached[h]
            stats.cache_count += 1
        else:
            cache_misses.append((fn, h))

    if not cache_misses:
        # All complex functions were already cached — no LLM needed
        return functions, stats

    # ── Step 4: Pseudocode conversion + context injection ─────
    llm_batch_items = []
    for fn, h in cache_misses:
        pseudocode = convert_to_pseudocode(fn.control_flow, fn.name)
        context    = _get_graph_context(fn.name, graph)
        llm_batch_items.append({
            "fn":         fn,
            "hash":       h,
            "fn_name":    fn.name,
            "pseudocode": pseudocode,
            "context":    context,
        })

    # ── Step 5: Batch LLM calls ───────────────────────────────
    # Process in chunks of LLM_BATCH_SIZE (default 15)
    new_cache_entries = []

    for i in range(0, len(llm_batch_items), LLM_BATCH_SIZE):
        chunk = llm_batch_items[i : i + LLM_BATCH_SIZE]

        batch_payload = [
            {
                "fn_name":    item["fn_name"],
                "pseudocode": item["pseudocode"],
                "context":    item["context"],
            }
            for item in chunk
        ]

        # One LLM API call handles the entire chunk
        summaries = _call_llm_batch(batch_payload)
        stats.llm_count += len(chunk)

        # ── Step 6: Attach summaries + prepare cache writes ───
        for item in chunk:
            fn      = item["fn"]
            summary = summaries.get(fn.name) or summaries.get(item["fn_name"])

            if summary:
                fn.summary = summary
            else:
                # LLM missed this function — fall back to auto-label
                fn.summary = auto_label(fn.name, fn.raw_code)

            new_cache_entries.append((
                item["hash"],
                fn.name,
                fn.module,
                fn.summary,
                "llm",
            ))

    # ── Step 7: Persist all new LLM summaries to cache ───────
    store_summaries_bulk(new_cache_entries)

    return functions, stats


# ── Class summarisation ───────────────────────────────────────

def _build_class_batch_prompt(batch: List[Dict]) -> str:
    """
    Build an LLM prompt for summarising a batch of class definitions.

    Classes are described differently from functions — we tell the LLM
    the class name, its parent classes (inheritance), and its method names
    so it can produce a meaningful business-level description of the class's
    role and responsibility.

    Args:
        batch: List of dicts with keys: cls_name, bases, methods, docstring.

    Returns:
        Complete prompt string.
    """
    classes_block = ""
    for item in batch:
        bases_str   = f"Extends: {', '.join(item['bases'])}" if item["bases"] else ""
        methods_str = f"Methods: {', '.join(item['methods'][:10])}" if item["methods"] else ""
        doc_str     = f"Docstring: {item['docstring']}" if item["docstring"] else ""
        detail      = " | ".join(filter(None, [bases_str, methods_str, doc_str]))
        classes_block += f"\nClass: {item['cls_name']}\n{detail}\n---"

    return f"""You are a senior software architect analysing a Python codebase.
For each class below, write ONE sentence describing its business purpose.
Focus on WHAT the class represents or manages — not the technical implementation.
Use plain English. Avoid jargon.

Return ONLY a valid JSON object in this exact format:
{{"ClassName": "one sentence summary", ...}}

Do NOT include any explanation, markdown, or text outside the JSON.

Classes to summarise:
{classes_block}"""


def summarise_classes(classes: List["ClassInfo"]) -> List["ClassInfo"]:
    """
    Enrich a list of ClassInfo objects with LLM-generated business summaries.

    Unlike functions, classes do not have complexity scores or pseudocode —
    we summarise them using their name, base classes, method list, and
    docstring. This gives the LLM enough context to describe the class's
    role without sending the full class source.

    Classes are also cached by their source code hash so re-scans are free.

    Args:
        classes: List of ClassInfo objects from the parser.

    Returns:
        The same list with .summary populated on each ClassInfo.
    """
    if not classes:
        return classes

    # ── Cache lookup ──────────────────────────────────────────
    # Key: hash of (class_name + method names) — lightweight fingerprint
    # that changes whenever the class structure changes.
    def _cls_fingerprint(cls: "ClassInfo") -> str:
        content = cls.name + "|".join(sorted(cls.methods)) + "|".join(cls.bases)
        return hash_code(content)

    fingerprints = [_cls_fingerprint(c) for c in classes]
    cached       = get_summaries_bulk(fingerprints)

    cache_misses  = []
    cache_entries = []

    for cls, fp in zip(classes, fingerprints):
        if fp in cached:
            cls.summary = cached[fp]
        else:
            cache_misses.append((cls, fp))

    if not cache_misses:
        return classes  # All served from cache — no LLM needed

    # ── Batch LLM calls for cache misses ─────────────────────
    for i in range(0, len(cache_misses), LLM_BATCH_SIZE):
        chunk = cache_misses[i : i + LLM_BATCH_SIZE]

        batch_payload = [
            {
                "cls_name":  cls.name,
                "bases":     cls.bases,
                "methods":   cls.methods,
                "docstring": cls.docstring or "",
            }
            for cls, _ in chunk
        ]

        prompt = _build_class_batch_prompt(batch_payload)

        try:
            client   = _get_client()
            response = client.messages.create(
                model       = LLM_MODEL,
                max_tokens  = LLM_MAX_TOKENS,
                temperature = LLM_TEMPERATURE,
                messages    = [{"role": "user", "content": prompt}],
            )
            raw      = response.content[0].text.strip()
            raw      = re.sub(r"```json\s*", "", raw)
            raw      = re.sub(r"```\s*",     "", raw)
            summaries = json.loads(raw)
        except Exception:
            summaries = {}

        for cls, fp in chunk:
            summary     = summaries.get(cls.name, f"Represents the {cls.name} entity.")
            cls.summary = summary
            cache_entries.append((fp, cls.name, cls.module, summary, "llm"))

    store_summaries_bulk(cache_entries)
    return classes
