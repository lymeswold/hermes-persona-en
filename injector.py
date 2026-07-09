"""Persona context injector: config loading, time generation, rule assembly.

Core module of hermes-persona. Provides the inject_context() entry point
called by the Hermes runtime on every pre_llm_call hook.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import config as _config

from dynamic_rules import (
    _get_time_slot_desc,
    _get_turn_stage_hint,
    _select_dynamic_rules,
)
from expression_vector import _ExpressionVector, _is_background_message
from variance import _randomize_variance
from weather import _weather_context, _weather_context_for_narrative

# ---------------------------------------------------------------------------
# Pending debug block for transform_llm_output hook
# NOTE: module-level variable is not thread-safe; assumes single-session runtime
# ---------------------------------------------------------------------------
_PENDING_DEBUG_BLOCK: str | None = None

# ---------------------------------------------------------------------------
# Diagnostic trace (remove after debugging)
# ---------------------------------------------------------------------------

def _trace(source: str, msg: str) -> None:
    """Append a diagnostic line to /tmp/hermes_persona_trace.log."""
    if not os.environ.get("HERMES_PERSONA_TRACE"):
        return
    try:
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        with open("/tmp/hermes_persona_trace.log", "a") as f:
            f.write(f"{ts} [{source}] {msg}\n")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Module registry
# ---------------------------------------------------------------------------

_MODULE_REGISTRY: dict[str, dict] = {
    "time": {
        "description": "Time context injection",
        "default": True,
        "phase": 1,
        "legacy_key": "time",
        "legacy_path": ("time", "enabled"),
    },
    "weather": {
        "description": "Weather context injection",
        "default": False,
        "phase": 1,
        "legacy_key": None,
        "legacy_path": None,
    },
    "static_rules": {
        "description": "Static rule injection (context.rules + rules_first_turn_only)",
        "default": True,
        "phase": 2,
        "legacy_key": None,
        "legacy_path": None,
    },
    "dynamic": {
        "description": "Dynamic rules master switch (enters only if any sub-channel is on)",
        "default": True,
        "phase": 3,
        "legacy_key": None,
        "legacy_path": None,
    },
    "fixed_signals": {
        "description": "Fixed signal detection (message length / reply gap / daily turn count)",
        "default": True,
        "phase": 4,
        "legacy_key": None,
        "legacy_path": None,
    },
    "expression_vector": {
        "description": "Multi-dimensional expression vector tracking and injection",
        "default": False,
        "phase": 4,
        "legacy_key": "expression_vector",
        "legacy_path": ("expression_vector", "enabled"),
    },
    "variance": {
        "description": "Random expression variance injection",
        "default": True,
        "phase": 4,
        "legacy_key": None,
        "legacy_path": None,
    },
    "memory": {
        "description": "Memory recall injection",
        "default": False,
        "phase": 5,
        "legacy_key": "memory",
        "legacy_path": ("memory", "enabled"),
    },
    "kanban": {
        "description": "Kanban status injection (first turn only)",
        "default": False,
        "phase": 6,
        "legacy_key": "project",
        "legacy_path": ("project", "enabled"),
    },
    "debug": {
        "description": "Debug mode — append human-readable injection summary to context",
        "default": False,
        "phase": 7,
        "legacy_key": None,
        "legacy_path": None,
    },
    "translate": {
        "description": "Narrative assembly — natural language instead of stacked directives",
        "default": False,
        "phase": 8,
        "legacy_key": None,
        "legacy_path": None,
    },
}

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _load_config() -> dict:
    """Load persona-config.json and return the "hermes-persona" sub-tree.

    Returns {} on any failure (degraded minimal-viability mode).

    Lookup order:
        1. _CONFIG_ROOT / "persona-config.json"  (set by register())
        2. Path(__file__).resolve().parents[3] / "persona-config.json"  (fallback)
    """
    config_path = _config._resolve_config_path("persona-config.json")
    if config_path is None:
        # L3 fallback: repo root (pytest etc.)
        config_path = Path(__file__).resolve().parents[2] / "persona-config.json"

    try:
        if not config_path.is_file():
            return {}
        raw = config_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return data.get("hermes-persona", {})
    except (json.JSONDecodeError, OSError):
        # Any parse or I/O error → degrade gracefully
        return {}


# ---------------------------------------------------------------------------
# Module switch helpers
# ---------------------------------------------------------------------------


def _resolve_modules(config: dict) -> dict:
    """Resolve modules config: prefer new format, fall back to synthesising from old format.

    Always returns a dict (callers need no null-check).
    When the modules dict exists but doesn't include all registered modules,
    missing keys are filled from the old format or registry defaults,
    ensuring newly-added modules aren't silently disabled in old configs.
    """
    try:
        modules = config.get("modules")
        if isinstance(modules, dict):
            # Fill in missing keys in the modules dict (from old format or defaults)
            result = dict(modules)
            for key, meta in _MODULE_REGISTRY.items():
                if key not in result:
                    lp = meta.get("legacy_path")
                    if lp:
                        section = config.get(lp[0])
                        if isinstance(section, dict):
                            result[key] = section.get(lp[1], meta["default"])
                        else:
                            result[key] = meta["default"]
                    else:
                        result[key] = meta["default"]
            return result

        synthesized: dict[str, bool] = {}
        for key, meta in _MODULE_REGISTRY.items():
            lp = meta.get("legacy_path")
            if lp:
                section = config.get(lp[0])
                if isinstance(section, dict):
                    synthesized[key] = section.get(lp[1], meta["default"])
                else:
                    synthesized[key] = meta["default"]
            else:
                synthesized[key] = meta["default"]
        return synthesized
    except (TypeError, KeyError, AttributeError):
        return {}


def _is_enabled(modules: dict, key: str) -> bool:
    """Check whether a given module is enabled.

    Falls back to registry default when key is not in modules.
    Returns True for unknown keys (fail-open).

    When the value is a dict, checks the ``enabled`` sub-key;
    if no ``enabled`` sub-key, defaults to enabled (backward
    compatibility for dynamic etc. which are pure sub-channel configs).
    """
    if key in modules:
        val = modules[key]
        if isinstance(val, dict):
            return val.get("enabled", True)
        return bool(val)
    return _MODULE_REGISTRY.get(key, {}).get("default", True)


def _has_any_dynamic(modules: dict) -> bool:
    """Check whether at least one sub-channel of the dynamic module is on.

    Returns True only when both the parent switch and at least one sub-channel are on.
    """
    if not _is_enabled(modules, "dynamic"):
        return False

    dyn = modules.get("dynamic", {})
    if isinstance(dyn, dict):
        return (
            dyn.get("time_slots", True)
            or dyn.get("turn_stage", True)
            or dyn.get("keyword", True)
        )
    return True


# ---------------------------------------------------------------------------
# Time context generation
# ---------------------------------------------------------------------------

_WEEKDAY_EN = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _time_context(fmt: str = "en_full") -> str:
    """Generate a time-description string for the current moment.

    Supported formats:
        "en_full"  → "🕐 2026-05-16 Fri 14:30"
        "iso"      → "🕐 2026-05-16T14:30:00"
        "compact"  → "🕐 05/16 14:30"
    Unknown format falls back to "en_full".
    """
    now = datetime.now()
    if fmt == "iso":
        return f"🕐 {now.isoformat()}"
    elif fmt == "compact":
        return f"🕐 {now.strftime('%m/%d %H:%M')}"
    else:
        # "en_full" or unknown → English full format
        weekday = _WEEKDAY_EN[now.weekday()]
        return f"🕐 {now.strftime('%Y-%m-%d')} {weekday} {now.strftime('%H:%M')}"


# ---------------------------------------------------------------------------
# Static rule injection
# ---------------------------------------------------------------------------


def _inject_static_rules(ctx_cfg: dict, is_first_turn: bool) -> list[str]:
    """Extract static rules from context configuration.

    - context.rules: injected every turn.
    - context.rules_first_turn_only: injected only on the first turn.

    Returns list of rule strings.
    """
    rules: list[str] = []
    rules.extend(ctx_cfg.get("rules", []))
    if is_first_turn:
        rules.extend(ctx_cfg.get("rules_first_turn_only", []))
    return rules


# ---------------------------------------------------------------------------
# Debug mode helpers
# ---------------------------------------------------------------------------


def _debug_summary(
    modules: dict,
    parts: list[str],
    var_count: int = 0,
    config: dict | None = None,
    debug_context: dict | None = None,
) -> str:
    """Generate a human-readable injection summary for debug mode.

    Supports two modes based on config["debug"]["detail"]:
    - "compact" (default): Current concise format, backward compatible.
    - "detailed": Per-module expanded sub-lines with trigger details.

    Args:
        modules: Module enable/disable dict.
        parts: Injected parts list (for counting & analysis).
        var_count: Number of variance items selected.
        config: Full hermes-persona config (for detail mode resolution).
        debug_context: Dict with detailed context assembled by inject_context()
            for detailed mode. Contains fixed_signal_state, expression_vector_delta, etc.

    Returns:
        Formatted debug summary string.
    """
    # Determine detail mode from config
    detail = "compact"
    if config:
        detail = config.get("debug", {}).get("detail", "compact")
        if detail not in ("compact", "detailed"):
            detail = "compact"

    if detail == "detailed":
        return _detailed_summary(modules, parts, var_count, debug_context or {})

    # === Compact mode (current behavior, unchanged) ===
    lines = ["🔧 [Debug] Turn Summary:"]

    # ① Time
    if _is_enabled(modules, "time"):
        lines.append("  ① 🕐 Time injected")
    else:
        lines.append("  ① 🕐 Stopped")

    # ①b Weather
    if _is_enabled(modules, "weather"):
        weather_info = debug_context.get("weather", {})
        if any(p.startswith("🌤") for p in parts) or weather_info.get("injected") == "true":
            lines.append("  ① 🌤 Weather injected")
        else:
            lines.append("  ① 🌤 Not configured / API failed")
    else:
        lines.append("  ① 🌤 Stopped")

    # ② Static rules
    if _is_enabled(modules, "static_rules"):
        rule_count = _count_static_rules_in_parts(parts)
        lines.append(f"  ② 📜 {rule_count} static rules")
    else:
        lines.append("  ② 📜 Stopped")

    # ③ Dynamic
    if _is_enabled(modules, "dynamic"):
        dyn = modules.get("dynamic", {})
        if isinstance(dyn, dict):
            sub_parts = []
            for key in ("time_slots", "turn_stage", "keyword"):
                status = "on" if dyn.get(key, True) else "off"
                sub_parts.append(f"{key}: {status}")
            sub_status = " / ".join(sub_parts)
        else:
            sub_status = "on" if dyn else "off"
        lines.append(f"  ③ ⚡ {sub_status}")
    else:
        lines.append("  ③ ⚡ Stopped")

    # ④a Fixed signals
    fixed_hit = any(
        p.startswith("📏") or p.startswith("🎵")
        or (p.startswith("📊") and not p.startswith("📊 ["))
        for p in parts
    )
    lines.append(
        f"  ④a 📏⏱️ Fixed signals {'injected' if fixed_hit else 'not triggered'}"
    )

    # ④b Expression vector
    ev_hit = any("[Expression Vector]" in p for p in parts)
    if ev_hit:
        ev_part = next(p for p in parts if "[Expression Vector]" in p)
        match = re.search(r"\[Expression Vector\] (.+?) \|", ev_part)
        if match:
            lines.append(f"  ④b 📊 {match.group(1)}")
        else:
            lines.append("  ④b 📊 Injected")
    else:
        lines.append("  ④b 📊 Not enabled")

    # ④ Variance
    if _is_enabled(modules, "variance"):
        if var_count > 0:
            lines.append(f"  ④ 🎲 {var_count} items")
        else:
            lines.append("  ④ 🎲 0 items")
    else:
        lines.append("  ④ 🎲 Stopped")

    # ⑤ Memory
    if _is_enabled(modules, "memory"):
        lines.append("  ⑤ 🧠 Injected")
    else:
        lines.append("  ⑤ 🧠 Stopped")

    # ⑥ Kanban
    if _is_enabled(modules, "kanban"):
        kanban_status = _fmt_kanban_debug(parts)
        lines.append(f"  ⑥ 📋 {kanban_status}")
    else:
        lines.append("  ⑥ 📋 Stopped")

    return "\n".join(lines)


def _detailed_summary(
    modules: dict,
    parts: list[str],
    var_count: int,
    debug_context: dict,
) -> str:
    """Generate a detailed-format debug summary.

    Expected debug_context keys (assembled by inject_context):
        fixed_signals: {
            "message_length": {"triggered": bool, "length": int, "threshold": int},
            "reply_gap": {"enabled": bool, "triggered": bool, "last_reply": str|None,
                           "gap_minutes": float|None, "threshold_minutes": int},
            "daily_turn_count": {"triggered": bool, "count": int, "date": str},
        }
        expression_vector: {
            "dimensions": {
                name: {"old": float, "new": float, "delta": float,
                       "hit_keywords": list[str], "hit_count": int}
            },
            "turn_count": int,
            "enabled": bool,
        }
        variance: {
            "items": [
                {"name": str, "probability": float, "rolled": bool, "chosen": str|None}
            ],
            "total": int,
            "hits": int,
        }

    Args:
        modules: Module enable/disable dict.
        parts: Injected parts list (for counting & fallback display).
        var_count: Number of variance items selected (from _randomize_variance return).
        debug_context: Detailed state dict assembled by inject_context().

    Returns:
        Multi-line detailed debug summary string.
    """
    from locales import _t

    lines = [_t("debug.header")]

    # ① Time
    if _is_enabled(modules, "time"):
        lines.append(f"  ① 🕐 {_t('modules.time.injected')}")
    else:
        lines.append(f"  ① 🕐 {_t('modules.time.stopped')}")

    # ①b Weather
    if _is_enabled(modules, "weather"):
        weather_parts = [p for p in parts if p.startswith("🌤")]
        weather_info = debug_context.get("weather", {})
        if weather_parts or weather_info.get("injected") == "true":
            if weather_parts:
                lines.append(f"  ① 🌤 {weather_parts[0]}")
            else:
                lines.append("  ① 🌤 Injected (translate mode)")
            cache_state = weather_info.get("cache_state", "unknown")
            api_state = weather_info.get("api_state", "unknown")
            lines.append(f"      cache: {cache_state}")
            lines.append(f"      API: {api_state}")
        else:
            lines.append("  ① 🌤 Not configured / API failed")
    else:
        lines.append("  ① 🌤 Stopped")

    # ② Static rules
    if _is_enabled(modules, "static_rules"):
        static_rules = debug_context.get("static_rules", [])
        if static_rules:
            lines.append(f"  ② 📜 {len(static_rules)} static rules:")
            for r in static_rules:
                lines.append(f"     {r}")
        else:
            lines.append(f"  ② 📜 {_t('modules.static_rules', count=0)}")
    else:
        lines.append(f"  ② 📜 {_t('modules.static_rules.stopped')}")

    # ③ Dynamic
    if _is_enabled(modules, "dynamic"):
        dynamic_rules = debug_context.get("dynamic_rules", [])
        if dynamic_rules:
            lines.append(f"  ③ ⚡ {len(dynamic_rules)} dynamic rules triggered:")
            for r in dynamic_rules:
                lines.append(f"     {r}")
        else:
            lines.append("  ③ ⚡ No rules triggered")
    else:
        lines.append(f"  ③ ⚡ {_t('modules.dynamic.stopped')}")

    # ④a Fixed signals - detailed
    fs_context = debug_context.get("fixed_signals", {})
    _fmt_detailed_fixed_signals(lines, fs_context)

    # ④b Expression vector - detailed
    ev_context = debug_context.get("expression_vector", {})
    _fmt_detailed_expression_vector(lines, ev_context)

    # ④ Variance - detailed
    var_context = debug_context.get("variance", {})
    _fmt_detailed_variance(lines, var_context, modules)

    # ⑤ Memory
    if _is_enabled(modules, "memory"):
        lines.append(f"  ⑤ 🧠 {_t('modules.memory.injected')}")
    else:
        lines.append(f"  ⑤ 🧠 {_t('modules.memory.stopped')}")

    # ⑥ Kanban
    if _is_enabled(modules, "kanban"):
        kanban_status = _fmt_kanban_debug(parts)
        lines.append(f"  ⑥ 📋 {kanban_status}")
    else:
        lines.append(f"  ⑥ 📋 {_t('modules.kanban.stopped')}")

    return "\n".join(lines)


def _fmt_detailed_fixed_signals(lines: list[str], fs: dict) -> None:
    """Format fixed signals section for detailed debug output."""
    from locales import _t as _tl

    fs_enabled = bool(fs)  # non-empty means at least one signal configured
    if not fs_enabled:
        lines.append(f"  ④a 📏⏱️ {_tl('modules.fixed_signals.none')}")
        return

    total = 0
    triggered = 0

    # message_length
    ml = fs.get("message_length", {})
    if ml.get("visible", True):
        total += 1
        length = ml.get("length", 0)
        threshold = ml.get("threshold", 50)
        if ml.get("triggered", False):
            triggered += 1
            detail = _tl("signal.message_length.triggered", length=length, threshold=threshold)
        else:
            detail = _tl("signal.message_length.idle", length=length, threshold=threshold)
        lines.append(f"    📏 {detail}")

    # reply_gap
    rg = fs.get("reply_gap", {})
    if rg.get("enabled", False):
        total += 1
        if rg.get("triggered", False):
            triggered += 1
            gap = rg.get("gap_minutes", 0)
            threshold = rg.get("threshold_minutes", 30)
            detail = _tl("signal.reply_gap.triggered", gap=round(gap, 1), threshold=threshold)
        else:
            detail = _tl("signal.reply_gap.idle")
        lines.append(f"    🎵 {detail}")
        # Always show last_reply detail for reply_gap if available
        last_reply = rg.get("last_reply")
        if last_reply:
            gap_minutes = rg.get("gap_minutes", 0)
            threshold = rg.get("threshold_minutes", 30)
            detail_line = _tl(
                "signal.reply_gap.detail",
                last_reply=last_reply,
                gap=round(gap_minutes, 1),
                threshold=threshold,
            )
            lines.append(f"       {detail_line}")

    # daily_turn_count
    dc = fs.get("daily_turn_count", {})
    if dc.get("visible", True):
        total += 1
        count = dc.get("count", 0)
        if dc.get("triggered", False):
            triggered += 1
            detail = _tl("signal.daily_turn.triggered", count=count)
        else:
            detail = _tl("signal.daily_turn.idle", count=count)
        lines.append(f"    📊 {detail}")
        date = dc.get("date", "")
        if date:
            detail_line = _tl("signal.daily_turn.detail", date=date, count=count)
            lines.append(f"       {detail_line}")

    # Header line
    if total > 0:
        header = _tl("modules.fixed_signals.triggered", triggered=triggered, total=total)
        # Insert header line before the indented sub-lines
        insert_pos = len(lines)
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].startswith("    ④a") or lines[i].startswith("  ④a"):
                insert_pos = i
                break
        # If we didn't find an existing ④a line, append
        if insert_pos == len(lines):
            lines.append(f"  ④a 📏⏱️ {header}")
        else:
            lines[insert_pos] = f"  ④a 📏⏱️ {header}"


def _fmt_detailed_expression_vector(lines: list[str], ev: dict) -> None:
    """Format expression vector section for detailed debug output."""
    from locales import _t as _tl

    if not ev.get("enabled", False):
        lines.append(f"  ④b 📊 {_tl('modules.expression_vector.disabled')}")
        return

    turn_count = ev.get("turn_count", 0)
    header = _tl("modules.expression_vector", turn_count=turn_count)
    lines.append(f"  ④b 📊 {header}")

    dimensions = ev.get("dimensions", {})
    for dim_name in sorted(dimensions.keys()):
        dim = dimensions[dim_name]
        old_val = round(dim.get("old", 0))
        new_val = round(dim.get("new", 0))
        delta_val = dim.get("delta", new_val - old_val)
        sign = "+" if delta_val >= 0 else ""
        hit_keywords = dim.get("hit_keywords", [])
        hit_count = dim.get("hit_count", 0)
        decay_dims = dim.get("decay_dims", [])

        if old_val != new_val:
            base = f"  {dim_name}: {old_val}→{new_val} ({sign}{int(delta_val)})"
        else:
            base = f"  {dim_name}: {new_val}"

        if hit_keywords and hit_count > 0:
            kw_str = ", ".join(hit_keywords)
            base += f"  ← {_tl('modules.expression_vector.hit', keywords=kw_str, count=hit_count)}"
        elif decay_dims:
            base += f"  ← {_tl('modules.expression_vector.decay', dims=', '.join(decay_dims), count=hit_count)}"
        else:
            base += f"  ← {_tl('modules.expression_vector.no_hit')}"

        lines.append(base)


def _fmt_detailed_variance(lines: list[str], var_context: dict, modules: dict) -> None:
    """Format variance section for detailed debug output."""
    from locales import _t as _tl

    if not _is_enabled(modules, "variance"):
        lines.append(f"  ④ 🎲 {_tl('modules.variance.stopped')}")
        return

    items = var_context.get("items", [])
    if not items:
        lines.append(f"  ④ 🎲 {_tl('modules.variance.none')}")
        return

    hits = sum(1 for item in items if item.get("rolled", False))
    total = len(items)
    header = _tl("modules.variance.hit", hit=hits, total=total)
    lines.append(f"  ④ 🎲 {header}")

    for item in items:
        name = item.get("name", "unknown")
        prob = item.get("probability", 0.0)
        if item.get("rolled", False):
            chosen = item.get("chosen", "")
            detail = _tl("variance.hit", name=name, prob=prob, chosen=chosen)
            lines.append(f"    ✓ {detail}")
        else:
            detail = _tl("variance.miss", name=name, prob=prob)
            lines.append(f"    ✗ {detail}")


def _count_static_rules_in_parts(parts: list[str]) -> int:
    """Count items in parts produced by _inject_static_rules."""
    try:
        # Static rules are plain strings (no emoji prefix from time/variance/etc.)
        count = 0
        for part in parts:
            if not isinstance(part, str):
                continue
            # Skip parts that are clearly from other modules
            if part.startswith("🕐") or part.startswith("📝") or part.startswith("📋"):
                continue
            if part.startswith("🕐 [") or part.startswith("💬 ["):
                continue
            # Each static rule is a separate element in parts
            count += 1
        return count
    except Exception:
        return 0


def _fmt_dynamic_sub_status(dyn_dict) -> str:
    """Format dynamic subchannel status string for compact/debug display."""
    try:
        if not isinstance(dyn_dict, dict):
            return "on" if dyn_dict else "off"
        parts = []
        for key in ("time_slots", "turn_stage", "keyword"):
            status = "on" if dyn_dict.get(key, True) else "off"
            parts.append(f"{key}: {status}")
        return " / ".join(parts)
    except Exception:
        return "on"



def _fmt_kanban_debug(parts: list[str]) -> str:
    """Extract kanban items from parts and show summary."""
    try:
        for part in parts:
            if isinstance(part, str) and part.startswith("📋"):
                # Extract the first 2 lines after header
                lines = part.split("\n")
                items = [l.lstrip("- ").strip() for l in lines[1:] if l.startswith("- ")]
                if items:
                    return " / ".join(items[:2])
                return "No items"
        return "No data"
    except Exception:
        return "No data"


# ---------------------------------------------------------------------------
# Fixed signal helpers
# ---------------------------------------------------------------------------


def _message_length_hint(user_message: str, fixed_cfg: dict) -> str | None:
    """Check message length; inject a hint for short messages.

    Args:
        user_message: The user's current message text.
        fixed_cfg: fixed_signals config section.

    Returns:
        \"📏 Short message\" or None.
    """
    ml_cfg = fixed_cfg.get("message_length", {})
    if not ml_cfg.get("enabled", False):
        return None

    threshold = ml_cfg.get("threshold", 50)
    if not isinstance(threshold, (int, float)):
        threshold = 50

    if len(user_message) < threshold:
        return "📏 Short message"
    return None


def _reply_gap_hint(fixed_cfg: dict) -> tuple[str | None, float]:
    """Check reply gap; inject a welcome-back hint for long absences.

    Args:
        fixed_cfg: fixed_signals config section.

    Returns:
        (hint_text_or_None, now_timestamp)
    """
    rg_cfg = fixed_cfg.get("reply_gap", {})
    if not rg_cfg.get("enabled", False):
        return None, time.time()

    threshold_minutes = rg_cfg.get("threshold_minutes", 30)
    if not isinstance(threshold_minutes, (int, float)):
        threshold_minutes = 30

    now = time.time()
    rg_default = str(Path(__file__).resolve().parent / "state" / "reply_timing.json")
    raw_path = rg_cfg.get("storage_path", "") or rg_default
    storage_path = Path(raw_path).expanduser()

    hint = None
    try:
        if storage_path.is_file():
            data = json.loads(storage_path.read_text(encoding="utf-8"))
            last_reply_at = data.get("last_reply_at")
            if last_reply_at:
                gap_minutes = (now - float(last_reply_at)) / 60.0
                if gap_minutes > threshold_minutes:
                    hint = "🎵 Welcome back"
    except (json.JSONDecodeError, OSError, ValueError, TypeError):
        pass

    return hint, now


def _save_reply_timing(fixed_cfg: dict, now_ts: float) -> None:
    """Write last_reply_at back to disk.

    Args:
        fixed_cfg: fixed_signals config section.
        now_ts: Current timestamp (returned by _reply_gap_hint).
    """
    rg_cfg = fixed_cfg.get("reply_gap", {})
    if not rg_cfg.get("enabled", False):
        return

    rg_default = str(Path(__file__).resolve().parent / "state" / "reply_timing.json")
    raw_path = rg_cfg.get("storage_path", "") or rg_default
    storage_path = Path(raw_path).expanduser()

    try:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"last_reply_at": now_ts}
        storage_path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass


def _daily_turn_count_hint(fixed_cfg: dict, profile_path: str = "") -> str | None:
    """Check daily accumulated turn count; inject turn-count awareness signal.

    Daily turns accumulate across sessions (all messages within the same
    calendar day). Resets to zero on date change. The signal informs the
    persona of the day's interaction depth.

    Args:
        fixed_cfg: fixed_signals config section.
        profile_path: profile path for {profile} placeholder substitution.

    Returns:
        \"📊 Turn N today — …\" or None.
    """
    dc_cfg = fixed_cfg.get("daily_turn_count", {})
    if not dc_cfg.get("enabled", False):
        return None

    today_key = datetime.now().strftime("%Y-%m-%d")
    dc_default = str(Path(__file__).resolve().parent / "state" / "daily_turn_count.json")
    raw_path = dc_cfg.get("storage_path", "") or dc_default
    if profile_path:
        raw_path = raw_path.replace("{profile}", str(profile_path))
    storage_path = Path(raw_path).expanduser()

    # Read or initialise
    data: dict = {"date": today_key, "count": 0}

    # Old default path fallback (SPEC 4.3): try reading from old default path
    load_path = storage_path
    if not load_path.is_file():
        _OLD_DEFAULT_TEMPLATE = "~/.hermes/profiles/{profile}/state/daily_turn_count.json"
        old_default = Path(_OLD_DEFAULT_TEMPLATE.replace("{profile}", profile_path or "")).expanduser()
        if old_default.is_file():
            load_path = old_default

    try:
        if load_path.is_file():
            saved = json.loads(load_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("date") == today_key:
                data = saved
            # Date changed → auto reset
    except (json.JSONDecodeError, OSError):
        pass

    # Increment
    data["count"] = data.get("count", 0) + 1

    # Persist
    try:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        storage_path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass

    count = data["count"]
    thresholds = dc_cfg.get("thresholds", {"morning": 10, "familiar": 50})

    if count <= thresholds.get("morning", 10):
        return f"📊 Turn {count} today"
    elif count <= thresholds.get("familiar", 50):
        return f"📊 Turn {count} today"
    else:
        return f"📊 Turn {count} today — deep companionship day"


# ---------------------------------------------------------------------------
# Memory & Kanban helpers
# ---------------------------------------------------------------------------


def _recall_memories(user_message: str, mem_cfg: dict) -> str | None:
    """Recall relevant memories from an external memory API.

    Args:
        user_message: The user's current message (used as query).
        mem_cfg: Memory configuration dict with keys:
            - enabled (bool): must be True.
            - api_url (str): POST endpoint URL.
            - max_results (int): max memories to fetch (default 3).

    Returns:
        Formatted memory string or None on any failure (graceful degradation).
    """
    if not mem_cfg.get("enabled") or not mem_cfg.get("api_url"):
        return None

    try:
        import httpx
    except ImportError:
        return None

    try:
        api_url = mem_cfg["api_url"]
        max_results = mem_cfg.get("max_results", 3)
        resp = httpx.post(
            api_url,
            json={"query": user_message, "limit": max_results},
            timeout=3,
        )
        if resp.status_code != 200:
            return None

        results = resp.json().get("results")
        if not results:
            return None

        # Truncate each result to 120 chars and add bullet prefix
        items = [f"- {str(r)[:120]}" for r in results]
        return "📝 Relevant memories:\n" + "\n".join(items)
    except Exception:
        return None


def _read_kanban(kanban_path: str, label: str) -> str | None:
    """Read project kanban status from the filesystem.

    Scans *kanban_path* for ``*.md`` files, reads each file and extracts the
    first line containing ``"priority:"``. Results are formatted as:

        \"- {filename}: {priority_line}\"

    At most 5 items are returned.  Every I/O or parsing error is caught and
    results in graceful degradation (returns ``None``).

    Args:
        kanban_path: Filesystem path to the kanban directory.
        label: Section header text.  When empty, defaults to ``\"📋 Project status:\"``.

    Returns:
        Formatted kanban section string or ``None`` when there is nothing to
        inject.
    """
    if not kanban_path:
        return None

    try:
        kb = Path(kanban_path)
        if not kb.is_dir():
            return None

        md_files = sorted(kb.glob("*.md"))
        if not md_files:
            return None

        items: list[str] = []
        for md_file in md_files:
            if len(items) >= 5:
                break
            try:
                # Empty file → split yields [""] → "" → skip
                first_line = md_file.read_text(encoding="utf-8").split("\n")[0].strip()
                if "priority:" in first_line.lower():
                    items.append(f"- {md_file.stem}: {first_line}")
            except OSError:
                continue

        if not items:
            return None

        header = label or "📋 Project status:"
        return header + "\n" + "\n".join(items)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Narrative assembly (translate mode)
# ---------------------------------------------------------------------------


def _assemble_narrative(
    weekday: str,
    current_time: str,
    time_slot_desc: str,
    weather_desc: str | None,
    today_turn: int,
    turn_stage_hint: str | None,
    top3: list[tuple[str, float, str]],
    variance_items: list[str],
    fixed_rules: list[str],
) -> str:
    """Assemble scattered module injection data into a fluent natural-language directive.

    Each data source is independent; missing items are gracefully skipped.
    When weather_desc is None, no weather paragraph is output.
    """
    lines: list[str] = []

    # ── ① Time awareness + time-slot rules + weather ──
    time_line = f"Current time: {weekday}, {current_time}."
    if weather_desc:
        time_line += f" Local weather: {weather_desc}."
    if time_slot_desc:
        time_line += f" {time_slot_desc}"
    lines.append(time_line)

    # ── ② Turn tracking + turn stage ──
    if today_turn > 0:
        turn_line = f"This is turn {today_turn} of today's conversation."
        if turn_stage_hint:
            turn_line += f" {turn_stage_hint}."
        lines.append(turn_line)

    # ── ③ Expression vector top 3 narrative ──
    if top3:
        top_labels = [f"{label} ({trend})" for label, _, trend in top3]
        lines.append(f"The user's current state is {', '.join(top_labels)}.")

    # ── ④ Random variance (rolled items) — pass through; items are already complete sentences ──
    if variance_items:
        for item in variance_items:
            clean = _clean_variance_item(item)
            lines.append(clean)

    # ── ⑤ Fixed rules (natural closing) ──
    if fixed_rules:
        rules_text = "; ".join(fixed_rules)
        lines.append(rules_text + ".")

    return "\n\n".join(lines)


def _clean_variance_item(item: str) -> str:
    """Strip emoji prefix; keep the rest as-is."""
    cleaned = item
    for prefix in ("🦊 ", "💬 ", "📊 ", "🌿 ", "💎 ", "🌙 "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    return cleaned.strip()





# ---------------------------------------------------------------------------
# Main entry point: inject_context()
# ---------------------------------------------------------------------------


def inject_context(
    session_id: str,
    user_message: str,
    conversation_history: list[dict],
    is_first_turn: bool,
    model: str,
    platform: str,
    **kwargs,
) -> dict | None:
    """Assemble and return the full persona context for this turn.

    Called by the Hermes runtime on every pre_llm_call hook.

    Injection order (immutable, per spec D2):
        1.  Time context
        1b. Weather context (Open-Meteo API + file cache)
        2.  Static rules (context.rules + rules_first_turn_only)
        3.  Dynamic rules (time slots + turn stages + keyword)
        4a. Fixed signals (message_length + reply_gap + daily_turn_count)
        4b. Expression vector (multi-dimensional topic tracking)
        4.  Random variance
        5.  Memory recall
        6.  Kanban status (first-turn only)
        7.  Debug summary (appended to LLM output via transform_llm_output hook)

    Returns {"context": "<assembled string>"} or None when there is nothing
    to inject.
    """
    try:
        config = _load_config()
        modules = _resolve_modules(config)
        parts: list[str] = []

        # ── translate mode: extract time variables early ──
        _now = datetime.now()
        _weekday_en = _WEEKDAY_EN[_now.weekday()]
        _current_time = _now.strftime("%H:%M")

        # ── Determine translate mode ──
        _translate_mode = _is_enabled(modules, "translate")

        # ── Blacklist filter: non-conversation sources get time only ──
        _sources_blacklist = modules.get("sources_blacklist", [])
        if platform in _sources_blacklist:
            if _is_enabled(modules, "time"):
                return {"context": f"🕐 Time: {_weekday_en}, {_current_time}"}
            return None

        # translate mode data containers
        _time_slot_desc = ""
        _turn_stage_hint = None
        _today_turn = 0
        _top3: list[tuple[str, float, str]] = []
        _variance_items: list[str] = []
        _filtered_rules: list[str] = []
        _weather_desc: str | None = None

        # 1. Time context
        if _is_enabled(modules, "time"):
            time_cfg = config.get("time", {})
            if _translate_mode:
                # translate mode: time already extracted from _now above; skip formatted injection
                pass
            else:
                fmt = time_cfg.get("format", "en_full")
                parts.append(_time_context(fmt))

        # 1b. Weather context
        if _is_enabled(modules, "weather"):
            weather_cfg = config.get("weather", {})
            if _translate_mode:
                _weather_desc = _weather_context_for_narrative(weather_cfg)
            else:
                weather_text = _weather_context(weather_cfg)
                if weather_text:
                    parts.append(weather_text)

        # 2. Static rules
        static_rules: list[str] = []
        if _is_enabled(modules, "static_rules"):
            ctx_cfg = config.get("context", {})
            static_rules = _inject_static_rules(ctx_cfg, is_first_turn)
            if _translate_mode:
                _filtered_rules = list(static_rules)
            else:
                parts.extend(static_rules)

        # 3. Dynamic rules (subchannel-controllable)
        turn_count = len(conversation_history or []) // 2  # ← early, reused by ④b
        dynamic_rules: list[str] = []
        if _has_any_dynamic(modules):
            dynamic_cfg = config.get("dynamic", {})
            if _translate_mode:
                dyn_mod = modules.get("dynamic", {})
                if dyn_mod is None or not isinstance(dyn_mod, dict):
                    dyn_mod = {}
                if dyn_mod.get("time_slots", True):
                    _time_slot_desc = _get_time_slot_desc(
                        dynamic_cfg.get("time_slots", {})
                    )
                # turn_stage uses daily accumulated turn count, calculated after _today_turn
            else:
                dynamic_rules = _select_dynamic_rules(
                    dynamic_cfg,
                    user_message,
                    is_first_turn,
                    turn_count,
                    modules=modules.get("dynamic", {}),
                )
                parts.extend(dynamic_rules)

        # ─── ④a Fixed signals ────────────────────────────
        debug_fs: dict[str, dict] = {}
        if _is_enabled(modules, "fixed_signals"):
            fixed_cfg = config.get("fixed_signals", {})

            if _translate_mode:
                # translate mode: extract today_turn raw value, maintain side effects
                turn_hint = _daily_turn_count_hint(
                    fixed_cfg, profile_path=kwargs.get("profile_path", "")
                )
                if turn_hint:
                    _m = re.search(r"Turn (\d+) today", turn_hint)
                    if _m:
                        _today_turn = int(_m.group(1))
                # Use daily accumulated turn count to calculate turn stage (not session turn count)
                dyn_mod = modules.get("dynamic", {})
                turn_stage_on = dyn_mod.get("turn_stage", True) if isinstance(dyn_mod, dict) else bool(dyn_mod)
                if turn_stage_on:
                    _turn_stage_hint = _get_turn_stage_hint(
                        config.get("dynamic", {}).get("turn_stage", {}),
                        is_first_turn,
                        _today_turn,
                    )
                # translate mode also needs to save reply_timing
                gap_hint, now_ts = _reply_gap_hint(fixed_cfg)
                _save_reply_timing(fixed_cfg, now_ts)
            else:
                hint = _message_length_hint(user_message or "", fixed_cfg)
                if hint:
                    parts.append(hint)

                gap_hint, now_ts = _reply_gap_hint(fixed_cfg)
                if gap_hint:
                    parts.append(gap_hint)
                _save_reply_timing(fixed_cfg, now_ts)

                turn_hint = _daily_turn_count_hint(fixed_cfg, profile_path=kwargs.get("profile_path", ""))
                if turn_hint:
                    parts.append(turn_hint)

            # ─── debug_context: capture fixed signal state for detailed mode ───
            # message_length
            ml_cfg = fixed_cfg.get("message_length", {})
            if ml_cfg.get("enabled", False):
                ml_threshold = ml_cfg.get("threshold", 50)
                msg_len = len(user_message or "")
                debug_fs["message_length"] = {
                    "visible": True,
                    "triggered": msg_len < ml_threshold,
                    "length": msg_len,
                    "threshold": ml_threshold,
                }
            # reply_gap
            rg_cfg = fixed_cfg.get("reply_gap", {})
            if rg_cfg.get("enabled", False):
                rg_threshold = rg_cfg.get("threshold_minutes", 30)
                rg_last_reply = None
                rg_gap = None
                rg_triggered = False
                try:
                    rg_dbg_default = str(Path(__file__).resolve().parent / "state" / "reply_timing.json")
                    rg_path = Path(rg_cfg.get("storage_path", "") or rg_dbg_default).expanduser()
                    if rg_path.is_file():
                        rg_data = json.loads(rg_path.read_text(encoding="utf-8"))
                        last_ts = rg_data.get("last_reply_at")
                        if last_ts:
                            rg_gap = (time.time() - float(last_ts)) / 60.0
                            rg_triggered = rg_gap > rg_threshold
                            rg_last_reply = datetime.fromtimestamp(float(last_ts)).strftime("%Y-%m-%d %H:%M:%S")
                except (json.JSONDecodeError, OSError, ValueError, TypeError):
                    pass
                debug_fs["reply_gap"] = {
                    "enabled": True,
                    "triggered": rg_triggered,
                    "last_reply": rg_last_reply,
                    "gap_minutes": round(rg_gap, 1) if rg_gap is not None else None,
                    "threshold_minutes": rg_threshold,
                }
            # daily_turn_count
            dc_cfg = fixed_cfg.get("daily_turn_count", {})
            if dc_cfg.get("enabled", False):
                dc_count = 0
                dc_date = datetime.now().strftime("%Y-%m-%d")
                try:
                    dc_default_dbg = str(Path(__file__).resolve().parent / "state" / "daily_turn_count.json")
                    dc_path_raw = dc_cfg.get("storage_path", "") or dc_default_dbg
                    dc_profile = kwargs.get("profile_path", "")
                    if dc_profile:
                        dc_path_raw = dc_path_raw.replace("{profile}", str(dc_profile))
                    dc_path = Path(dc_path_raw).expanduser()
                    if dc_path.is_file():
                        dc_data = json.loads(dc_path.read_text(encoding="utf-8"))
                        if isinstance(dc_data, dict) and dc_data.get("date") == dc_date:
                            dc_count = dc_data.get("count", 0)
                except (json.JSONDecodeError, OSError):
                    pass
                debug_fs["daily_turn_count"] = {
                    "visible": True,
                    "triggered": True,
                    "count": dc_count,
                    "date": dc_date,
                }
        # ──────────────────────────────────────────────────

        # ─── ④b Expression vector (FuzzyUtility) with delta capture ──
        ev_cfg = config.get("expression_vector", {})
        debug_ev = {"enabled": False, "turn_count": 0, "dimensions": {}}
        if _is_enabled(modules, "expression_vector") and ev_cfg.get("enabled", False):
            try:
                profile = kwargs.get("profile_path", "")
                ev = _ExpressionVector(ev_cfg, profile_path=profile)
                ev.load()
                # Capture snapshot BEFORE any modification
                snapshot_before = dict(ev.vectors)
                if not _is_background_message(user_message or ""):
                    ev.update(user_message or "", session_id)
                # Record delta information from snapshot_before → current
                msg_lower = (user_message or "").lower()
                debug_ev["enabled"] = True
                debug_ev["turn_count"] = turn_count
                for dim_name in sorted(ev.dimensions.keys()):
                    old_val = snapshot_before.get(dim_name, 0.0)
                    new_val = ev.vectors.get(dim_name, 0.0)
                    delta = new_val - old_val
                    hit_keywords = []
                    hit_count = 0
                    decay_dims = []
                    for kw in ev.dimensions.get(dim_name, []):
                        if kw and kw.lower() in msg_lower:
                            hit_keywords.append(kw)
                            hit_count += 1
                    if not hit_keywords and delta != 0:
                        decay_dims.append(dim_name)
                    debug_ev["dimensions"][dim_name] = {
                        "old": old_val,
                        "new": new_val,
                        "delta": delta,
                        "hit_keywords": hit_keywords,
                        "hit_count": hit_count,
                        "decay_dims": decay_dims if not hit_keywords else [],
                    }
                ev.save()
                if _translate_mode:
                    _top3 = ev.top3(n=3, trend=True)
                else:
                    parts.append(ev.format_inject(turn_count))
            except Exception:
                pass  # fail-open: expression vector failure does not block subsequent injection
        # ──────────────────────────────────────────────────

        # 4. Random variance
        var_count = 0
        var_results = []
        if _is_enabled(modules, "variance"):
            var_results = _randomize_variance(config.get("variance", {}))
            if _translate_mode:
                _variance_items = list(var_results)
            else:
                parts.extend(var_results)
                var_count = len(var_results)

        # ─── debug_context: capture variance item states ───
        var_context_items = []
        if _is_enabled(modules, "variance"):
            var_cfg = config.get("variance", {})
            if isinstance(var_cfg, dict):
                for category, cat_cfg in var_cfg.items():
                    if not isinstance(cat_cfg, dict):
                        continue
                    prob = cat_cfg.get("probability", 0.5)
                    if not isinstance(prob, (int, float)):
                        prob = 0.5
                    elif not (0.0 <= prob <= 1.0):
                        prob = 0.5
                    # Check if this category's result is in the recently added var_results
                    matched = False
                    chosen_variant = None
                    for vr in var_results:
                        if isinstance(vr, str) and (category in vr or any(
                            isinstance(v, str) and v in vr for v in cat_cfg.get("variants", [])
                        )):
                            matched = True
                            chosen_variant = vr
                            break
                    var_context_items.append({
                        "name": category,
                        "probability": prob,
                        "rolled": matched,
                        "chosen": chosen_variant,
                    })
        # ──────────────────────────────────────────────────

        # 5. Memory recall
        if _is_enabled(modules, "memory"):
            mem_cfg = config.get("memory", {})
            memories = _recall_memories(user_message, mem_cfg)
            if memories is not None:
                parts.append(memories)

        # 6. Kanban status (first-turn only)
        if is_first_turn and _is_enabled(modules, "kanban"):
            project_cfg = config.get("project", {})
            kanban = _read_kanban(
                project_cfg.get("kanban_path", ""),
                project_cfg.get("label", ""),
            )
            if kanban is not None:
                parts.append(kanban)

        # ── translate assembly ──
        if _translate_mode:
            narrative = _assemble_narrative(
                weekday=_weekday_en,
                current_time=_current_time,
                time_slot_desc=_time_slot_desc,
                weather_desc=_weather_desc,
                today_turn=_today_turn,
                turn_stage_hint=_turn_stage_hint,
                top3=_top3,
                variance_items=_variance_items,
                fixed_rules=_filtered_rules,
            )
            parts.insert(0, narrative)

        # Record non-debug content count before debug injection
        non_debug_count = len(parts)

        # Collect weather debug state (for debug summary)
        weather_debug: dict[str, str] = {}
        if _is_enabled(modules, "weather"):
            weather_cfg = config.get("weather", {})
            location = weather_cfg.get("location", "").strip()
            if not location:
                weather_debug = {"cache_state": "not configured", "api_state": "-", "injected": "false"}
            else:
                # translate mode weather is in _weather_desc, non-translate in parts
                weather_injected = any(p.startswith("🌤") for p in parts) or (
                    _translate_mode and _weather_desc is not None
                )
                if weather_injected:
                    from weather import _read_cache, _should_refresh
                    cache = _read_cache()
                    if _should_refresh(cache, weather_cfg, location):
                        weather_debug = {
                            "cache_state": "expired - refreshing" if cache else "no cache - creating",
                            "api_state": "called",
                            "injected": "true",
                        }
                    else:
                        weather_debug = {
                            "cache_state": "valid - skipped",
                            "api_state": "not called",
                            "injected": "true",
                        }
                else:
                    weather_debug = {
                        "cache_state": "API failed",
                        "api_state": "failed",
                        "injected": "false",
                    }

        # 7. Debug summary → stored to _PENDING_DEBUG_BLOCK, appended by transform_llm_output
        global _PENDING_DEBUG_BLOCK
        _PENDING_DEBUG_BLOCK = None
        debug_val = modules.get("debug", "<missing>")
        if _is_enabled(modules, "debug"):
            debug_context = {
                "fixed_signals": debug_fs,
                "expression_vector": debug_ev,
                "variance": {"items": var_context_items},
                "weather": weather_debug,
                "static_rules": static_rules,
                "dynamic_rules": dynamic_rules,
            }
            _PENDING_DEBUG_BLOCK = f"""\n\n---\n{_debug_summary(
                modules, parts,
                var_count=var_count,
                config=config,
                debug_context=debug_context,
            )}"""
            if _translate_mode:
                _PENDING_DEBUG_BLOCK += f"\n\n🔮 [Narrative result]:\n{narrative}"
            _trace("inject_context", f"SET debug={debug_val!r} pending={len(_PENDING_DEBUG_BLOCK)} chars")
        else:
            _trace("inject_context", f"SKIP debug={debug_val!r} enabled={_is_enabled(modules, 'debug')} config_root={'set' if _config._CONFIG_ROOT else 'None'}")

        if non_debug_count == 0:
            return None
        return {"context": "\n\n".join(parts)}
    except Exception:
        # Never let persona injection block the agent's normal flow
        traceback.print_exc()
        return None


def transform_llm_output(
    response_text: str,
    session_id: str = "",
    model: str = "",
    platform: str = "",
    **kwargs,
) -> str | None:
    """transform_llm_output hook: append the debug block to the LLM response.

    When debug is enabled during the pre_llm_call phase, _PENDING_DEBUG_BLOCK
    is set; this hook appends it to the end of the LLM response and clears it.

    Returns:
        The complete text with debug block appended, or None (no debug block → no modification).
    """
    global _PENDING_DEBUG_BLOCK
    try:
        if _PENDING_DEBUG_BLOCK:
            result = response_text + _PENDING_DEBUG_BLOCK
            _trace("transform_llm_output", f"FOUND pending={len(_PENDING_DEBUG_BLOCK)} chars → appended")
            _PENDING_DEBUG_BLOCK = None
            return result
        _trace("transform_llm_output", "MISS pending is None")
        return None
    except Exception:
        return None
