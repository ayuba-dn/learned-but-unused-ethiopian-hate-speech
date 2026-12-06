# -*- coding: utf-8 -*-
"""Provider-agnostic LLM access for the curation phase, with reasoning enabled.

One thin adapter per provider (Google / Anthropic / OpenAI) behind a single
`complete(model_key, system, user)` call, plus a MODELS registry mapping a
logical curator name to (provider, model_id, reasoning tier).

Reasoning is REQUIRED for this task (judging cultural depth), so every curator
runs with explicit, comparable reasoning. The three vendors expose reasoning
through different controls, so we align them on each vendor's **"high"** tier —
the deepest setting all three share (see REASONING.md for the full rationale):

  - Gemini 3.1 Pro   -> thinking_config.thinking_level = "high"   (google-genai)
  - Claude Sonnet 4.6 -> adaptive thinking + output_config.effort = "high"
  - GPT-5.4          -> reasoning_effort = "high"

`selftest()` pings every model with reasoning on and, on failure, lists the
provider's available models so the id can be fixed.

    python src/providers.py           # run the connectivity self-test
"""

import config

# Logical curator name -> provider, model id, and reasoning tier.
# REASONING is the single fairness knob; each adapter maps it to that vendor's
# native control (see module docstring / REASONING.md).
REASONING = "high"
MODELS = {
    'gemini_3_1_pro':    {'provider': 'google',    'model_id': 'gemini-3.1-pro-preview', 'reasoning': REASONING},
    'claude_sonnet_4_6': {'provider': 'anthropic', 'model_id': 'claude-sonnet-4-6',      'reasoning': REASONING},
    'gpt_5_4':           {'provider': 'openai',    'model_id': 'gpt-5.4',                 'reasoning': REASONING},
    # DeepSeek via its OpenAI-compatible endpoint. 'deepseek-chat' points to the current
    # flagship chat model (V4.1-Flash generation); use 'deepseek-reasoner' for the R-series.
    'deepseek_v4_1':     {'provider': 'deepseek',  'model_id': 'deepseek-chat',            'reasoning': REASONING},
    # Local open-weight models via Ollama's OpenAI-compatible endpoint (localhost:11434).
    'qwen3_8_27b':       {'provider': 'ollama',    'model_id': 'qwen3.8:27b',              'reasoning': REASONING},
    'gemma4_12b':        {'provider': 'ollama',    'model_id': 'gemma4:12b',               'reasoning': REASONING},
    'aya_expanse_8b':    {'provider': 'ollama',    'model_id': 'aya-expanse:8b',           'reasoning': REASONING},
    'gemma3_27b':        {'provider': 'ollama',    'model_id': 'gemma3:27b',               'reasoning': REASONING},
    'llama3_1_8b':       {'provider': 'ollama',    'model_id': 'llama3.1:8b',              'reasoning': REASONING},
    'mistral_nemo_12b':  {'provider': 'ollama',    'model_id': 'mistral-nemo:12b',         'reasoning': REASONING},
}

_FAMILY = {'google': 'gemini', 'anthropic': 'claude', 'openai': 'gpt', 'deepseek': 'deepseek', 'ollama': ''}


# --- lazy client builders (only construct what we use) ---
def _google_client():
    from google import genai
    return genai.Client(api_key=config.GOOGLE_API_KEY)


def _anthropic():
    import anthropic
    return anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)


def _openai():
    from openai import OpenAI
    return OpenAI(api_key=config.OPENAI_API_KEY)


def _deepseek():
    # DeepSeek exposes an OpenAI-compatible API; reuse the OpenAI SDK with its base_url.
    from openai import OpenAI
    return OpenAI(api_key=config.DEEPSEEK_API_KEY, base_url=config.DEEPSEEK_BASE_URL)


def _ollama():
    # Local Ollama server, OpenAI-compatible endpoint; api_key is a required-but-ignored placeholder.
    from openai import OpenAI
    return OpenAI(api_key="ollama", base_url=getattr(config, "OLLAMA_BASE_URL", "http://localhost:11434/v1"))


def call(model_key, system, user, max_tokens=4096):
    """Run one reasoning-enabled completion and return text + token usage.

    Returns {'text', 'input_tokens', 'output_tokens', 'model_id'}. output_tokens
    includes reasoning/thinking tokens (billed as output). max_tokens must be
    generous — these are thinking models that spend output tokens before the
    visible answer.
    """
    spec = MODELS[model_key]
    provider, model_id, reasoning = spec['provider'], spec['model_id'], spec['reasoning']

    if provider == 'google':
        from google.genai import types
        client = _google_client()
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            max_output_tokens=max_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=reasoning),
        )
        resp = client.models.generate_content(model=model_id, contents=user, config=cfg)
        um = getattr(resp, 'usage_metadata', None)
        cin = getattr(um, 'prompt_token_count', 0) or 0
        cout = (getattr(um, 'candidates_token_count', 0) or 0) + (getattr(um, 'thoughts_token_count', 0) or 0)
        return {'text': resp.text, 'input_tokens': cin, 'output_tokens': cout, 'model_id': model_id}

    if provider == 'anthropic':
        # Adaptive thinking + effort; no temperature (incompatible with thinking).
        client = _anthropic()
        resp = client.messages.create(
            model=model_id, max_tokens=max_tokens,
            system=system, messages=[{"role": "user", "content": user}],
            thinking={"type": "adaptive"},
            output_config={"effort": reasoning},
        )
        text = "".join(b.text for b in resp.content if getattr(b, 'type', None) == 'text')
        u = resp.usage
        return {'text': text, 'input_tokens': getattr(u, 'input_tokens', 0) or 0,
                'output_tokens': getattr(u, 'output_tokens', 0) or 0, 'model_id': model_id}

    if provider in ('openai', 'deepseek', 'ollama'):
        client = {'openai': _openai, 'deepseek': _deepseek, 'ollama': _ollama}[provider]()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        # Try the reasoning-model signature first, then progressively fall back for
        # endpoints (e.g. DeepSeek chat) that don't accept reasoning_effort / max_completion_tokens.
        for kw in ({'reasoning_effort': reasoning, 'max_completion_tokens': max_tokens},
                   {'reasoning_effort': reasoning},
                   {'max_tokens': max_tokens},
                   {}):
            try:
                resp = client.chat.completions.create(model=model_id, messages=messages, **kw)
                break
            except Exception as e:
                last = e
        else:
            raise last
        u = getattr(resp, 'usage', None)
        return {'text': resp.choices[0].message.content,
                'input_tokens': getattr(u, 'prompt_tokens', 0) or 0,
                'output_tokens': getattr(u, 'completion_tokens', 0) or 0, 'model_id': model_id}

    raise ValueError(f"unknown provider: {provider}")


def complete(model_key, system, user, max_tokens=4096):
    """Convenience wrapper returning only the text (used by the self-test)."""
    return call(model_key, system, user, max_tokens)['text']


def list_models(provider):
    """List model ids available to the configured key for a provider."""
    if provider == 'google':
        return [m.name for m in _google_client().models.list()]
    if provider == 'anthropic':
        return [m.id for m in _anthropic().models.list().data]
    if provider == 'openai':
        return [m.id for m in _openai().models.list().data]
    raise ValueError(provider)


def selftest():
    """Ping every registered model WITH reasoning on; surface ids on failure."""
    print("=== Curator API self-test (reasoning enabled) ===")
    results = {}
    for key, spec in MODELS.items():
        print(f"\n[{key}]  provider={spec['provider']}  model_id={spec['model_id']}  reasoning={spec['reasoning']}")
        try:
            out = complete(key, "You are a connectivity test.",
                           "Reply with exactly: OK", max_tokens=4096)
            print(f"  PING OK -> {(out or '').strip()[:40]!r}")
            results[key] = True
        except Exception as e:
            print(f"  PING FAILED: {type(e).__name__}: {str(e)[:240]}")
            results[key] = False
            try:
                fam = _FAMILY[spec['provider']]
                cand = sorted(m for m in list_models(spec['provider']) if fam in m.lower())
                print(f"  available {fam} models ({len(cand)}): {cand[:25]}")
            except Exception as e2:
                print(f"  could not list models: {type(e2).__name__}: {str(e2)[:150]}")
    print("\n=== summary ===")
    for key, ok in results.items():
        print(f"  {key:18} {'OK' if ok else 'FAILED'}")
    return results


if __name__ == "__main__":
    selftest()
