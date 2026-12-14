"""Extract reported language-model latency for mission diagnostic events."""


def model_timing(response):
    output = {}
    for name, part in (
        ('interpret', response.get('interpret_response', {})),
        ('scope', response.get('scope_response', {})),
        ('draft', response),
        ('interpret_recovery', response.get('interpret_recovery', {}).get('response', {})),
        ('repair', response.get('repair_response', {})),
        ('initial_review', response.get('initial_review_response', {})),
        ('review', response.get('review_response', {})),
    ):
        timing = part.get('timing', {})
        if not timing:
            continue
        values = {k: timing.get(k) for k in ('prompt_eval_count', 'eval_count')}
        for src, dest in (
            ('load_duration', 'load_s'),
            ('prompt_eval_duration', 'prompt_s'),
            ('eval_duration', 'generation_s'),
        ):
            value = timing.get(src)
            if isinstance(value, (int, float)):
                values[dest] = round(value / 1e9, 4)
        if values.get('generation_s', 0) > 0 and isinstance(values.get('eval_count'), (int, float)):
            values['tokens_per_s'] = round(values['eval_count'] / values['generation_s'], 2)
        output[name] = values
    return output
