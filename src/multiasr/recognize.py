"""Apply the recommended dev-fast-v1 rules to new waveforms without dataset access."""
from collections import Counter

from experiments import asr4_fast_decode as fast, asr4_fast_probe as probes
from experiments import asr4_fast_quantity as quantity, asr4_fast_select as select
from experiments import asr4_fast_stress as stress, asr4_fast_padding as padding
from experiments import asr4_cascade_eval as cascade, asr4_cascade_quantity
from experiments import asr4_floor_demand as demand, asr4_short_cache
from experiments.asr4_challenger_score import IDENTITY
from experiments.asr4_viewer_adapter import adapt
from src.audio.extract import read_json
from .short_voice import needs_check, needs_site_check, refine
from .short_consensus import needs_contrast, reconcile
from .team_terms import needs_terms, resolve_terms
from .accent_terms import needs_accent, resolve_accent
from .radio import needs_relisten, resolve_radio
from .short_reports import finish_short
from .compact_calls import finish_compact
from .rapid_calls import finish_rapid
from .acoustic import finish_acoustic
from .phonetic_calls import finish_dialogue


def _speed(wave, n, cpu, prior):
    score, _, transcribe = cpu

    def views(samples):
        result = {}
        for view in stress.VIEWS:
            x, free = transcribe(stress.variant(samples, view))
            result[view] = dict(free=free, scores=score(x, n))
        return result

    first = views(wave)
    cut = padding.retry(wave, stress.vote(first, prior, n))
    return dict(views=first, prior=prior, retry=views(wave[cut:]) if cut else {})


def recognize(rows, waves, models):
    """Return whole captions in input order. The model interface receives no player or map state."""
    if len(rows) != len(waves) or len({(r["match"], r["id"]) for r in rows}) != len(rows):
        raise ValueError("Unpaired or duplicate audio clips")
    if not rows:
        return [], {}
    identities = [{k: r[k] for k in IDENTITY} for r in rows]
    recipe = read_json(asr4_short_cache.PLAN)["recipes"]["focused"]
    index, requests = {}, {}
    free_decodes = [{} for _ in rows]

    def remember(i, key, text):
        r = identities[i]
        if not isinstance(text, str):
            raise ValueError("Invalid model response")
        index[key, r["match"], r["id"]] = r["sha256"], r["duration_ms"], text

    def decode(jobs, arm):
        active = {key: ids for key, ids in jobs.items() if ids}
        replies = models.decode(waves, active, arm) if active else {}
        if replies.keys() != active.keys():
            raise ValueError("Incomplete recognition streams")
        streams = {}
        for key, ids in jobs.items():
            requests[key] = len(ids)
            clips = []
            for i, raw in zip(ids, replies.get(key, []), strict=True):
                remember(i, key, raw)
                free_decodes[i][key] = raw
                clips.append(dict(identities[i], raw_text=raw))
            streams[key] = fast.bench.align(identities, ids, clips)
        return streams

    pair = list(decode(fast.pair_jobs(rows), "common").values())
    small = fast.common.KEY
    third = decode({small: fast.small_jobs(pair)}, "common")[small]
    primary = fast.common.reconstruct(pair, third)
    jobs = {k: v for k, v in fast.extra_jobs(primary, recipe).items() if v}
    routed = decode(jobs, "routed")
    prepared = cascade.prepare(primary, pair, third, routed, recipe, jobs)
    tasks = prepared[-1]
    needed = Counter(key for keys, _ in tasks for key in keys)
    requests.update(needed)
    cpu, prior = models.cpu(bool(needed["free"]), bool(needed["ctc"])) if needed else ((None,) * 3, {})
    items = demand.response(waves, tasks, *cpu)
    for i, item in enumerate(items):
        for key, raw in item.get("ctc", {}).items():
            remember(i, key, raw)
        for j, raw in enumerate(item.get("free", [])):
            remember(i, f"tiny-{j}", raw)
    _, selected = cascade.finalize(prepared, items, prior, "all-words")

    # Classifier and repeated-floor decisions operate on the same unmodified clips.
    indices = [i for i, r in enumerate(selected) if not r["calls"]
               and quantity.eligible(r["text"], r["duration_ms"])]
    requests["quantity"] = len(indices)
    if indices:
        for i, signals in zip(indices, models.quantities(waves, indices), strict=True):
            row = selected[i]
            pick = asr4_cascade_quantity.proposal(row["text"], row["duration_ms"], signals)
            if pick:
                model, text, calls = pick
                key = model + "-free"
                remember(i, key, signals[model]["free"][0])
                selected[i] = dict(identities[i], selected=key, reason="quantity-contrast", text=text, calls=calls)

    # Only repeated movement and site letters can pass the recommended rule.
    # Skip diagnostic controls and the exploratory mono/B2 rescue.
    panel_jobs = []
    for i, task in probes.tasks(primary):
        row = selected[i]
        if row["text"] == primary[i]["text"] and (task[0] == "phrase" or
                (row["calls"] == [dict(location="site_b", count=None)]
                 and stress.trigger(row["text"], row["duration_ms"]))):
            panel_jobs.append((i, task))
    requests["floor_panel"] = len(panel_jobs)
    if panel_jobs:
        panels = models.panels(waves, panel_jobs)
        if set(panels) != {"medium", "small", "base"} or any(len(v) != len(panel_jobs) for v in panels.values()):
            raise ValueError("Incomplete floor checks")
        for j, (i, _) in enumerate(panel_jobs):
            row = selected[i]
            signals = {key: panel[j] for key, panel in panels.items()}
            n = stress.trigger(row["text"], row["duration_ms"])
            speed = None
            if n:
                if not prior:
                    cpu, prior = models.cpu(True, False)
                speed = _speed(waves[i], n, cpu, prior[str(n)])
            choice = select.recover(row["text"], row["duration_ms"], row["calls"], signals, speed)
            if choice:
                reason, text, calls = choice
                key = "medium" if reason == "motion" else "tiny-contrast"
                if key == "medium":
                    remember(i, key, signals[key]["free"][0])
                selected[i] = dict(identities[i], selected=key, reason=reason, text=text, calls=calls)

    for i, row in enumerate(selected):
        if row["selected"] == "abstain":
            remember(i, "abstain", "")
    result = list(adapt(selected, index))
    site_indices = [i for i, row in enumerate(result) if needs_site_check(row, free_decodes[i])]
    requests["site-check"] = len(site_indices)
    contrast = {i for i, row in enumerate(result) if needs_contrast(row, free_decodes[i])}
    requests["contrast-check"] = len(contrast)
    terms = {i for i, row in enumerate(result) if needs_terms(row, free_decodes[i])}
    requests["term-check"] = len(terms)
    accents = {i for i, row in enumerate(result) if needs_accent(row, free_decodes[i])}
    requests["accent-check"] = len(accents)
    indices = sorted(contrast.union(site_indices, terms, accents))
    if indices:
        views = models.plain_sites(waves, indices, contrast, terms, accents)
        for i, evidence in zip(indices, views, strict=True):
            free_decodes[i].update(evidence)
    classifier = cpu[1]
    requests["short-check"] = 0
    for i, row in enumerate(result):
        evidence = free_decodes[i]
        if needs_check(row, evidence):
            if classifier is None:
                classifier = models.cpu(False, True)[0][1]
            evidence["ctc-100"] = classifier(waves[i])
            requests["short-check"] += 1
        confirmed = resolve_terms(row, evidence)
        result[i] = resolve_accent(refine(reconcile(confirmed, evidence), evidence), evidence)
    indices = [i for i, row in enumerate(result) if needs_relisten(row)]
    requests["radio-check"] = len(indices)
    if indices:
        for i, evidence in zip(indices, models.relisten(waves, indices), strict=True):
            free_decodes[i].update(evidence)
    radio = [resolve_radio(row, evidence) for row, evidence in zip(result, free_decodes, strict=True)]
    short = finish_short(radio, free_decodes, models, waves, requests)
    compact = finish_compact(short, free_decodes, models, waves, requests, classifier)
    rapid = finish_rapid(compact, free_decodes, models, waves, requests, classifier)
    final = finish_acoustic(rapid, free_decodes, rows, models, waves, requests)
    result = finish_dialogue(final, free_decodes, models, waves, requests)
    if getattr(models, "domain_paths", None):
        from .domain_profile import finish_domain
        result = finish_domain(result, free_decodes, models, waves, requests)
    return result, requests
