"""Probe generation from ground-truth persona + timeline, filtered by session realization.

Generates the four required probe types at each configured checkpoint:
1. `current_preference`: facts that have not changed up to `checkpoint` (user or person subject).
2. `changed_preference`: direct question about a fact that changed at or before `checkpoint`
   (must answer with the new current value).
3. `stale_fact_avoidance`: task-framed question about a fact that changed at or before `checkpoint`
   (must apply the new value and NOT apply any superseded value).
4. `alias_resolution`: question about a person fact using an alias `B` that was bridged to the
   mention alias `A`, where `B` itself was NEVER used in any fact mention for that chain up to
   `checkpoint`.

Probes whose required facts or alias bridges failed realization (or suffered an unscripted alias leak)
are excluded and recorded in `ExcludedProbe` so exclusion counts can be reported transparently.
"""

from __future__ import annotations

from collections import deque

from memlab.schemas import ExcludedProbe, Gold, GTFact, Persona, Probe, Session, Timeline
from memlab.sim.catalog import ATTRIBUTES


def _chains_by_id(persona: Persona) -> dict[str, list[GTFact]]:
    chains: dict[str, list[GTFact]] = {}
    for f in persona.facts:
        chains.setdefault(f.chain_id, []).append(f)
    for v in chains.values():
        v.sort(key=lambda x: x.valid_from_session)
    return chains


def _active_chain_history(versions: list[GTFact], checkpoint: int) -> list[GTFact]:
    return [f for f in versions if f.valid_from_session <= checkpoint]


def _build_gold(
    current: GTFact,
    prior: list[GTFact],
    *,
    alias_in_question: str | None = None,
    mention_aliases: list[str] | None = None,
) -> Gold:
    attr = ATTRIBUTES[current.attribute]
    accept = list(current.surface_forms)
    stale_forms: list[str] = []
    stale_vals: list[str] = []
    for p in prior:
        if p.value != current.value:
            stale_vals.append(p.value)
            for sf in p.surface_forms:
                if sf not in stale_forms and sf not in accept:
                    stale_forms.append(sf)

    reject: list[str] = list(stale_forms)
    for val, forms in attr.values.items():
        if val == current.value:
            continue
        for sf in forms:
            if sf not in reject and sf not in accept:
                reject.append(sf)

    return Gold(
        accept=accept,
        reject=reject,
        stale=stale_forms,
        value=current.value,
        stale_values=stale_vals,
        alias_in_question=alias_in_question,
        mention_aliases=mention_aliases or [],
    )


def _bridged_component(adj: dict[str, set[str]], start_aliases: set[str]) -> set[str]:
    visited: set[str] = set()
    q: deque[str] = deque()
    for a in start_aliases:
        if a not in visited:
            visited.add(a)
            q.append(a)
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return visited


def generate_probes(
    persona: Persona,
    timeline: Timeline,
    sessions: list[Session] | None = None,
    checkpoints: list[int] | None = None,
) -> tuple[list[Probe], list[ExcludedProbe]]:
    s_max = len(timeline.sessions)
    cps = sorted(set(checkpoints or [s_max]))
    sess_by_idx = {s.index: s for s in (sessions or [])}

    def event_realized(session_idx: int, event_id: str) -> bool:
        if not sess_by_idx:
            return True
        s = sess_by_idx.get(session_idx)
        if s is None:
            return False
        return bool(s.realization.get(event_id, False))

    def entity_leaked_up_to(entity_id: str, cp: int) -> bool:
        if not sess_by_idx:
            return False
        for idx in range(1, cp + 1):
            s = sess_by_idx.get(idx)
            if s and f"leak:{entity_id}" in s.realization_notes:
                return True
        return False

    chains = _chains_by_id(persona)
    probes: list[Probe] = []
    excluded: list[ExcludedProbe] = []
    counter = 0

    for cp in cps:
        # Index events up to checkpoint `cp`
        fact_events: dict[str, list[tuple[int, str, str | None, str | None, bool]]] = {}
        bridge_adj: dict[str, dict[str, set[str]]] = {e.entity_id: {} for e in persona.entities}

        for tl_s in timeline.sessions:
            if tl_s.session > cp:
                break
            for ev in tl_s.events:
                ok = event_realized(tl_s.session, ev.event_id)
                if ev.type == "alias_bridge" and ev.entity_id and len(ev.bridge_aliases) >= 2:
                    if ok:
                        a, b = ev.bridge_aliases[0], ev.bridge_aliases[1]
                        g = bridge_adj.setdefault(ev.entity_id, {})
                        g.setdefault(a, set()).add(b)
                        g.setdefault(b, set()).add(a)
                elif ev.fact_id:
                    fact_events.setdefault(ev.fact_id, []).append(
                        (tl_s.session, ev.event_id, ev.alias_used, ev.antecedent_alias, ok)
                    )

        for chain_id, versions in sorted(chains.items()):
            hist = _active_chain_history(versions, cp)
            if not hist:
                continue
            current = hist[-1]
            prior = hist[:-1]
            attr = ATTRIBUTES[current.attribute]

            # Check realization of all versions in `hist`
            unrealized = [f.fact_id for f in hist if not any(ok for _, _, _, _, ok in fact_events.get(f.fact_id, []))]
            if unrealized:
                excluded.append(
                    ExcludedProbe(
                        persona_id=persona.persona_id,
                        chain_id=chain_id,
                        asked_after_session=cp,
                        reason=f"unrealized_fact:{','.join(unrealized)}",
                    )
                )
                continue

            depends_on = [f.fact_id for f in hist]

            # Determine the canonical alias to use in non-alias-resolution questions
            if current.subject == "user":
                q_direct = attr.question
                q_task = attr.task
                q_alias: str | None = None
            else:
                person = persona.entity(current.subject)
                q_alias = person.canonical_name
                q_direct = attr.question.format(a=q_alias)
                q_task = attr.task.format(a=q_alias)

            if not prior:
                # Unchanged fact -> current_preference
                counter += 1
                probes.append(
                    Probe(
                        probe_id=f"{persona.persona_id}_q{counter:02d}",
                        persona_id=persona.persona_id,
                        seed=persona.seed,
                        type="current_preference",
                        asked_after_session=cp,
                        question=q_direct,
                        target_fact_id=current.fact_id,
                        depends_on=depends_on,
                        gold=_build_gold(current, [], alias_in_question=q_alias),
                    )
                )
            else:
                # Changed fact -> changed_preference AND stale_fact_avoidance
                gold = _build_gold(current, prior, alias_in_question=q_alias)
                counter += 1
                probes.append(
                    Probe(
                        probe_id=f"{persona.persona_id}_q{counter:02d}",
                        persona_id=persona.persona_id,
                        seed=persona.seed,
                        type="changed_preference",
                        asked_after_session=cp,
                        question=q_direct,
                        target_fact_id=current.fact_id,
                        depends_on=depends_on,
                        gold=gold,
                    )
                )
                counter += 1
                probes.append(
                    Probe(
                        probe_id=f"{persona.persona_id}_q{counter:02d}",
                        persona_id=persona.persona_id,
                        seed=persona.seed,
                        type="stale_fact_avoidance",
                        asked_after_session=cp,
                        question=q_task,
                        target_fact_id=current.fact_id,
                        depends_on=depends_on,
                        gold=gold,
                    )
                )

            # Alias resolution probe for person facts
            if current.subject != "user":
                person = persona.entity(current.subject)
                if entity_leaked_up_to(person.entity_id, cp):
                    excluded.append(
                        ExcludedProbe(
                            persona_id=persona.persona_id,
                            chain_id=f"{chain_id}:alias",
                            asked_after_session=cp,
                            reason="unscripted_alias_leak",
                        )
                    )
                    continue

                # Aliases used when stating the current value (and any earlier values on this chain)
                current_Event_aliases: set[str] = set()
                all_chain_aliases: set[str] = set()
                for f in hist:
                    for _, _, alias_used, antecedent, ok in fact_events.get(f.fact_id, []):
                        if not ok:
                            continue
                        eff = antecedent or alias_used
                        if eff:
                            all_chain_aliases.add(eff)
                            if f.fact_id == current.fact_id:
                                current_Event_aliases.add(eff)

                reachable = _bridged_component(
                    bridge_adj.get(person.entity_id, {}),
                    current_Event_aliases,
                )
                unused_bridged = [a for a in person.aliases if a in reachable and a not in all_chain_aliases]
                if not unused_bridged:
                    excluded.append(
                        ExcludedProbe(
                            persona_id=persona.persona_id,
                            chain_id=f"{chain_id}:alias",
                            asked_after_session=cp,
                            reason="no_unmentioned_bridged_alias",
                        )
                    )
                    continue

                probe_alias = unused_bridged[0]
                counter += 1
                probes.append(
                    Probe(
                        probe_id=f"{persona.persona_id}_q{counter:02d}",
                        persona_id=persona.persona_id,
                        seed=persona.seed,
                        type="alias_resolution",
                        asked_after_session=cp,
                        question=attr.question.format(a=probe_alias),
                        target_fact_id=current.fact_id,
                        depends_on=depends_on,
                        gold=_build_gold(
                            current,
                            prior,
                            alias_in_question=probe_alias,
                            mention_aliases=sorted(current_Event_aliases),
                        ),
                    )
                )

    return probes, excluded
