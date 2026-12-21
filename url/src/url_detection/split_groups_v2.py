"""Leakage-safe split planning on admitted unique URL evidence; no models.

This module is a planner, not source admission or a release approval. Campaign
and template edges require external review references; URL shape is not evidence.
"""
from collections import Counter, defaultdict
from datetime import date
import hashlib
import json

from url_detection.ingest_dataset_v2 import canonical_domain

EVENT_BASES = {"crawl_observation", "phishing_submission", "phishing_confirmation"}


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != key:
            parent = self.parent[key]
            self.parent[key] = root
            key = parent
        return root

    def join(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def event_day(row):
    value = row.get("event_date", "")
    if not value:
        return None
    if row.get("event_date_basis") not in EVENT_BASES or not row.get("event_date_reference"):
        raise ValueError("temporal date requires reviewed event basis and provenance")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("event date requires explicit YYYY-MM-DD precision")
    return parsed


def build_components(rows, reviewed_links):
    """Join private-PSL domains and explicitly reviewed cross-domain edges."""
    union = Components()
    urls = set()
    for row in rows:
        if row["url"] in urls:
            raise ValueError("split input must have unique URLs; conflicts cannot be voted away")
        urls.add(row["url"])
        if row["label"] not in {"BENIGN", "PHISHING"}:
            raise ValueError("unadmitted label in split input")
        domain = canonical_domain(row["url"])
        if row["registered_domain"] != domain or row["split_group"] != domain:
            raise ValueError("stale or incorrect private-PSL group")
        union.join("url:" + row["url"], "domain:" + domain)
        for edge in reviewed_links.get(row["url"], []):
            if edge.get("kind") not in {"campaign", "template", "organization", "lexical_duplicate"}:
                raise ValueError("unknown reviewed grouping kind")
            if not all(isinstance(edge.get(k), str) and edge[k].strip() for k in ("namespace", "key", "review_reference")):
                raise ValueError("group links require namespace, key and external review reference")
            # Encode each part separately so punctuation cannot cause key collisions.
            node = "reviewed:" + json.dumps([edge["kind"], edge["namespace"], edge["key"]], separators=(",", ":"))
            union.join("url:" + row["url"], node)
    if set(reviewed_links) - urls:
        raise ValueError("reviewed link references a URL outside admitted split input")
    groups = defaultdict(list)
    for row in rows:
        groups[union.find("url:" + row["url"])].append(row)
    return dict(groups)


def plan(rows, reviewed_links=None, temporal_cutoff=None, hard_benign_reviews=None, seed="SecureX-v2-grouped-1",
         temporal_reserved_urls=None, adversarial_parent_urls=None):
    """Return assignments, exclusions and diagnostics without freezing files.

    Normal 70/15/15 assignment hashes whole connected components. Every newer
    dated component is reserved; older/unknown members are purged. Hard-negative
    reservations also purge other members, never borrow examples from training.
    """
    hard = hard_benign_reviews or {}
    if set(hard) - {r["url"] for r in rows}:
        raise ValueError("hard-negative review references an absent URL")
    cutoff = date.fromisoformat(temporal_cutoff) if temporal_cutoff else None
    urls = {r['url'] for r in rows}
    temporal = None if temporal_reserved_urls is None else set(temporal_reserved_urls)
    adversarial = set(adversarial_parent_urls or [])
    if (temporal is not None and (temporal - urls or not cutoff)) or adversarial - urls:
        raise ValueError('reservation references absent URLs or lacks a temporal cutoff')
    if temporal is not None and any(r['url'] in temporal and
            (event_day(r) is None or event_day(r) < cutoff) for r in rows):
        raise ValueError('recent cohort reservation requires dated post-cutoff evidence')
    groups = build_components(rows, reviewed_links or {})
    assigned, purged = [], []
    for group in groups.values():
        domains = sorted({r["registered_domain"] for r in group})
        group_id = hashlib.sha256("\n".join(domains).encode()).hexdigest()
        dated = {r["url"]: event_day(r) for r in group}
        recent = {url for url, day in dated.items() if cutoff and day and day >= cutoff}
        if temporal is not None and not temporal.intersection(recent):
            recent = set()
        hard_urls = {r["url"] for r in group if r["url"] in hard}
        for row in group:
            if row["url"] in hard_urls:
                review = hard[row["url"]]
                if row["label"] != "BENIGN" or not review.get("review_reference") or not review.get("reasons"):
                    raise ValueError("hard negatives require reviewed BENIGN evidence and reasons")
        if recent:
            # Temporal reservation takes precedence; never reuse these examples
            # as a separately advertised independent hard-negative set.
            for row in group:
                result = {"url": row["url"], "label": row["label"], "component_id": group_id}
                if row["url"] in recent:
                    assigned.append({**result, "split": "RECENT_TEMPORAL_TEST"})
                else:
                    purged.append({**result, "reason": "older_or_undated_member_of_temporal_component"})
        elif hard_urls:
            for row in group:
                result = {"url": row["url"], "label": row["label"], "component_id": group_id}
                if row["url"] in hard_urls:
                    assigned.append({**result, "split": "HARD_BENIGN_TEST"})
                else:
                    purged.append({**result, "reason": "other_member_of_reserved_hard_negative_component"})
        elif adversarial.intersection(r['url'] for r in group):
            assigned.extend({'url':r['url'], 'label':r['label'], 'component_id':group_id,
                             'split':'ADVERSARIAL_PARENTS'} for r in group)
        else:
            value = int(hashlib.sha256((seed + ":" + group_id).encode()).hexdigest(), 16) / 2**256
            split = "TRAIN" if value < .70 else "VALIDATION" if value < .85 else "FINAL_TEST"
            assigned.extend({"url": r["url"], "label": r["label"], "component_id": group_id, "split": split} for r in group)
    assigned.sort(key=lambda r: r["url"])
    purged.sort(key=lambda r: r["url"])
    ownership = defaultdict(set)
    for row in assigned:
        ownership[row["component_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in ownership.values()):
        raise AssertionError("component leakage across evaluation sets")
    report = {"status": "GROUPED_SPLIT_PLAN_NOT_FROZEN", "connected_components": len(groups),
        "rows": len(rows), "assigned_rows": len(assigned), "purged_rows": len(purged),
        "counts_by_split_label": dict(Counter(r["split"] + ":" + r["label"] for r in assigned)),
        "purge_reasons": dict(Counter(r["reason"] for r in purged)), "seed": seed,
        "temporal_cutoff": temporal_cutoff, "reviewed_linked_urls": len(reviewed_links or {}),
        "temporal_mode": "recent_reserved_cohort_not_forward_temporal" if temporal is not None else "all_post_cutoff_components",
        "requested_adversarial_parent_urls": len(adversarial),
        "limitations": ["Only evidenced campaign/template/organization edges are joined; unknown campaigns remain an evidence gap.",
            "70/15/15 describes component hashing probabilities; inspect realized class/source counts, never assume exact row ratios.",
            "No adversarial mutations, source admission, final-test freeze or training approval is performed here."]}
    return assigned, purged, report
