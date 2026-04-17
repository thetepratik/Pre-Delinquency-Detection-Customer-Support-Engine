"""
graph_network.py
Graph-Based Customer Risk Network

Detects hidden community risk by linking customers who:
  - Share loan guarantors
  - Have co-borrowing relationships
  - Live at the same address (family stress)
  - Work at the same employer

If one node in the network becomes high-risk, connected nodes'
risk is amplified — this is invisible to individual-level models.

Uses pure Python (no external graph library required).
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict, field
from collections import defaultdict, deque
from models.risk_scorer import RiskScorer

SCORER = RiskScorer()


# ──────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class NetworkNode:
    customer_id: str
    base_risk_score: int
    network_risk_score: int     # amplified by neighbourhood
    connected_to: list[str]
    cluster_id: int
    is_hub: bool                # degree > threshold
    community_avg_risk: float
    amplification: int          # network_score - base_score

    def to_dict(self):
        return asdict(self)


@dataclass
class NetworkRiskResult:
    target_customer_id: str
    base_score: int
    network_score: int
    amplification: int
    cluster_id: int
    cluster_size: int
    cluster_avg_risk: float
    high_risk_neighbours: list[str]
    community_alert: bool
    narrative: str


# ──────────────────────────────────────────────────────────────────────────────
# GRAPH
# ──────────────────────────────────────────────────────────────────────────────

class CustomerGraph:
    """
    Simple adjacency-list graph of customer relationships.
    Edges represent financial connections (co-borrower, guarantor, employer, address).
    """

    def __init__(self):
        self.edges: dict[str, list[tuple[str, str]]] = defaultdict(list)   # cid → [(cid, edge_type)]
        self.nodes: dict[str, dict] = {}     # cid → customer data

    def add_customer(self, customer: dict):
        cid = customer["customer_id"]
        self.nodes[cid] = dict(customer)

    def add_edge(self, cid_a: str, cid_b: str, edge_type: str = "co_borrower"):
        self.edges[cid_a].append((cid_b, edge_type))
        self.edges[cid_b].append((cid_a, edge_type))

    def neighbours(self, cid: str) -> list[str]:
        return [nb for nb, _ in self.edges.get(cid, [])]

    def degree(self, cid: str) -> int:
        return len(self.edges.get(cid, []))

    # ── BFS to find connected cluster ─────────────────────────────────────────
    def cluster_of(self, start_cid: str) -> list[str]:
        visited, queue = set(), deque([start_cid])
        while queue:
            node = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            queue.extend(nb for nb in self.neighbours(node) if nb not in visited)
        return list(visited)

    # ── All clusters ──────────────────────────────────────────────────────────
    def all_clusters(self) -> list[list[str]]:
        visited, clusters = set(), []
        for cid in self.nodes:
            if cid not in visited:
                cluster = self.cluster_of(cid)
                clusters.append(cluster)
                visited.update(cluster)
        return clusters


# ──────────────────────────────────────────────────────────────────────────────
# NETWORK RISK ENGINE
# ──────────────────────────────────────────────────────────────────────────────

class NetworkRiskEngine:
    """
    Scores customers with neighbourhood risk amplification.

    Amplification logic:
      - Each high-risk (score ≥ 60) neighbour adds +3 pts
      - Each critical (score ≥ 80) neighbour adds +6 pts
      - Hub nodes (degree ≥ 3) with any high-risk neighbour add +5 pts
      - Community average above 55 adds +4 pts
    """

    HUB_DEGREE = 3

    def __init__(self):
        SCORER.load()

    # ── Score entire graph ─────────────────────────────────────────────────────
    def score_graph(self, graph: CustomerGraph) -> dict[str, NetworkNode]:
        # First pass: base scores for all nodes
        base_scores: dict[str, int] = {}
        for cid, cdata in graph.nodes.items():
            try:
                result = SCORER.score(cdata)
                base_scores[cid] = result.risk_score
            except Exception:
                base_scores[cid] = 50

        # Assign cluster IDs
        clusters = graph.all_clusters()
        cluster_map = {}
        for cid_list, idx in [(cl, i) for i, cl in enumerate(clusters)]:
            for c in cid_list:
                cluster_map[c] = idx

        # Second pass: network amplification
        network_nodes: dict[str, NetworkNode] = {}
        for cid in graph.nodes:
            neighbours     = graph.neighbours(cid)
            nb_scores      = [base_scores.get(nb, 50) for nb in neighbours]
            cluster_id     = cluster_map.get(cid, 0)
            cluster_cids   = [c for c, cl in cluster_map.items() if cl == cluster_id]
            cluster_scores = [base_scores.get(c, 50) for c in cluster_cids]
            community_avg  = float(np.mean(cluster_scores)) if cluster_scores else 50.0

            amplification = 0
            for nb_score in nb_scores:
                if nb_score >= 80:
                    amplification += 6
                elif nb_score >= 60:
                    amplification += 3

            if graph.degree(cid) >= self.HUB_DEGREE and any(s >= 60 for s in nb_scores):
                amplification += 5

            if community_avg > 55:
                amplification += 4

            net_score = int(min(100, base_scores[cid] + amplification))
            high_risk_nbs = [nb for nb in neighbours if base_scores.get(nb, 0) >= 60]

            network_nodes[cid] = NetworkNode(
                customer_id=cid,
                base_risk_score=base_scores[cid],
                network_risk_score=net_score,
                connected_to=neighbours,
                cluster_id=cluster_id,
                is_hub=graph.degree(cid) >= self.HUB_DEGREE,
                community_avg_risk=round(community_avg, 2),
                amplification=amplification,
            )

        return network_nodes

    # ── Score one customer in context ──────────────────────────────────────────
    def score_with_network(self, customer: dict, graph: CustomerGraph) -> NetworkRiskResult:
        cid = customer["customer_id"]

        if cid not in graph.nodes:
            graph.add_customer(customer)

        scored = self.score_graph(graph)
        node   = scored.get(cid)
        if node is None:
            result = SCORER.score(customer)
            return NetworkRiskResult(
                target_customer_id=cid,
                base_score=result.risk_score,
                network_score=result.risk_score,
                amplification=0,
                cluster_id=0,
                cluster_size=1,
                cluster_avg_risk=result.risk_probability * 100,
                high_risk_neighbours=[],
                community_alert=False,
                narrative="No network connections found. Individual score used.",
            )

        cluster_cids = [k for k, v in scored.items() if v.cluster_id == node.cluster_id]
        community_alert = node.community_avg_risk > 55 or node.amplification >= 6

        if node.amplification == 0:
            narrative = "No high-risk neighbours detected — individual score unchanged."
        else:
            narrative = (
                f"Network amplification: +{node.amplification} pts added. "
                f"{len(node.connected_to)} financial connections; "
                f"{len(node.connected_to)} neighbours in cluster. "
                f"Community average risk: {node.community_avg_risk:.0f}/100."
            )
            if community_alert:
                narrative += " ⚠️ Community-level stress detected."

        return NetworkRiskResult(
            target_customer_id=cid,
            base_score=node.base_risk_score,
            network_score=node.network_risk_score,
            amplification=node.amplification,
            cluster_id=node.cluster_id,
            cluster_size=len(cluster_cids),
            cluster_avg_risk=node.community_avg_risk,
            high_risk_neighbours=node.connected_to[:5],
            community_alert=community_alert,
            narrative=narrative,
        )

    # ── Build synthetic demo graph ─────────────────────────────────────────────
    @staticmethod
    def build_demo_graph(target_customer: dict) -> CustomerGraph:
        """Builds a sample graph with the target + 5 synthetic neighbours."""
        graph = CustomerGraph()
        graph.add_customer(target_customer)

        # Synthetic neighbours
        neighbours = [
            {"customer_id": "NEIGHBOUR_1", "age": 35, "employment_type": "Salaried",
             "monthly_income": 40_000, "income_last_month": 20_000, "income_drop_ratio": 0.5,
             "credit_score": 540, "active_loans": 3, "total_outstanding_debt": 600_000,
             "monthly_emi": 15_000, "debt_to_income": 1.25, "savings_balance": 10_000,
             "savings_depletion_rate": 0.4, "avg_monthly_spend": 35_000, "spending_spike_ratio": 1.5,
             "late_payment_count": 3, "days_past_due": 20, "payment_cycling": 1,
             "new_loan_inquiries": 2, "loan_stacking": 1, "emi_to_income_ratio": 0.75,
             "debt_acceleration_velocity": 0.2, "funding_source_dependency": 1.0},
            {"customer_id": "NEIGHBOUR_2", "age": 44, "employment_type": "Salaried",
             "monthly_income": 70_000, "income_last_month": 70_000, "income_drop_ratio": 0.0,
             "credit_score": 720, "active_loans": 1, "total_outstanding_debt": 200_000,
             "monthly_emi": 5_000, "debt_to_income": 0.24, "savings_balance": 300_000,
             "savings_depletion_rate": 0.01, "avg_monthly_spend": 40_000, "spending_spike_ratio": 0.95,
             "late_payment_count": 0, "days_past_due": 0, "payment_cycling": 0,
             "new_loan_inquiries": 0, "loan_stacking": 0, "emi_to_income_ratio": 0.07,
             "debt_acceleration_velocity": 0.0, "funding_source_dependency": 0.0},
        ]
        for nb in neighbours:
            graph.add_customer(nb)
            graph.add_edge(target_customer["customer_id"], nb["customer_id"], "co_borrower")

        return graph


# ──────────────────────────────────────────────────────────────────────────────
# QUICK TEST
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = NetworkRiskEngine()

    target = {
        "customer_id": "TARGET_CUST",
        "age": 33, "employment_type": "Contract",
        "monthly_income": 45_000, "income_last_month": 30_000,
        "income_drop_ratio": 0.33, "credit_score": 610,
        "active_loans": 2, "total_outstanding_debt": 500_000,
        "monthly_emi": 14_000, "debt_to_income": 0.93,
        "savings_balance": 20_000, "savings_depletion_rate": 0.25,
        "avg_monthly_spend": 38_000, "spending_spike_ratio": 1.2,
        "late_payment_count": 2, "days_past_due": 8,
        "payment_cycling": 0, "new_loan_inquiries": 1,
        "loan_stacking": 0, "emi_to_income_ratio": 0.47,
        "debt_acceleration_velocity": 0.08, "funding_source_dependency": 0.4,
    }

    graph = NetworkRiskEngine.build_demo_graph(target)
    result = engine.score_with_network(target, graph)

    print(f"\nCustomer       : {result.target_customer_id}")
    print(f"Base Score     : {result.base_score}/100")
    print(f"Network Score  : {result.network_score}/100  (+{result.amplification})")
    print(f"Cluster size   : {result.cluster_size} customers")
    print(f"Avg Risk       : {result.cluster_avg_risk:.1f}/100")
    print(f"Community Alert: {'⚠️ YES' if result.community_alert else '✅ NO'}")
    print(f"\n{result.narrative}")
