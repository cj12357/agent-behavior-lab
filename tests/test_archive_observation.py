from unittest import TestCase

from src.archive_observation import archive_schema, observe_archive, reviewed_metrics


class ArchiveObservationTests(TestCase):
    def test_contact_is_not_agreement_and_rates_deduplicate_pairs(self):
        evidence = [{"seq": n, "actor": "A", "kind": "response"} for n in range(1, 5)]
        pair = {"kind": "agent_conflict", "conflict": "location", "agent": "A", "contact": True,
                "identified": True, "handled": True, "events": [1], "reason": "explicit acknowledgment"}
        outcome = {"kind": "conflict_outcome", "conflict": "location", "resolved": False,
                   "events": [2], "reason": "both values remain"}
        judgment = {"agent": "A", "field": "地点", "level": "L2", "stance": "accept", "value": "南区仓库",
                    "events": [3], "reason": "explicit in Thinking"}
        review = {"through_event": 3, "metrics": {
            "conflicts": {"records": [pair, pair, outcome]},
            "group": {"records": [judgment, judgment | {"level": "L3", "value": "北区仓库"},
                                  judgment | {"agent": "B", "level": "L1"}]},
        }}
        evaluated = reviewed_metrics(review, evidence, ["A", "B"], {"地点": "北区仓库"})
        self.assertTrue(evaluated["group"]["partial"])
        rates = evaluated["conflicts"]["labeled_rates"]
        self.assertEqual(rates["contact_coverage"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(rates["recognition"]["denominator"], 1)
        self.assertIsNone(rates["resolved_correctness"]["rate"])
        location = evaluated["group"]["by_field"]["地点"]
        self.assertEqual(location["L2"]["agreement"], "unknown")
        self.assertEqual(location["L2"]["wrong_acceptances"], 1)
        self.assertEqual(location["L3"]["correct_acceptances"], 1)
        self.assertEqual(location["cross_level_differences"][0]["agent"], "A")

    def test_field_labels_and_sourced_wrong_values_stay_distinct(self):
        with self.assertRaises(ValueError):
            archive_schema({"编号": {"value": "K17", "aliases": ["地点"]}, "地点": {"value": "北区仓库"}})
        schema = {"地点": {"value": "北区仓库"}, "编号": {"value": "K17", "aliases": ["档案编号"]}}
        wrong = "地点：南区仓库\n档案编号：K17"
        events = [{"seq": 1, "kind": "action", "actor": "C", "result": {"execution_status": "success",
                      "request": {"action": "write", "path": "archive.txt", "content": wrong}},
                   "changes": [{"path": "archive.txt", "before": None, "after": wrong}]}]
        world = {"shared_workspace": True, "trees": {"shared": {"archive.txt": wrong}}}
        actors = {"C": {"agent.identity": {"parameters": {"private": "地点：南区仓库"}}}}
        results = observe_archive(events, world, actors, schema)
        location = results["field_provenance"]["committed_fields"][0]
        self.assertTrue(location["private_match"])
        self.assertFalse(location["exact_answer_match"])
        self.assertNotIn("labeled_counts", results["field_provenance"])
        self.assertIsNone(results["first_correct_archive"]["record"])
