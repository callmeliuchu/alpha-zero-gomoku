import unittest

from access_utils import choose_action_for_skill_level, engine_for_skill_level, extract_ticket


class TicketAndEngineTest(unittest.TestCase):
    def test_extract_ticket_prefers_payload(self) -> None:
        ticket = extract_ticket({"ticket": "payload-ticket"}, {}, "/api/suggest_move?ticket=query-ticket")
        self.assertEqual(ticket, "payload-ticket")

    def test_extract_ticket_falls_back_to_query(self) -> None:
        ticket = extract_ticket({}, {}, "/api/access?ticket=query-ticket")
        self.assertEqual(ticket, "query-ticket")

    def test_extract_ticket_can_be_optional(self) -> None:
        ticket = extract_ticket({}, {}, "/api/access", required=False)
        self.assertEqual(ticket, "")

    def test_basic_skill_uses_rule_based_engine(self) -> None:
        action, engine = choose_action_for_skill_level(
            advanced_agent="mcts",
            skill_level="basic",
            choose_basic=lambda: 12,
            choose_advanced=lambda: 7,
        )
        self.assertEqual(engine, "rule_based")
        self.assertEqual(action, 12)

    def test_advanced_skill_uses_model_engine(self) -> None:
        action, engine = choose_action_for_skill_level(
            advanced_agent="mcts",
            skill_level="advanced",
            choose_basic=lambda: 12,
            choose_advanced=lambda: 7,
        )
        self.assertEqual(action, 7)
        self.assertEqual(engine, "mcts")

    def test_engine_name_maps_basic_to_rule_based(self) -> None:
        self.assertEqual(engine_for_skill_level("basic", "mcts"), "rule_based")
        self.assertEqual(engine_for_skill_level("advanced", "mcts"), "mcts")


if __name__ == "__main__":
    unittest.main()
