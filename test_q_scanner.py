import unittest

from q_scanner import LinearSequentialScanner, QLearningScanner


class ScannerTests(unittest.TestCase):
    def test_linear_scanner_visits_bands_sequentially_and_wraps(self) -> None:
        scanner = LinearSequentialScanner(num_bands=3)
        bands = []
        for tick in range(7):
            bands.append(scanner.select_band())
            scanner.observe(tick, [], total_critical_threats=0)

        self.assertEqual(bands, [0, 1, 2, 0, 1, 2, 0])
        self.assertEqual(scanner.metrics()["last_scanned_band"], 0)

    def test_q_scanner_rewards_and_deduplicates_critical_bursts(self) -> None:
        scanner = QLearningScanner(seed=4)
        band = scanner.select_band()
        critical_pdw = {
            "band_index": band,
            "priority": 5,
            "emitter_id": "radar",
            "critical_burst_id": "radar:10",
        }
        result = scanner.observe(
            10, band, [critical_pdw], False, total_critical_threats=1
        )
        self.assertEqual(result["critical_threats_caught"], 1)
        self.assertEqual(result["hit_status"], "HIT_CRITICAL")
        self.assertEqual(result["reward"], 10.0)
        self.assertTrue(result["threat_memory"])
        self.assertEqual(len(result["staleness_tracker"]), 16)

        band = scanner.select_band()
        repeated_pdw = dict(critical_pdw, band_index=band)
        result = scanner.observe(
            11, band, [repeated_pdw], False, total_critical_threats=1
        )
        self.assertEqual(result["critical_threats_caught"], 1)
        self.assertEqual(result["reward"], 0.0)

    def test_q_scanner_penalizes_empty_missed_threat_and_resets(self) -> None:
        scanner = QLearningScanner(seed=1)
        band = scanner.select_band()
        result = scanner.observe(
            0, band, [], True, total_critical_threats=1
        )
        self.assertEqual(result["reward"], -3.1)
        self.assertEqual(result["hit_status"], "MISS")
        self.assertTrue(scanner.q_table)

        scanner.reset()
        self.assertEqual(scanner.q_table, {})
        self.assertEqual(scanner.last_scanned_band, None)
        self.assertEqual(scanner.staleness_tracker, [15] * 16)
        self.assertEqual(scanner.metrics()["total_critical_threats"], 0)


if __name__ == "__main__":
    unittest.main()
