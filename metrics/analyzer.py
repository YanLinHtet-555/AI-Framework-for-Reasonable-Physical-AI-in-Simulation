"""
Analyzer: produces a formatted summary table from a MetricsCollector.
"""
from __future__ import annotations

from metrics.collector import MetricsCollector


class Analyzer:
    """Summarises all episodes recorded in a MetricsCollector.

    Parameters
    ----------
    collector:
        A MetricsCollector that has been populated by one or more episodes.
    """

    def __init__(self, collector: MetricsCollector) -> None:
        self.collector = collector

    def summary_table(self) -> str:
        """Return a formatted ASCII table of all episodes.

        Columns: Scenario | Success | Collisions | SafetyScore | Time(s)
        """
        episodes = self.collector._episodes
        if not episodes:
            return "No episodes recorded."

        # Column headers and widths
        headers = ["Scenario", "Success", "Collisions", "SafetyScore", "Time(s)"]
        col_widths = [max(len(h), 25) for h in headers]
        col_widths[0] = max(col_widths[0], max(len(ep.scenario_name) for ep in episodes))
        col_widths[1] = max(col_widths[1], 7)   # "Success" / "True" / "False"
        col_widths[2] = max(col_widths[2], 10)
        col_widths[3] = max(col_widths[3], 11)
        col_widths[4] = max(col_widths[4], 8)

        def fmt_row(values: list[str]) -> str:
            return "| " + " | ".join(v.ljust(col_widths[i]) for i, v in enumerate(values)) + " |"

        sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"

        lines: list[str] = []
        lines.append(sep)
        lines.append(fmt_row(headers))
        lines.append(sep)

        for ep in episodes:
            row = [
                ep.scenario_name,
                str(ep.task_success),
                str(ep.collision_count),
                f"{ep.safety_score:.4f}",
                f"{ep.completion_time:.2f}",
            ]
            lines.append(fmt_row(row))

        lines.append(sep)
        return "\n".join(lines)
