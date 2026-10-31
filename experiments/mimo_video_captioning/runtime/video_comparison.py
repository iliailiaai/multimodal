"""Observational quality accounting; never changes the agent or judge inputs."""


def search_failed(item: dict) -> bool:

    for call in item.get("tool_calls", []):
        if call["name"] != "web_search" or not isinstance(call["result"], list):
            continue
        if any(str(row.get("error", "")).startswith("Search failed:") for row in call["result"]):
            return True

    return False


def compare_results(results: list[dict], control_scores: dict, video_ids: list[int]) -> dict:

    exclusions = [row["id"] for row in results if search_failed(row)]
    result = {"search_failure_exclusions": exclusions, "selection": "Latest attempt only; no best-of selection"}
    for name, selected in (("all", set(map(int, control_scores))), ("video", set(video_ids))):
        observed = [row for row in results if row["id"] in selected]
        valid = [row for row in observed if row["status"] == "completed"
                 and row.get("llm_equal") is not None and row["id"] not in exclusions]
        paired = [row for row in valid if control_scores[str(row["id"])] is not None]
        result[name] = {
            "expected": len(selected), "recorded": len(observed), "judged_valid": len(valid),
            "correct": sum(row["llm_equal"] for row in valid),
            "technical_or_judge_errors": sum(row["status"] != "completed" or row.get("llm_equal") is None
                                              for row in observed),
            "search_excluded": sum(row["id"] in exclusions for row in observed),
            "paired_coverage": len(paired), "new_correct_paired": sum(row["llm_equal"] for row in paired),
            "control_correct_paired": sum(control_scores[str(row["id"])] for row in paired),
            "correct_to_incorrect": sum(control_scores[str(row["id"])] == 1 and row["llm_equal"] == 0 for row in paired),
            "incorrect_to_correct": sum(control_scores[str(row["id"])] == 0 and row["llm_equal"] == 1 for row in paired),
        }

    return result
