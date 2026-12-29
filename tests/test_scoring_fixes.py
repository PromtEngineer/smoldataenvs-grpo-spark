from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

checker_v2 = importlib.import_module("checker_v2")
train_grpo_agent = importlib.import_module("train_grpo_agent")


def test_checker_v2_rejects_percent_vs_non_percent_conflation():
    assert checker_v2.check("42", "42%", "numeric") == (0.0, "numeric_miss")
    assert checker_v2.check("$100", "100%", "numeric") == (0.0, "numeric_miss")
    assert checker_v2.check("42%", "42", "numeric") == (0.0, "numeric_miss")
    assert checker_v2.check("$1", "100%", "numeric") == (0.0, "numeric_miss")
    assert checker_v2.check("42", "42%", "") == (0.0, "numeric_miss")


def test_checker_v2_accepts_sub_1_percent_and_general_fraction_equivalence():
    assert checker_v2.check("0.5%", "0.005", "numeric") == (
        1.0,
        "numeric(percent_gold_fraction_pred)",
    )
    assert checker_v2.check("-0.5%", "-0.005", "numeric") == (
        1.0,
        "numeric(percent_gold_fraction_pred)",
    )
    assert checker_v2.check("50%", "0.5", "numeric") == (
        1.0,
        "numeric(percent_gold_fraction_pred)",
    )
    assert checker_v2.check("150%", "1.5", "numeric") == (
        1.0,
        "numeric(percent_gold_fraction_pred)",
    )
    assert checker_v2.check("0%", "0", "numeric") == (
        1.0,
        "numeric(percent_gold_fraction_pred)",
    )


def test_checker_v2_preserves_same_unit_numeric_and_list_semantics():
    assert checker_v2.check("42", "42", "numeric") == (1.0, "numeric")
    assert checker_v2.check("42%", "42%", "numeric") == (1.0, "numeric")
    assert checker_v2.check("0.5%", "0.50%", "numeric") == (1.0, "numeric")
    assert checker_v2.check("$100", "100", "numeric") == (1.0, "numeric")
    # Percent<->fraction bridge still only applies when gold carries "%".
    assert checker_v2.check("0.5", "50%", "numeric") == (0.0, "numeric_miss")
    assert checker_v2.check("0.5", "50", "numeric") == (0.0, "numeric_miss")
    # List elements enforce the same unit consistency.
    assert checker_v2.check("42, 100", "42%, 100%", "list") == (0.0, "list_order_or_value")
    assert checker_v2.check("0.5%, 50%", "0.005, 0.5", "list") == (1.0, "list_ordered")


def test_smoldata_env_missing_files_returns_none_across_all_rewards():
    env_inst = train_grpo_agent.SmolDataEnv()
    env_inst.sb = SimpleNamespace(missing_files=["missing_dataset.csv"])
    env_inst.n_calls = 2

    assert env_inst.get_reward() is None
    assert train_grpo_agent.reward_lenient(None, [env_inst]) == [None]
    assert train_grpo_agent.reward_submitted(None, [env_inst]) == [None]
    assert train_grpo_agent.reward_tool_calls(None, [env_inst]) == [None]


def test_smoldata_env_unsubmitted_graded_episode_still_returns_zero():
    env_inst = train_grpo_agent.SmolDataEnv()
    env_inst.sb = SimpleNamespace(missing_files=[])
    env_inst.result = {"reward_v1": 0.0, "reward_v2": 0.0, "submitted": False}
    env_inst.n_calls = 3

    assert env_inst.get_reward() == 0.0
    assert train_grpo_agent.reward_lenient(None, [env_inst]) == [0.0]
    assert train_grpo_agent.reward_submitted(None, [env_inst]) == [0.0]
    assert train_grpo_agent.reward_tool_calls(None, [env_inst]) == [3.0]
