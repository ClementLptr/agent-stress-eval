import pytest

from agent_stress_eval.examples.reference_agent import reset_reference_state


@pytest.fixture(autouse=True)
def _reset_desk():
    reset_reference_state()
    yield
    reset_reference_state()
