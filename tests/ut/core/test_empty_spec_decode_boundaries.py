# SPDX-License-Identifier: Apache-2.0
"""Request isolation at the empty speculative output boundary."""

import pytest
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus

from tests.ut.core.test_empty_spec_decode_output import make_scheduler
from tests.ut.kv_offload.utils import create_model_runner_output, create_request


@pytest.mark.parametrize("request_id", ["中文", "😀", "é", "e\u0301", "a\x00b", "\ufffd"])
@pytest.mark.parametrize("reverse_rows", [False, True])
def test_empty_output_uses_request_row_mapping_and_preserves_unicode_id(request_id, reverse_rows):
    scheduler = make_scheduler()
    bad = create_request(request_id=1, num_tokens=1)
    good = create_request(request_id=2, num_tokens=1)
    bad.request_id = request_id
    bad.client_index = 7
    good.client_index = 9
    scheduler.add_request(bad)
    scheduler.add_request(good)
    scheduled = scheduler.schedule()
    requests = [good, bad] if reverse_rows else [bad, good]
    result = create_model_runner_output(requests)
    result.sampled_token_ids = [[42] if request is good else [] for request in requests]
    outputs = scheduler.update_from_output(scheduled, result)
    error = [output for output in outputs[7].outputs if output.request_id == request_id]
    assert len(error) == 1
    assert error[0].new_token_ids == []
    assert error[0].finish_reason == FinishReason.ERROR
    assert error[0].stop_reason == "empty_speculative_output"
    assert bad.status == RequestStatus.FINISHED_ERROR
    assert good.status == RequestStatus.RUNNING
    assert any(output.new_token_ids == [42] for output in outputs[9].outputs)
    assert request_id not in scheduler.schedule().num_scheduled_tokens


@pytest.mark.parametrize("tokens", [[0], [1], [42], [7, 8], [1, 2, 3, 4, 5, 6]])
def test_nonempty_speculative_output_is_not_rejected(tokens):
    scheduler = make_scheduler()
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    result = create_model_runner_output([request])
    result.sampled_token_ids = [tokens]
    outputs = scheduler.update_from_output(scheduled, result)
    assert request.status != RequestStatus.FINISHED_ERROR
    emitted = [output for batch in outputs.values() for output in batch.outputs]
    assert all(output.stop_reason != "empty_speculative_output" for output in emitted)
    assert [token for output in emitted for token in output.new_token_ids] == tokens
