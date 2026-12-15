# SPDX-License-Identifier: Apache-2.0
from vllm.v1.engine import FinishReason
from vllm.v1.request import RequestStatus

from tests.ut.core.test_dyntra_lb_scheduler import create_dyntra_lb_scheduler
from tests.ut.kv_offload.utils import (
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm_ascend.core.recompute_scheduler import AsyncRecomputeScheduler


def make_scheduler():
    config = create_vllm_config(speculative_method="ngram", num_speculative_tokens=5)
    config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = True
    return create_dyntra_lb_scheduler(config, scheduler_cls=AsyncRecomputeScheduler)


def test_empty_speculative_result_finishes_only_the_invalid_request():
    scheduler = make_scheduler()
    bad = create_request(request_id=1, num_tokens=1)
    good = create_request(request_id=2, num_tokens=1)
    scheduler.add_request(bad)
    scheduler.add_request(good)
    scheduled = scheduler.schedule()
    assert len(scheduled.scheduled_spec_decode_tokens[bad.request_id]) == 5
    result = create_model_runner_output([bad, good])
    result.sampled_token_ids = [[], [42]]
    outputs = scheduler.update_from_output(scheduled, result)
    emitted = {o.request_id: o for batch in outputs.values() for o in batch.outputs}
    assert bad.status == RequestStatus.FINISHED_ERROR
    assert emitted[bad.request_id].finish_reason == FinishReason.ERROR
    assert good.status == RequestStatus.RUNNING
    assert emitted[good.request_id].new_token_ids == [42]
    for _ in range(3):
        next_step = scheduler.schedule()
        assert bad.request_id not in next_step.num_scheduled_tokens
        scheduler.update_from_output(next_step, create_model_runner_output([good]))


def test_empty_chunked_prefill_remains_schedulable():
    scheduler = make_scheduler()
    scheduler.max_num_scheduled_tokens = 4
    scheduler.max_num_batched_tokens = 4
    scheduler.scheduler_config.max_num_batched_tokens = 4
    request = create_request(request_id=1, num_tokens=32)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    assert not scheduled.scheduled_spec_decode_tokens
    result = create_model_runner_output([request])
    result.sampled_token_ids = [[]]
    outputs = scheduler.update_from_output(scheduled, result)
    assert request.status == RequestStatus.RUNNING
    assert all(o.finish_reason is None for b in outputs.values() for o in b.outputs)
    assert request.request_id in scheduler.schedule().num_scheduled_tokens


def test_stale_empty_speculative_result_is_not_a_new_decode_failure():
    scheduler = make_scheduler()
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    request.num_stale_output_tokens = scheduled.num_scheduled_tokens[request.request_id]
    request.drop_stale_output = True
    result = create_model_runner_output([request])
    result.sampled_token_ids = [[]]
    scheduler.update_from_output(scheduled, result)
    assert request.status == RequestStatus.RUNNING


def test_empty_result_keeps_kv_until_the_later_inflight_step_finishes():
    scheduler = make_scheduler()
    scheduler.defer_block_free = True
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)
    first = scheduler.schedule()
    second = scheduler.schedule()
    blocks = [b for group in scheduler.kv_cache_manager.get_blocks(request.request_id).blocks for b in group]
    assert blocks and all(b.ref_cnt > 0 for b in blocks)

    result = create_model_runner_output([request])
    result.sampled_token_ids = [[]]
    scheduler.update_from_output(first, result)
    assert request.status == RequestStatus.FINISHED_ERROR
    assert scheduler.deferred_frees
    assert all(b.ref_cnt > 0 for b in blocks)

    late_result = create_model_runner_output([request])
    scheduler.update_from_output(second, late_result)
    assert not scheduler.deferred_frees
    assert all(b.ref_cnt == 0 for b in blocks)


def test_no_ar_sample_contract_does_not_reject_empty_output():
    scheduler = make_scheduler()
    request = create_request(request_id=1, num_tokens=1)
    scheduler.add_request(request)
    scheduled = scheduler.schedule()
    scheduler.num_sampled_tokens_per_step = 0
    result = create_model_runner_output([request])
    result.sampled_token_ids = [[]]
    scheduler.update_from_output(scheduled, result)
    assert request.status == RequestStatus.RUNNING
