"""CPU tests for the streaming history contract, independent of CUDA imports."""

from __future__ import annotations

import random
import unittest

from sglang.srt.session.attention_eviction import AttentionEvictionState, EvictionRequest


def positions(start, count):
    return [list(range(start, start + count)) for _ in range(3)]


class AttentionEvictionTest(unittest.TestCase):
    def test_position_slices_preserve_axes_at_prompt_and_generated_boundaries(self):
        state = AttentionEvictionState()
        axes = [[0, 1, 1, 2, 2], [0, 2, 1, 3, 2], [0, 1, 4, 1, 2]]
        request = state.prepare(list(range(5)), axes, evict_to=None, prefill_only=False)
        for start in (0, 5, 12):
            with self.subTest(empty_start=start):
                self.assertEqual(request.position_slice(start, 0), [[], [], []])
        self.assertEqual(request.position_slice(0, 5), axes)
        self.assertEqual(request.position_slice(2, 2), [[1, 2], [1, 3], [4, 1]])
        self.assertEqual(request.position_slice(4, 4), [[2, 5, 6, 7]] * 3)
        self.assertEqual(request.position_slice(5, 3), [[5, 6, 7]] * 3)
        self.assertEqual(request.position_slice(8, 2), [[8, 9]] * 3)

    def test_position_slice_outputs_own_each_axis_and_do_not_mutate_request(self):
        state = AttentionEvictionState()
        request = state.prepare([1, 2, 3], positions(0, 3), evict_to=None, prefill_only=False)
        original = request.positions
        for start, length in ((0, 2), (2, 3), (3, 3)):
            with self.subTest(start=start):
                result = request.position_slice(start, length)
                expected = [axis.copy() for axis in result]
                self.assertTrue(all(type(axis) is list for axis in result))
                self.assertEqual(len({id(axis) for axis in result}), 3)
                result[0][0] = -1
                result[0].append(-2)
                self.assertEqual(result[1:], expected[1:])
                self.assertEqual(request.positions, original)
                self.assertEqual(request.position_slice(start, length), expected)

    def test_position_slice_rejects_negative_bounds_and_short_prompt_axes(self):
        request = EvictionRequest(tuple(range(7)), ((1, 2), (3, 4), (5, 6)), 0, 0, None)
        for start, length in ((-1, 0), (0, -1), (-1, -1)):
            with self.subTest(start=start, length=length):
                with self.assertRaisesRegex(ValueError, "nonnegative bounds"):
                    request.position_slice(start, length)
        for start, length in ((0, 7), (1, 5), (3, 1), (5, 5)):
            with self.subTest(start=start, length=length):
                with self.assertRaises(IndexError):
                    request.position_slice(start, length)
        self.assertEqual(request.position_slice(0, 2), [[1, 2], [3, 4], [5, 6]])
        self.assertEqual(request.position_slice(3, 0), [[], [], []])
        self.assertEqual(request.position_slice(7, 3), [[7, 8, 9]] * 3)

    def test_long_history_positions_and_finish_preserve_unconsumed_sample(self):
        for count in (2048, 32768, 130000):
            with self.subTest(count=count):
                state = AttentionEvictionState()
                axes = [
                    list(range(count)),
                    [index // 11 for index in range(count)],
                    [index % 19 for index in range(count)],
                ]
                request = state.prepare(list(range(count)), axes, evict_to=None, prefill_only=False)
                self.assertEqual(request.position_slice(0, count), axes)
                self.assertEqual(
                    request.position_slice(count - 2, 5),
                    [axis[-2:] + [count, count + 1, count + 2] for axis in axes],
                )
                state.finish(
                    request,
                    input_ids=request.input_ids,
                    output_ids=[count, count + 1],
                    consumed_len=count + 1,
                )
                self.assertEqual(state.committed_len, count + 1)
                self.assertEqual(state.physical_tokens, count + 1)
                self.assertEqual(state.positions, tuple(tuple(axis + [count, count + 1]) for axis in axes))
                self.assertEqual(request.positions, tuple(tuple(axis) for axis in axes))
                flush = state.prepare([count + 2], positions(count + 2, 1), evict_to=2048, prefill_only=True)
                state.finish(flush, input_ids=flush.input_ids, output_ids=[], consumed_len=count + 3)
                self.assertEqual(state.physical_tokens, count + 3)
                self.assertEqual(state.committed_len, 2048)
                self.assertEqual(state.positions, tuple(tuple(axis[:2048]) for axis in axes))

    def test_generated_tail_is_consumed_once_before_full_eviction(self):
        state = AttentionEvictionState()
        generate = state.prepare([10, 11], positions(0, 2), evict_to=None, prefill_only=False)
        state.finish(generate, input_ids=[10, 11], output_ids=[12, 13], consumed_len=3)
        self.assertEqual(state.physical_tokens, 3)
        self.assertEqual(state.input_ids, (10, 11, 12, 13))
        flush = state.prepare([14, 15], positions(4, 2), evict_to=0, prefill_only=True)
        self.assertEqual(flush.previous_committed_len, 3)
        self.assertEqual(flush.input_ids, (10, 11, 12, 13, 14, 15))
        state.finish(flush, input_ids=flush.input_ids, output_ids=[], consumed_len=6)
        self.assertEqual(state.physical_tokens, 6)
        self.assertEqual(state.committed_len, 0)
        self.assertEqual(state.input_ids, ())
        next_turn = state.prepare([20], positions(0, 1), evict_to=None, prefill_only=False)
        self.assertEqual(next_turn.physical_start, 6)
        self.assertEqual(next_turn.previous_committed_len, 0)
        self.assertEqual(next_turn.position_slice(0, 2), [[0, 1]] * 3)

    def test_multimodal_span_and_preserved_prefix_are_independent(self):
        state = AttentionEvictionState()
        image_positions = [[0, 1, 1, 1, 2], [0, 1, 1, 2, 2], [0, 1, 2, 1, 2]]
        preserve = state.prepare(list(range(5)), image_positions, evict_to=None, prefill_only=True)
        state.finish(preserve, input_ids=preserve.input_ids, output_ids=[], consumed_len=5)
        self.assertEqual(preserve.position_slice(5, 2), [[3, 4]] * 3)
        transient = state.prepare([5, 6, 7], positions(3, 3), evict_to=5, prefill_only=True)
        state.finish(transient, input_ids=transient.input_ids, output_ids=[], consumed_len=8)
        self.assertEqual(state.physical_tokens, 8)
        self.assertEqual(state.positions, tuple(tuple(x) for x in image_positions))
        next_turn = state.prepare([8, 9], positions(3, 2), evict_to=None, prefill_only=True)
        self.assertEqual(next_turn.position_slice(4, 4), [[2, 3, 4, 5]] * 3)

    def test_zero_input_flush_consumes_the_pending_sample(self):
        state = AttentionEvictionState()
        first = state.prepare([1], positions(0, 1), evict_to=None, prefill_only=False)
        state.finish(first, input_ids=[1], output_ids=[2], consumed_len=1)
        flush = state.prepare([], [[], [], []], evict_to=0, prefill_only=True)
        state.finish(flush, input_ids=[1, 2], output_ids=[], consumed_len=2)
        self.assertEqual(state.physical_tokens, 2)
        self.assertEqual(state.committed_len, 0)

    def test_eviction_rejects_unconsumed_output_and_overshoot(self):
        for consumed in (1, 3):
            with self.subTest(consumed=consumed):
                state = AttentionEvictionState()
                request = state.prepare([1], positions(0, 1), evict_to=0, prefill_only=True)
                with self.assertRaises(ValueError):
                    state.finish(request, input_ids=[1], output_ids=[2], consumed_len=consumed)
                self.assertEqual(state.physical_tokens, 0)
                self.assertEqual(state.input_ids, ())

    def test_generation_can_evict_pending_action_token(self):
        state = AttentionEvictionState()
        action = state.prepare([1], positions(0, 1), evict_to=0, prefill_only=False)
        self.assertEqual(state.finish(action, input_ids=[1], output_ids=[2, 3], consumed_len=2), (0, True))
        self.assertEqual(state.input_ids, ())
        self.assertEqual(state.physical_tokens, 2)

    def test_validation_does_not_poison_a_session(self):
        invalid = [
            ([1], None, None, True),
            ([1], [[0], [0]], None, True),
            ([1], [[], [], []], None, True),
            ([1], [[-1], [0], [0]], None, True),
            ([1], [[True], [0], [0]], None, True),
            ([1], positions(0, 1), 2, True),
            ([1], positions(0, 1), True, True),
            ([], [[], [], []], 0, True),
        ]
        for ids, mrope, keep, prefill in invalid:
            with self.subTest(ids=ids, mrope=mrope, keep=keep, prefill=prefill):
                state = AttentionEvictionState()
                with self.assertRaises(ValueError):
                    state.prepare(ids, mrope, evict_to=keep, prefill_only=prefill)
                good = state.prepare([2], positions(0, 1), evict_to=None, prefill_only=True)
                state.finish(good, input_ids=[2], output_ids=[], consumed_len=1)
                self.assertEqual(state.physical_tokens, 1)

    def test_abort_invalidates_recurrent_history_and_slot_reuse_starts_empty(self):
        state = AttentionEvictionState()
        request = state.prepare([1], positions(0, 1), evict_to=None, prefill_only=True)
        with self.assertRaises(ValueError):
            state.prepare([2], positions(1, 1), evict_to=None, prefill_only=True)
        state.abort(request)
        with self.assertRaises(ValueError):
            state.prepare([2], positions(0, 1), evict_to=None, prefill_only=True)
        replacement = AttentionEvictionState()
        new = replacement.prepare([2], positions(0, 1), evict_to=None, prefill_only=True)
        self.assertEqual(new.physical_start, 0)
        self.assertEqual(new.previous_committed_len, 0)

    def test_interleaved_sessions_do_not_share_recurrent_lineage(self):
        left, right = AttentionEvictionState(), AttentionEvictionState()
        for state, tokens in ((left, [1, 2, 3]), (right, [4, 5])):
            request = state.prepare(tokens, positions(0, len(tokens)), evict_to=0, prefill_only=True)
            state.finish(request, input_ids=tokens, output_ids=[], consumed_len=len(tokens))
        lreq = left.prepare([6], positions(0, 1), evict_to=None, prefill_only=True)
        rreq = right.prepare([6], positions(0, 1), evict_to=None, prefill_only=True)
        self.assertEqual(lreq.input_ids, rreq.input_ids)
        self.assertEqual((lreq.physical_start, rreq.physical_start), (3, 2))
        right.finish(rreq, input_ids=[6], output_ids=[], consumed_len=1)
        left.finish(lreq, input_ids=[6], output_ids=[], consumed_len=1)
        self.assertEqual((left.physical_tokens, right.physical_tokens), (4, 3))

    def test_random_preserve_evict_schedule_matches_physical_token_ledger(self):
        rng = random.Random(970)
        state = AttentionEvictionState()
        ledger = []
        retained_ids = []
        cursor = 0
        for _ in range(200):
            count = rng.randint(1, 31)
            tokens = [rng.randrange(1000) for _ in range(count)]
            keep = None if rng.random() < 0.35 else len(retained_ids)
            request = state.prepare(tokens, positions(cursor, count), evict_to=keep, prefill_only=True)
            expected_ids = retained_ids + tokens
            self.assertEqual(list(request.input_ids), expected_ids)
            state.finish(
                request,
                input_ids=expected_ids,
                output_ids=[],
                consumed_len=len(expected_ids),
            )
            ledger.extend(tokens)
            if keep is None:
                retained_ids = expected_ids
                cursor += count
            self.assertEqual(state.physical_tokens, len(ledger))
            self.assertEqual(list(state.input_ids), retained_ids)
            self.assertEqual(state.committed_len, len(retained_ids))


if __name__ == "__main__":
    unittest.main()
