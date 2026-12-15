"""Apply Ora's serialized row scales before SGLang fuses and quantizes the projections."""

from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as NativeTarget

from ora.inference.packed_weights import expand_row_weights


class Qwen3_5ForConditionalGeneration(NativeTarget):
    def load_weights(self, weights):
        tensors = dict(weights)
        expand_row_weights(tensors, w8a8=True)
        return super().load_weights(tensors.items())


EntryClass = Qwen3_5ForConditionalGeneration
