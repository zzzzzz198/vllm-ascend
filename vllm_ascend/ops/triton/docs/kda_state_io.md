# KDA state gather and scatter

GLM-5.3-Flash stores recurrent state as [slot, head, value, key]. The Ascend 950
Chunk32 kernel consumes [sequence, head, key, value]. `gather_kda_state_k_first`
reads the selected slots and writes a dense FP32 temporary. `scatter_kda_state_k_first_`
writes the final state back to the same cache layout. Both operations transpose
tiles as part of the cache transfer.

Cache rows must be contiguous internally and can have a padded slot stride or
nonzero storage offset. A fresh sequence has a false history flag and receives a
zero row without reading its slot. Scatter requires unique, valid slot IDs and
only writes the selected rows. Scatter casts to the cache element type.

The Triton kernel specializes on head count, matrix shape, tensor dtypes and
transfer direction. Slot count and index contents can vary between calls. It is
used by the Chunk32 prefill path.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5next_state_gather_npu.py
```
