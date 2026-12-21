# Tensor API and benchmark design

All work stays on tensor-matmul for one PR into main. The author will review and merge it.

## Native contract

Use signed 64-bit cotorch::index_t throughout tensor metadata, indexing and kernel dimensions. Products must fit in index_t. Contiguous views retain shared storage and their element offsets. Global argmax uses flatten().argmax(0), so ties select the first logical position. Global max and argmax reject empty input. Dimension reductions for max and argmax reject a zero-length reduction axis. Other axes may be empty.

## Python contract

Expose factories, Tensor methods and operators through pybind11. Forward full tuples to checked native indexing. Map invalid arguments to ValueError, out-of-range indices to IndexError and runtime errors to RuntimeError. Keep matmul and benchmark_matmul available at module level as well as on Tensor. Return a Tensor and a dictionary of prepare and kernel milliseconds from benchmarking.

Export writable float32 buffers at the first logical element with byte strides. The Python buffer holds the exporting Tensor, which shares ownership of the backing vector. from_buffer copies real numeric data in logical order into independent float32 storage. NumPy remains optional.

## Measurements and checks

Keep JSON Lines with versioned metadata, CPU details, warm-up count, median kernel milliseconds and GFLOP/s. Exclude warm-ups and input conversion. The native kernel phase includes batch iteration. Compare all kernels against NumPy. Preserve archived runs.

Verify native behavior in Release and under ASan and UBSan. Exercise the Python API, exceptions, aliasing, lifetime, non-contiguous inputs and broadcasting through pytest after a fresh editable install. Run all benchmark modes and observe CI on the open PR.
